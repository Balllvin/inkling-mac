"""Unit tests for Round 2 fixes: disconnect cancellation, caps/effort, multi-turn prefix cache, parser."""

from __future__ import annotations

import contextlib
import io
import json
import queue
import socket
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

import mlx.core as mx

import inkling_mac.engine as eng_mod
from inkling_mac.engine import GenRequest, InklingEngine
from inkling_mac.parser import parse_complete_output, resolve_reasoning_effort
from inkling_mac.serve import make_handler, parse_args
from tests.test_engine import _FakeTokenizer, _tiny_model


class _RecordingTokenizer(_FakeTokenizer):
    def __init__(self, vocab_map: dict[int, str] | None = None):
        super().__init__(vocab_map)
        self.recorded_efforts: list[object] = []

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="high",
        tools=None,
    ):
        self.recorded_efforts.append(reasoning_effort)
        return super().apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
            tools=tools,
        )


class TestRound2Fixes(unittest.TestCase):
    def test_queued_and_active_cancellation_skips_prefix_cache(self):
        model = _tiny_model()
        tok = _FakeTokenizer()
        engine = InklingEngine(model, tok, max_batch=2, prefill_chunk=8, prefix_cache_gb=0.1)
        try:
            # 1. Pre-cancelled queued request drops cleanly without touching PrefixCache
            long_prompt = [10 + (i % 5) for i in range(140)]
            req_q = GenRequest(long_prompt, max_tokens=8, temperature=0.0, top_p=1.0, stop_strings=[])
            req_q.cancelled.set()
            engine.submit(req_q)
            self.assertTrue(req_q.done_event.wait(timeout=5))
            self.assertEqual(req_q.result.get("error"), "cancelled")
            self.assertEqual(len(engine.prefix_cache._entries), 0)

            # 2. Active decode cancellation aborts early without running remaining tokens or saving turn prefix
            orig_sample = eng_mod.sample_token
            orig_sample_batch = eng_mod.sample_batch_tokens
            seen = [0]
            req_active = GenRequest(
                long_prompt,
                max_tokens=50,
                temperature=0.0,
                top_p=1.0,
                stop_strings=[],
                stream_queue=queue.Queue(),
            )

            def _cancel_after_two(*_a, **_kw):
                seen[0] += 1
                if seen[0] >= 2:
                    req_active.cancelled.set()
                return 10

            eng_mod.sample_token = _cancel_after_two
            eng_mod.sample_batch_tokens = lambda logits, temps, top_ps: [_cancel_after_two() for _ in temps]
            try:
                engine.prefix_cache.clear()
                engine.submit(req_active)
                self.assertTrue(req_active.done_event.wait(timeout=10))
                self.assertEqual(req_active.result.get("error"), "cancelled")
                self.assertLess(seen[0], 10)
            finally:
                eng_mod.sample_token = orig_sample
                eng_mod.sample_batch_tokens = orig_sample_batch
        finally:
            engine.stop()

    def test_sse_client_disconnect_cancels_active_gen_request(self):
        model = _tiny_model()
        tok = _FakeTokenizer()
        engine = InklingEngine(model, tok, max_batch=2, prefill_chunk=16, prefix_cache_gb=0.0)

        submitted: list[GenRequest] = []
        orig_submit = engine.submit

        def _capture_submit(req: GenRequest) -> GenRequest:
            submitted.append(req)
            return orig_submit(req)

        engine.submit = _capture_submit  # type: ignore[method-assign]

        orig_sample = eng_mod.sample_token
        orig_sample_batch = eng_mod.sample_batch_tokens
        tok_count = [0]

        def _slow_tok(*_a, **_kw):
            tok_count[0] += 1
            time.sleep(0.02)
            return 10

        eng_mod.sample_token = _slow_tok
        eng_mod.sample_batch_tokens = lambda logits, temps, top_ps: [_slow_tok() for _ in temps]

        handler = make_handler(engine, model_id="inkling-2-mini")
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            body = json.dumps({
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 200,
                "stream": True,
            }).encode("utf-8")
            raw_req = (
                f"POST /v1/chat/completions HTTP/1.0\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"\r\n"
            ).encode("ascii") + body

            sock = socket.create_connection(("127.0.0.1", port), timeout=5)
            sock.sendall(raw_req)
            # Wait for HTTP headers + first SSE chunk, then abruptly close client socket
            buf = b""
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
                if b"data: " in buf:
                    break
            sock.close()

            self.assertEqual(len(submitted), 1)
            gen_req = submitted[0]
            self.assertTrue(gen_req.done_event.wait(timeout=10))
            self.assertTrue(gen_req.cancelled.is_set())
            self.assertEqual(gen_req.result.get("error"), "cancelled")
            self.assertLess(tok_count[0], 100)
        finally:
            eng_mod.sample_token = orig_sample
            eng_mod.sample_batch_tokens = orig_sample_batch
            server.shutdown()
            server.server_close()
            engine.stop()

    def test_max_completion_tokens_cap_and_default_reasoning_effort(self):
        self.assertEqual(resolve_reasoning_effort({}), 0.9)
        self.assertEqual(resolve_reasoning_effort({}, default=0.4), 0.4)
        self.assertEqual(resolve_reasoning_effort({}, default=1.0), 0.99)
        self.assertEqual(resolve_reasoning_effort({"reasoning_effort": "low"}, default=0.4), "low")
        self.assertEqual(resolve_reasoning_effort({"enable_thinking": False}, default=0.4), "none")

        parsed = parse_args(["--max-completion-tokens", "8192", "--default-reasoning-effort", "0.4"])
        self.assertEqual(parsed.max_completion_tokens, 8192)
        self.assertAlmostEqual(parsed.default_reasoning_effort, 0.4)

        for bad_argv in (
            ["--max-completion-tokens", "0"],
            ["--default-reasoning-effort", "0.0"],
            ["--default-reasoning-effort", "1.2"],
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(bad_argv)

        model = _tiny_model()
        tok = _RecordingTokenizer()
        engine = InklingEngine(model, tok, max_batch=2, prefill_chunk=16, prefix_cache_gb=0.0)
        handler = make_handler(
            engine,
            model_id="inkling-2-mini",
            max_completion_tokens=4,
            default_reasoning_effort=0.35,
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{port}/v1/chat/completions"

            # Incoming max_completion_tokens=128000 is clamped to 4, omitted reasoning_effort uses 0.35
            req1 = urllib.request.Request(
                url,
                data=json.dumps({
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_completion_tokens": 128000,
                    "stream": False,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req1) as resp:
                res1 = json.loads(resp.read())
            self.assertLessEqual(res1["usage"]["completion_tokens"], 4)
            self.assertEqual(tok.recorded_efforts[-1], 0.35)

            # Smaller incoming max_tokens=2 and explicit reasoning_effort="medium" are preserved
            req2 = urllib.request.Request(
                url,
                data=json.dumps({
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2,
                    "reasoning_effort": "medium",
                    "stream": False,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2) as resp:
                res2 = json.loads(resp.read())
            self.assertLessEqual(res2["usage"]["completion_tokens"], 2)
            self.assertEqual(tok.recorded_efforts[-1], "medium")
        finally:
            server.shutdown()
            server.server_close()
            engine.stop()

    def test_multiturn_tool_call_saves_post_decode_prefix_and_hits(self):
        model = _tiny_model()
        vocab = {
            10: "<|message_model|>",
            11: "<|content_thinking|>",
            12: "think step",
            13: "<|end_message|>",
            14: "run_code",
            15: "<|content_invoke_tool_json|>",
            16: '{"name":"run_code","args":{"code":"print(1)"}}',
            17: "tool output",
            200000: "<|message_user|>",
            200006: "<|content_model_end_sampling|>",
        }
        tok = _FakeTokenizer(vocab)
        eng_cached = InklingEngine(model, tok, max_batch=2, prefill_chunk=32, prefix_cache_gb=0.1)
        eng_ref = InklingEngine(model, tok, max_batch=2, prefill_chunk=32, prefix_cache_gb=0.0)

        turn1_gen = [10, 11, 12, 13, 10, 14, 15, 16, 13, 200006]
        turn2_gen = [10, 14, 15, 16, 13, 200006]

        orig_sample = eng_mod.sample_token
        orig_sample_batch = eng_mod.sample_batch_tokens
        try:
            prompt_t1 = [20 + (i % 10) for i in range(132)]

            # Turn 1 with PrefixCache enabled -> finishes with tool_calls
            it1 = iter(turn1_gen)
            eng_mod.sample_token = lambda *a, **kw: next(it1)
            eng_mod.sample_batch_tokens = lambda logits, temps, top_ps: [next(it1) for _ in temps]

            r1 = GenRequest(prompt_t1, max_tokens=20, temperature=0.0, top_p=1.0, stop_strings=[])
            eng_cached.submit(r1)
            self.assertTrue(r1.done_event.wait(timeout=10))
            self.assertEqual(r1.result["finish_reason"], "tool_calls")
            self.assertEqual(len(r1.result["tool_calls"]), 1)

            # Turn 2 appends Turn 1's tokens + tool result tokens
            prompt_t2 = prompt_t1 + turn1_gen + [17, 13, 10]

            # Run Turn 2 on cached engine (restore default argmax sampling to test KV state parity!)
            eng_mod.sample_token = orig_sample
            eng_mod.sample_batch_tokens = orig_sample_batch

            r2_cached = GenRequest(prompt_t2, max_tokens=6, temperature=0.0, top_p=1.0, stop_strings=[])
            eng_cached.submit(r2_cached)
            self.assertTrue(r2_cached.done_event.wait(timeout=10))
            self.assertNotIn("error", r2_cached.result, r2_cached.result)

            expected_cached = len(prompt_t1) + len(turn1_gen) - 1
            self.assertEqual(
                r2_cached.result["usage"]["prompt_tokens_details"]["cached_tokens"],
                expected_cached,
            )
            self.assertGreater(
                r2_cached.result["usage"]["prompt_tokens_details"]["cached_tokens"],
                len(prompt_t1),
            )

            # Verify exact output parity against cold uncached reference engine
            r2_ref = GenRequest(prompt_t2, max_tokens=6, temperature=0.0, top_p=1.0, stop_strings=[])
            eng_ref.submit(r2_ref)
            self.assertTrue(r2_ref.done_event.wait(timeout=10))
            self.assertEqual(r2_cached.result.get("content"), r2_ref.result.get("content"))
            self.assertEqual(r2_cached.result.get("reasoning_content"), r2_ref.result.get("reasoning_content"))
            self.assertEqual(r2_cached.result.get("tool_calls"), r2_ref.result.get("tool_calls"))

            # Negative check: non-tool-call finish ("stop") should NOT add post-decode entry
            eng_cached.prefix_cache.clear()
            it_stop = iter([10, 12, 13, 200006])
            eng_mod.sample_token = lambda *a, **kw: next(it_stop)
            eng_mod.sample_batch_tokens = lambda logits, temps, top_ps: [next(it_stop) for _ in temps]
            r_stop = GenRequest(prompt_t1, max_tokens=10, temperature=0.0, top_p=1.0, stop_strings=[])
            eng_cached.submit(r_stop)
            self.assertTrue(r_stop.done_event.wait(timeout=10))
            self.assertEqual(r_stop.result["finish_reason"], "stop")
            self.assertEqual(list(eng_cached.prefix_cache._entries.keys()), [tuple(prompt_t1)])
            del turn2_gen
        finally:
            eng_mod.sample_token = orig_sample
            eng_mod.sample_batch_tokens = orig_sample_batch
            eng_cached.stop()
            eng_ref.stop()

    def test_multiturn_tool_call_post_decode_prefix_mtp(self):
        if mx.default_device() != mx.gpu:
            return
        from tests.test_engine import TestInklingEngine

        helper = TestInklingEngine()
        model = helper._build_synthetic_bf16_moe_model()
        for layer in model.model.layers:
            layer.mlp.e_score_correction_bias = mx.arange(8, dtype=mx.float32) * 2.0
        mx.eval(model.parameters())
        drafter = helper._build_synthetic_mtp_drafter(model)
        tok = _FakeTokenizer()
        eng_mtp = InklingEngine(
            model, tok, max_batch=2, prefill_chunk=32, prefix_cache_gb=0.1, drafter=drafter, spec_draft_k=4
        )
        eng_ref = InklingEngine(model, tok, max_batch=2, prefill_chunk=32, prefix_cache_gb=0.0)
        try:
            prompt_t1 = [20 + (i % 10) for i in range(132)]
            r1 = GenRequest(prompt_t1, max_tokens=20, temperature=0.0, top_p=1.0, stop_strings=[])
            r1_gen: list[int] = []
            orig_on_token = eng_mtp._on_token

            def _hook_on_token(seq, tok_id: int) -> None:
                orig_on_token(seq, tok_id)
                if seq.req is r1:
                    r1_gen.append(tok_id)
                    # Stop cleanly at the end of an MTP step (when tok_id == seq.next_token) after >= 6 tokens
                    if len(r1_gen) >= 6 and tok_id == seq.next_token and seq.finish_reason is None:
                        seq.parser.tool_calls = [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "run_code", "arguments": '{"code":"x=1"}'},
                            }
                        ]
                        seq.finish_reason = "stop"

            eng_mtp._on_token = _hook_on_token  # type: ignore[method-assign]
            try:
                eng_mtp.submit(r1)
                self.assertTrue(r1.done_event.wait(timeout=15))
            finally:
                eng_mtp._on_token = orig_on_token  # type: ignore[method-assign]

            self.assertNotIn("error", r1.result, r1.result)
            self.assertEqual(r1.result["finish_reason"], "tool_calls")
            self.assertGreaterEqual(len(r1_gen), 6)

            prompt_t2 = prompt_t1 + r1_gen + [17, 13, 10]
            r2_mtp = GenRequest(prompt_t2, max_tokens=12, temperature=0.0, top_p=1.0, stop_strings=[])
            eng_mtp.submit(r2_mtp)
            self.assertTrue(r2_mtp.done_event.wait(timeout=15))
            self.assertNotIn("error", r2_mtp.result, r2_mtp.result)
            self.assertEqual(
                r2_mtp.result["usage"]["prompt_tokens_details"]["cached_tokens"],
                len(prompt_t1) + len(r1_gen) - 1,
            )
            self.assertGreater(r2_mtp.result["metrics"]["mtp_steps"], 0)

            r2_ref = GenRequest(prompt_t2, max_tokens=12, temperature=0.0, top_p=1.0, stop_strings=[])
            eng_ref.submit(r2_ref)
            self.assertTrue(r2_ref.done_event.wait(timeout=15))
            self.assertEqual(r2_mtp.result.get("content"), r2_ref.result.get("content"))
            self.assertEqual(r2_mtp.result.get("reasoning_content"), r2_ref.result.get("reasoning_content"))
        finally:
            eng_mtp.stop()
            eng_ref.stop()

    def test_parser_tool_recovery_suite(self):
        import tests.test_parser_tool_recovery as tpr

        for fn_name in (
            "test_valid_invoke_json_parses_cleanly",
            "test_recovers_malformed_unescaped_quotes_in_run_code_block",
            "test_recovers_malformed_code_call_preserves_timeout",
            "test_recovers_leaked_tool_json_emitted_as_plain_text",
            "test_does_not_hijack_ordinary_json_in_prose",
        ):
            getattr(tpr, fn_name)()

        # Valid outer JSON containing JS strings must not be mutated
        valid_js = 'const a = "hello"; const b = "world"; console.log(a, b);'
        raw = (
            "<|message_model|>run_code<|content_invoke_tool_json|>"
            + json.dumps({"name": "run_code", "args": {"code": valid_js}})
            + "<|end_message|><|content_model_end_sampling|>"
        )
        parsed = parse_complete_output(raw)
        self.assertFalse(parsed["malformed"])
        self.assertEqual(json.loads(parsed["tool_calls"][0]["function"]["arguments"])["code"], valid_js)


if __name__ == "__main__":
    unittest.main()
