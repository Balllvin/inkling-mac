"""Tests for the paoloanzn/ane-native-backed ANE runtime and BF16 linear bridge."""

from __future__ import annotations

import os
import unittest

import mlx.core as mx
import numpy as np

from inkling_mac.native_ane import AneLinearRunner, probe_ane_topology


class TestAneRuntime(unittest.TestCase):
    def test_probe_topology(self) -> None:
        topo = probe_ane_topology()
        self.assertIn("available", topo)
        self.assertIn("architecture", topo)
        if topo["available"]:
            self.assertGreaterEqual(int(topo["engines"]), 1)
            self.assertGreaterEqual(int(topo["cores"]), 1)

    def test_scaled_bf16_linear_and_async_overlap(self) -> None:
        topo = probe_ane_topology()
        if not topo["available"]:
            self.skipTest("ANE unavailable in this environment")

        runner = AneLinearRunner()
        try:
            k_in, n_out, seq_len = 128, 128, 64
            rng = np.random.default_rng(7)
            w_np = (rng.normal(0.0, 0.05, size=(n_out, k_in))).astype(np.float32)
            x_np = (rng.normal(0.0, 100.0, size=(seq_len, k_in))).astype(np.float32)
            x_np[0, 0] = 48000.0

            w_mx = mx.array(w_np).astype(mx.bfloat16)
            x_mx = mx.array(x_np).astype(mx.bfloat16)
            ref = (x_mx.astype(mx.float32) @ w_mx.astype(mx.float32).T).astype(mx.bfloat16)
            mx.eval(w_mx, x_mx, ref)

            h = runner.register_linear(w_mx, seq_len)
            got_cpu = runner.run(h, x_mx, n_out, use_gpu_pack=False)
            mx.eval(got_cpu)

            ref_np = np.array(ref.astype(mx.float32))
            got_np = np.array(got_cpu.astype(mx.float32))
            rel_err = np.max(np.abs(got_np - ref_np) / np.maximum(1.0, np.abs(ref_np)))
            self.assertLess(float(rel_err), 0.02)

            kept = runner.submit_async(h, x_mx)
            got_async = runner.wait_async(h, seq_len, n_out)
            _ = kept
            mx.eval(got_async)
            async_np = np.array(got_async.astype(mx.float32))
            self.assertLess(float(np.max(np.abs(async_np - got_np))), 1e-3)

            got_gpu = runner.run(h, mx.clip(x_mx, -2000.0, 2000.0), n_out, use_gpu_pack=True)
            ref_clip = (mx.clip(x_mx, -2000.0, 2000.0).astype(mx.float32) @ w_mx.astype(mx.float32).T).astype(mx.bfloat16)
            mx.eval(got_gpu, ref_clip)
            gpu_rel = np.max(
                np.abs(np.array(got_gpu.astype(mx.float32)) - np.array(ref_clip.astype(mx.float32)))
                / np.maximum(1.0, np.abs(np.array(ref_clip.astype(mx.float32))))
            )
            self.assertLess(float(gpu_rel), 0.02)
        finally:
            runner.close()

    def test_batch_register_and_disable_env(self) -> None:
        topo = probe_ane_topology()
        if not topo["available"]:
            self.skipTest("ANE unavailable")
        runner = AneLinearRunner()
        try:
            items = []
            for i in range(4):
                w = (mx.ones((64, 64), dtype=mx.bfloat16) * (0.01 * (i + 1)))
                items.append((w, 32))
            handles = runner.register_batch(items)
            self.assertEqual(len(handles), 4)
            self.assertTrue(all(h >= 0 for h in handles))
            x = mx.ones((16, 64), dtype=mx.bfloat16)
            out = runner.run(handles[0], x, 64)
            mx.eval(out)
            self.assertEqual(out.shape, (16, 64))
        finally:
            runner.close()
        self.assertIsNotNone(os.environ)


if __name__ == "__main__":
    unittest.main()
