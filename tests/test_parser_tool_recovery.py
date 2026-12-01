"""Unit tests for InklingStreamParser malformed/leaked tool-call JSON recovery."""

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inkling_mac.parser import (
    CONTENT_TEXT,
    CONTENT_TOOL_JSON,
    END_MESSAGE,
    END_SAMPLING,
    MSG_MODEL,
    parse_complete_output,
)


def test_valid_invoke_json_parses_cleanly():
    raw = (
        f"{MSG_MODEL}run_code{CONTENT_TOOL_JSON}"
        '{"name":"run_code","args":{"code":"console.log(1);","description":"hi"}}'
        f"{END_MESSAGE}{END_SAMPLING}"
    )
    out = parse_complete_output(raw)
    assert out["malformed"] is False
    assert len(out["tool_calls"]) == 1
    assert out["tool_calls"][0]["function"]["name"] == "run_code"
    assert json.loads(out["tool_calls"][0]["function"]["arguments"])["code"] == "console.log(1);"


def test_recovers_malformed_unescaped_quotes_in_run_code_block():
    payload = (
        '{"name":"run_code","args":{"code":"const r = await tools.bash({ '
        'description: "Run test", command: "pytest -q", timeoutMs": 120000 });\\n'
        'console.log(r.stdout.text);","description":"Run test","timeoutMs":150000}}'
    )
    raw = f"{MSG_MODEL}run_code{CONTENT_TOOL_JSON}{payload}{END_MESSAGE}{END_SAMPLING}"
    out = parse_complete_output(raw)
    assert len(out["tool_calls"]) == 1
    args = json.loads(out["tool_calls"][0]["function"]["arguments"])
    assert "pytest -q" in args["code"]
    assert args["description"] == "Run test"
    assert args["timeoutMs"] == 150000


def test_recovers_malformed_code_call_preserves_timeout():
    payload = (
        '{"name":"run_code","args":{"code":"const r = await tools.bash({ '
        'command: "pytest -q" });","timeout":120000}}'
    )
    raw = f"{MSG_MODEL}run_code{CONTENT_TOOL_JSON}{payload}{END_MESSAGE}{END_SAMPLING}"
    out = parse_complete_output(raw)
    assert len(out["tool_calls"]) == 1
    args = json.loads(out["tool_calls"][0]["function"]["arguments"])
    assert "pytest -q" in args["code"]
    assert args["timeout"] == 120000
    assert "timeoutMs" not in args


def test_recovers_leaked_tool_json_emitted_as_plain_text():
    leaked = (
        'Let me run the tests.\n'
        '{"name":"run_code","args":{"code":"return await tools.bash({command:\\"echo ok\\",description:\\"t\\"})","description":"Check"}}'
    )
    raw = f"{MSG_MODEL}{CONTENT_TEXT}{leaked}{END_MESSAGE}{END_SAMPLING}"
    out = parse_complete_output(raw)
    assert out["malformed"] is True
    assert len(out["tool_calls"]) == 1
    assert out["tool_calls"][0]["function"]["name"] == "run_code"
    assert out["content"] == "Let me run the tests."


def test_does_not_hijack_ordinary_json_in_prose():
    raw = (
        f"{MSG_MODEL}{CONTENT_TEXT}"
        'The response schema is {"name": "user_record", "args": {"id": 42}}.'
        f"{END_MESSAGE}{END_SAMPLING}"
    )
    out = parse_complete_output(raw)
    assert out["tool_calls"] == []
    assert "user_record" in out["content"]
