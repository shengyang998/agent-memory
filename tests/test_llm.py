"""Exercise the real request builder and response classification with an offline opener."""

import io
import json
import urllib.error
import urllib.request

import pytest

from agent_memory.llm import LLMError, LLMRunner, _http_status


def response(reason="stop", content='{"ok":true}', **extra):
    return {"choices": [{"finish_reason": reason, "message": {"content": content, **extra}}],
            "usage": {"completion_tokens": 100, "completion_tokens_details": {"reasoning_tokens": 95}}}


def setup_runner(monkeypatch, responses, **spec):
    calls = []

    class Opener:
        def open(self, req, timeout):
            calls.append((json.loads(req.data), timeout))
            data = responses.pop(0)
            if isinstance(data, bytes):
                raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, io.BytesIO(data))
            return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    return LLMRunner({"model": "test", "base_url": "http://localhost/v1", "max_tokens": 100, **spec}), calls


def test_length_retry_payload_and_deadline(monkeypatch):
    runner, calls = setup_runner(monkeypatch, [response("length", "", reasoning="thinking"), response()],
                                 temperature=None, token_param="max_completion_tokens",
                                 reasoning_effort="xhigh", max_retry_tokens=150)
    assert runner.complete_json("sys", "input") == {"ok": True}
    assert len(calls) == 2 and calls[1][1] <= calls[0][1]
    assert [p["max_completion_tokens"] for p, _ in calls] == [100, 150]
    assert [p["reasoning_effort"] for p, _ in calls] == ["xhigh", "high"]
    assert all("max_tokens" not in p and "temperature" not in p for p, _ in calls)


def test_three_requests_max_and_private_diagnostics(monkeypatch):
    incomplete = response("length", "", reasoning_content="private")
    runner, calls = setup_runner(monkeypatch, [b"format", incomplete, incomplete])
    with pytest.raises(LLMError) as err:
        runner.complete_json("hidden", "prompt")
    assert len(calls) == 3
    assert "response_format" in calls[0][0] and "response_format" not in calls[1][0]
    for value in ["attempt=3", "model=test", "completion_tokens=100", "reasoning_tokens=95",
                  "finish_reason=length", "content_chars=0", "reasoning_chars=7", "max_tokens=200"]:
        assert value in str(err.value)
    for private in ["private", "hidden", "prompt"]:
        assert private not in str(err.value)


@pytest.mark.parametrize("data", [
    response("content_filter"), response("refusal"), response(refusal="filtered"),
    response(content="", reasoning='{"ok":true}'), response("length"),
])
def test_never_accept_refused_empty_or_incomplete_json(monkeypatch, data):
    runner, calls = setup_runner(monkeypatch, [data], retry_on_length=False)
    with pytest.raises(LLMError):
        runner.complete_json("system", "question")
    assert len(calls) == 1


def test_http_snippet_redacted(monkeypatch):
    error = b"invalid option\x00\nAuthorization: Bearer private\nprompt"
    runner, calls = setup_runner(monkeypatch, [error, error], api_key="private")
    with pytest.raises(LLMError, match="^HTTP 400 model=test attempt=2$") as exc:
        runner.complete_json("system", "prompt")
    assert len(calls) == 2
    assert all(word not in str(exc.value) for word in ["private", "Authorization", "prompt", "\x00"])


def test_step_down_at_cap(monkeypatch):
    runner, calls = setup_runner(monkeypatch, [response("length"), response()],
                                 reasoning_effort="medium", max_retry_tokens=100)
    assert runner.complete_json("sys", "user")["ok"]
    assert calls[1][0]["reasoning_effort"] == "low" and calls[1][0]["max_tokens"] == 100


@pytest.mark.parametrize("status", [422, 500])
@pytest.mark.parametrize("fields, suffix", [
    (None, ""),
    ({"type": "internal", "code": "bad_request", "param": "private_token"}, ""),
    ({"type": "invalid_request_error", "code": "unsupported_value", "param": "timeout"},
     " type=invalid_request_error code=unsupported_value"),
])
def test_http_errors_allow_only_safe_tokens(monkeypatch, status, fields, suffix):
    body = b"private reasoning and prompt"
    if fields:
        body = json.dumps({"error": {"message": "private reasoning", **fields}}).encode()

    class Opener:
        def open(self, req, timeout):
            raise urllib.error.HTTPError(req.full_url, status, "hidden", {}, io.BytesIO(body))

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    runner = LLMRunner({"model": "test", "base_url": "http://localhost/v1"})
    with pytest.raises(LLMError) as error:
        runner.complete_json("system", "prompt")
    expected = f"HTTP {status} model=test attempt={2 if status == 422 else 1}"
    assert str(error.value) == expected + suffix


def test_expired_http_status_does_not_read():
    body = io.BytesIO(b'{"error":{"code":"timeout"}}')
    with urllib.error.HTTPError("http://localhost", 422, "bad", {}, body) as exc:
        assert _http_status(exc, 0) == ""
        assert body.tell() == 0


@pytest.mark.parametrize("key,value", [
    ("temperature", "low"), ("temperature", float("nan")), ("max_tokens", []),
    ("max_tokens", 1.5), ("max_retry_tokens", "unlimited"), ("timeout_s", 0), ("timeout_s", None),
])
def test_invalid_numeric_config(monkeypatch, key, value):
    runner, calls = setup_runner(monkeypatch, [], **{key: value})
    with pytest.raises(LLMError, match=key):
        runner.complete_json("system", "prompt")
    assert not calls


@pytest.mark.parametrize("one_shot", [True, False])
@pytest.mark.parametrize("slow", [True, False])
def test_response_size_and_deadline(monkeypatch, one_shot, slow):
    from agent_memory import llm

    clock = [0.0]
    requests = []

    class Response(io.BytesIO):
        def read(self, *args):
            if one_shot and args:
                raise TypeError
            if args:
                assert 0 < args[0] <= 65536
            requests.append(args)
            if slow:
                clock[0] += 1 if one_shot else 0.6
                return b"data"
            return b"x" * (args[0] if args else 2 * 1024 * 1024 + 1)

    class Opener:
        def open(self, req, timeout):
            return Response()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock[0])
    runner = LLMRunner({"model": "test", "base_url": "http://localhost/v1", "timeout_s": 1})
    with pytest.raises(LLMError, match="deadline" if slow else "2 MiB"):
        runner.complete_json("system", "prompt")
    assert len(requests) == (1 if one_shot else 2 if slow else 33)


def test_cli_runner_discards_stderr():
    import sys

    program = "import sys; sys.stderr.write(sys.stdin.read() + 'private reasoning'); sys.exit(9)"
    runner = LLMRunner({"provider": "cli", "command": [sys.executable, "-c", program], "is_cloud": False})
    with pytest.raises(LLMError) as error:
        runner.complete_json("system", "secret prompt")
    assert str(error.value) == "CLI runner exited with code 9"


def test_http_chunked_wire_response(monkeypatch):
    import http.client

    body = json.dumps(response()).encode()
    wire = (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" +
            b"".join(b"%x\r\n%s\r\n" % (len(chunk), chunk) for chunk in (body[:32], body[32:])) +
            b"0\r\n\r\n")

    class Socket:
        def makefile(self, mode):
            return io.BytesIO(wire)

    class Opener:
        def open(self, req, timeout):
            resp = http.client.HTTPResponse(Socket())
            resp.begin()
            return resp

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    runner = LLMRunner({"model": "test", "base_url": "http://localhost/v1"})
    assert runner.complete_json("sys", "question") == {"ok": True}
