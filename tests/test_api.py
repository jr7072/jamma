import json
import math
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_orchestrator import FakeClock, FakeDockerClient, FakeHttp, make_config

from jamma.api.main import app
from jamma.models.registry import ModelRegistry
from jamma.orchestrator import ActiveContainer

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolate_registry(tmp_path, monkeypatch):
    # Create a fresh registry for each test to avoid state leakage
    storage = tmp_path / "registry.json"
    reg = ModelRegistry(storage_path=str(storage))
    monkeypatch.setattr("jamma.api.main.registry", reg)
    return reg


@pytest.fixture(autouse=True)
def fake_orchestrator(isolate_registry, monkeypatch):
    # Every test gets an orchestrator bound to the isolated registry, with a
    # fake Docker client and an instantly healthy server
    from jamma.orchestrator import Orchestrator

    orch = Orchestrator(
        isolate_registry,
        FakeDockerClient(),
        reachable_host="localhost",
        health_timeout=5.0,
        http=FakeHttp([200]),
    )
    monkeypatch.setattr("jamma.api.main.orchestrator", orch)
    return orch


@pytest.fixture
def registered(isolate_registry):
    isolate_registry.add_model("test-model", make_config())
    return "test-model"


def test_version_route_returns_pyproject_version():
    # contract: the version served is the one in pyproject.toml
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    expected = tomllib.loads(pyproject.read_text())["project"]["version"]

    response = client.get("/api/version")
    assert response.status_code == 200
    assert response.json() == {"version": expected}


# Shape of a real llama.cpp /v1/chat/completions response (verified live)
LLAMA_COMPLETION = {
    "choices": [
        {
            "finish_reason": "stop",
            "index": 0,
            "message": {"role": "assistant", "content": "Hello there"},
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 12, "total_tokens": 17},
    "timings": {
        "prompt_n": 5,
        "prompt_ms": 200.0,
        "predicted_n": 12,
        "predicted_ms": 600.0,
    },
}


def _chat_sse(*chunks):
    """SSE lines for chat.completion.chunk payloads (the live wire shape)."""
    return [b"data: " + json.dumps(c).encode() for c in chunks]


LLAMA_CHAT_URL = "http://localhost:8080/v1/chat/completions"


def generate_payload(**overrides):
    payload = {"model": "test-model", "prompt": "Say hi", "stream": False}
    payload.update(overrides)
    return payload


def test_api_tags_empty():
    response = client.get("/api/tags")
    assert response.status_code == 200
    assert response.json() == {"models": []}


# --- /api/ps -----------------------------------------------------------------


def test_api_ps_empty():
    response = client.get("/api/ps")
    assert response.status_code == 200
    assert response.json() == {"models": []}


def test_api_ps_reports_loaded_model(
    isolate_registry, fake_orchestrator, requests_mock
):
    # shape follows Ollama's /api/ps (verified against a real Ollama server)
    config = make_config()
    config.details = {"format": "gguf", "context_length": 4096}
    isolate_registry.add_model("test-model", config)
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)
    assert client.post("/api/generate", json=generate_payload()).status_code == 200

    response = client.get("/api/ps")
    assert response.status_code == 200
    assert len(response.json()["models"]) == 1
    entry = response.json()["models"][0]
    assert entry["name"] == "test-model"
    assert entry["model"] == "test-model"
    assert entry["size"] == 1
    assert entry["size_vram"] == 1  # CPU serving: the whole model counts
    assert entry["digest"] == "d"
    assert entry["details"] == {"format": "gguf", "context_length": 4096}
    assert entry["context_length"] == 4096
    assert entry["runner"] == "llamacpp"
    # default keep_alive: the expiry sits ~5 minutes ahead
    expires_at = datetime.fromisoformat(entry["expires_at"])
    now = datetime.now(timezone.utc)
    assert 0 < (expires_at - now).total_seconds() <= 300


def test_api_ps_keep_alive_inf_omits_expires_at(
    registered, fake_orchestrator, requests_mock
):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)
    client.post("/api/generate", json=generate_payload(keep_alive="inf"))

    entry = client.get("/api/ps").json()["models"][0]

    assert "expires_at" not in entry


def test_api_ps_active_model_deleted_from_registry(fake_orchestrator):
    # container still running but the model was deleted out-of-band: report
    # empty rather than a ghost entry
    fake_orchestrator.active = ActiveContainer(
        name="ghost", fingerprint="x", url="http://localhost:8080", keep_alive=300.0
    )

    response = client.get("/api/ps")
    assert response.status_code == 200
    assert response.json() == {"models": []}


# --- error envelope (Ollama parity) -------------------------------------------


def test_error_body_uses_ollama_error_envelope(registered):
    # Ollama clients read ["error"], not FastAPI's ["detail"]
    response = client.post("/api/chat", json=chat_payload(tools=[{"type": "function"}]))

    assert response.status_code == 400
    body = response.json()
    assert "detail" not in body
    assert body == {"error": "tools (function calling) are not implemented in jamma v1"}


def test_validation_error_body_uses_ollama_error_envelope(registered):
    # Ollama answers 400 (not 422) for client input errors, with the reason
    # in the same single "error" string
    response = client.post("/api/chat", json=chat_payload(messages=[]))

    assert response.status_code == 400
    body = response.json()
    assert "detail" not in body
    assert isinstance(body["error"], str) and body["error"]


def test_api_create_success(model_dir):
    # 'model_dir' contains 'test.gguf'
    payload = {
        "name": "test:v1",
        "content": "MODEL test.gguf",
    }
    response = client.post("/api/create", json=payload)
    assert response.status_code == 200
    assert response.json()["status"] == "success"

    # Verify it's now in tags
    tags_resp = client.get("/api/tags")
    models = tags_resp.json()["models"]
    assert len(models) == 1
    assert models[0]["name"] == "test:v1"
    assert "size" in models[0]
    assert "digest" in models[0]
    assert "capabilities" in models[0]


def test_api_create_missing_model(model_dir):
    payload = {
        "name": "bad:v1",
        "content": "MODEL missing.gguf",
    }
    response = client.post("/api/create", json=payload)
    assert response.status_code == 400
    assert "is not a valid GGUF model" in response.json()["error"]


def test_api_create_unexpected_error_returns_500(monkeypatch, model_dir):
    # A non-ValueError failure inside the handler maps to a 500 with the error detail
    def boom(path):
        raise FileNotFoundError("model file vanished")

    monkeypatch.setattr("os.path.getsize", boom)

    payload = {
        "name": "test:v1",
        "content": "MODEL test.gguf",
    }
    response = client.post("/api/create", json=payload)
    assert response.status_code == 500
    assert "model file vanished" in response.json()["error"]


# --- /api/generate ------------------------------------------------------------


def test_generate_unknown_model_returns_404():
    response = client.post("/api/generate", json={"model": "ghost", "prompt": "hi"})
    assert response.status_code == 404
    assert "not registered" in response.json()["error"]


def test_generate_missing_prompt_returns_400(registered):
    response = client.post("/api/generate", json={"model": "test-model"})
    assert response.status_code == 400
    assert "prompt" in response.json()["error"]


def test_generate_happy_path(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "test-model"
    assert body["response"] == "Hello there"
    assert body["done"] is True
    assert body["done_reason"] == "stop"
    assert body["prompt_eval_count"] == 5
    assert body["eval_count"] == 12
    assert body["total_duration"] == int(0.8 * 1_000_000_000)
    assert body["prompt_eval_duration"] == int(0.2 * 1_000_000_000)
    assert body["eval_duration"] == int(0.6 * 1_000_000_000)

    # what was forwarded to the llama.cpp server
    forwarded = requests_mock.last_request.json()
    assert forwarded["messages"] == [{"role": "user", "content": "Say hi"}]
    assert forwarded["stream"] is False


def test_generate_token_limit_maps_to_done_reason_length(registered, requests_mock):
    # hitting max_tokens reports finish_reason "length"
    limited = {
        **LLAMA_COMPLETION,
        "choices": [{**LLAMA_COMPLETION["choices"][0], "finish_reason": "length"}],
    }
    requests_mock.post(LLAMA_CHAT_URL, json=limited)

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 200
    assert response.json()["done_reason"] == "length"


def test_generate_thinking_text_returned_when_model_reasoned(registered, requests_mock):
    # chat response with reasoning_content: Ollama's `thinking` field carries
    # it, separate from the answer in `response`
    reasoned = {
        **LLAMA_COMPLETION,
        "choices": [
            {
                **LLAMA_COMPLETION["choices"][0],
                "message": {
                    "role": "assistant",
                    "content": "4",
                    "reasoning_content": "2+2 is 4",
                },
            }
        ],
    }
    requests_mock.post(LLAMA_CHAT_URL, json=reasoned)

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "4"
    assert body["thinking"] == "2+2 is 4"


def test_generate_no_thinking_key_when_model_did_not_reason(registered, requests_mock):
    # omitempty parity: the thinking key is absent, not empty
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/generate", json=generate_payload(think=False))

    assert response.status_code == 200
    assert "thinking" not in response.json()
    assert requests_mock.last_request.json()["reasoning_format"] == "none"


def test_generate_tier_a_options_are_forwarded(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post(
        "/api/generate",
        json=generate_payload(options={"temperature": 0.2, "top_k": 40}),
    )

    assert response.status_code == 200
    forwarded = requests_mock.last_request.json()
    assert forwarded["temperature"] == 0.2
    assert forwarded["top_k"] == 40


def test_generate_num_predict_is_renamed_for_llama_cpp(registered, requests_mock):
    # Ollama calls it num_predict, the chat API expects max_tokens
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post(
        "/api/generate", json=generate_payload(options={"num_predict": 64})
    )

    assert response.status_code == 200
    forwarded = requests_mock.last_request.json()
    assert forwarded["max_tokens"] == 64
    assert "num_predict" not in forwarded


def test_generate_default_num_predict_applied_when_absent(registered, requests_mock):
    # a cap protects against models that never emit stop tokens
    from jamma.inference import DEFAULT_NUM_PREDICT

    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 200
    assert requests_mock.last_request.json()["max_tokens"] == DEFAULT_NUM_PREDICT


def test_generate_explicit_num_predict_overrides_default(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    client.post("/api/generate", json=generate_payload(options={"num_predict": 64}))

    assert requests_mock.last_request.json()["max_tokens"] == 64


def test_generate_num_predict_minus_one_opts_out_of_the_cap(registered, requests_mock):
    # explicit -1 is the unlimited escape hatch (Ollama parity)
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    client.post("/api/generate", json=generate_payload(options={"num_predict": -1}))

    assert requests_mock.last_request.json()["max_tokens"] == -1


def test_generate_num_thread_swaps_container_and_is_not_forwarded(
    registered, fake_orchestrator, requests_mock
):
    # num_thread is a launch flag (-t), so it is Tier B: swap, not forward
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post(
        "/api/generate", json=generate_payload(options={"num_thread": 8})
    )

    assert response.status_code == 200
    started = fake_orchestrator.docker.started
    assert started, "expected a container start for the Tier B change"
    command = started[-1]["command"]
    assert "-t" in command
    assert command[command.index("-t") + 1] == "8"
    assert "num_thread" not in requests_mock.last_request.json()


def test_generate_tier_b_options_swap_container_and_are_not_forwarded(
    registered, fake_orchestrator, requests_mock
):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post(
        "/api/generate", json=generate_payload(options={"num_ctx": 8192})
    )

    assert response.status_code == 200
    # the container was (re)launched with the requested context size
    started = fake_orchestrator.docker.started
    assert started, "expected a container start for the Tier B change"
    command = started[-1]["command"]
    assert "-c" in command
    assert "8192" in command
    # ...and the launch flag was not leaked into the request body
    assert "num_ctx" not in requests_mock.last_request.json()


def test_generate_upstream_error_returns_502(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, status_code=500, text="boom")

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 502
    assert "500" in response.json()["error"]
    assert len(requests_mock.request_history) == 1  # 500 is not retried


def test_generate_system_forwarded_as_system_message(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post(
        "/api/generate",
        json=generate_payload(system="Be brief.", template="{{prompt}}"),
    )

    assert response.status_code == 200
    forwarded = requests_mock.last_request.json()
    assert forwarded["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Say hi"},
    ]
    # the chat endpoint uses the model's own template; a custom one is not sent
    assert "template" not in forwarded


def test_generate_raw_suppresses_system_message(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post(
        "/api/generate",
        json=generate_payload(raw=True, system="Be brief.", template="{{prompt}}"),
    )

    assert response.status_code == 200
    forwarded = requests_mock.last_request.json()
    assert forwarded["messages"] == [{"role": "user", "content": "Say hi"}]


def test_generate_format_json_sends_grammar(registered, requests_mock):
    from jamma.inference import JSON_GBNF

    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/generate", json=generate_payload(format="json"))

    assert response.status_code == 200
    assert requests_mock.last_request.json()["grammar"] == JSON_GBNF


def test_generate_custom_json_schema_sends_generated_grammar(registered, requests_mock):
    from jamma.inference import schema_to_gbnf

    schema = {"properties": {"name": {"type": "string"}}, "required": ["name"]}
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/generate", json=generate_payload(format=schema))

    assert response.status_code == 200
    assert requests_mock.last_request.json()["grammar"] == schema_to_gbnf(schema)


def test_generate_unsupported_schema_returns_400(registered):
    response = client.post(
        "/api/generate",
        json=generate_payload(format={"type": "array"}),
    )
    assert response.status_code == 400
    assert "object" in response.json()["error"]


def test_generate_think_forwarded_to_completion_body(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/generate", json=generate_payload(think="high"))

    assert response.status_code == 200
    forwarded = requests_mock.last_request.json()
    assert forwarded["reasoning_effort"] == "high"


def test_generate_keep_alive_forwarded_to_orchestrator(
    registered, fake_orchestrator, requests_mock
):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/generate", json=generate_payload(keep_alive="5m"))

    assert response.status_code == 200
    assert fake_orchestrator.active.keep_alive == 300.0


def test_generate_keep_alive_inf(registered, fake_orchestrator, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    client.post("/api/generate", json=generate_payload(keep_alive="inf"))

    assert math.isinf(fake_orchestrator.active.keep_alive)


def test_generate_invalid_keep_alive_returns_400(registered):
    response = client.post("/api/generate", json=generate_payload(keep_alive="soon"))
    assert response.status_code == 400
    assert "keep_alive" in response.json()["error"]


def test_generate_invalid_think_rejected(registered):
    response = client.post("/api/generate", json=generate_payload(think="ultra"))
    assert response.status_code == 400


def test_generate_releases_reaper_hold_after_success(
    registered, fake_orchestrator, requests_mock
):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    client.post("/api/generate", json=generate_payload())

    assert fake_orchestrator._in_flight == 0


def test_generate_releases_reaper_hold_after_upstream_error(
    registered, fake_orchestrator, requests_mock
):
    requests_mock.post(LLAMA_CHAT_URL, status_code=500, text="boom")

    client.post("/api/generate", json=generate_payload())

    assert fake_orchestrator._in_flight == 0
    assert fake_orchestrator._forwarding == 0


def test_generate_releases_reaper_hold_on_unknown_model(fake_orchestrator):
    client.post("/api/generate", json={"model": "ghost", "prompt": "hi"})

    assert fake_orchestrator._in_flight == 0


# --- /api/generate streaming -----------------------------------------------------


class FakeStreamResponse:
    """Mimics a requests streaming response over SSE lines."""

    status_code = 200

    def __init__(self, lines):
        self._lines = list(lines)

    def iter_lines(self):
        yield from self._lines


def _fake_streaming_requests(monkeypatch, sse_lines):
    """Replace jamma.api.main.requests with a fake that streams SSE lines.

    Returns a dict capturing the forwarded call.
    """
    forwarded = {}

    def fake_post(url, json=None, timeout=None, stream=False):
        forwarded["url"] = url
        forwarded["json"] = json
        forwarded["stream"] = stream
        return FakeStreamResponse(sse_lines)

    monkeypatch.setattr(
        "jamma.api.main.requests",
        SimpleNamespace(
            post=fake_post,
            exceptions=SimpleNamespace(RequestException=Exception),
        ),
    )
    return forwarded


def _ndjson_lines(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_generate_streaming_returns_ollama_ndjson(registered, monkeypatch):
    sse = _chat_sse(
        {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None, "index": 0}]},
        {"choices": [{"delta": {"content": "lo"}, "finish_reason": None, "index": 0}]},
        {
            "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],
            "timings": {
                "prompt_n": 2,
                "prompt_ms": 5.0,
                "predicted_n": 2,
                "predicted_ms": 50.0,
            },
        },
    )
    forwarded = _fake_streaming_requests(monkeypatch, sse)

    response = client.post(
        "/api/generate",
        json=generate_payload(stream=True, options={"num_predict": 32}),
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    lines = _ndjson_lines(response)
    assert [line["response"] for line in lines] == ["Hel", "lo", ""]
    assert lines[0]["done"] is False
    assert lines[-1]["done"] is True
    assert lines[-1]["done_reason"] == "stop"
    assert lines[-1]["eval_count"] == 2
    assert lines[-1]["prompt_eval_count"] == 2
    # the upstream request was made streaming
    assert forwarded["stream"] is True
    assert forwarded["json"]["stream"] is True


def test_generate_streaming_thinking_chunks_match_ollama_shape(registered, monkeypatch):
    # thinking tokens: {"response": "", "thinking": tok}; answer tokens:
    # plain response lines with NO thinking key; terminal line: stats, no
    # thinking key (Ollama's exact wire convention)
    sse = _chat_sse(
        {
            "choices": [
                {
                    "delta": {"reasoning_content": "Let me"},
                    "finish_reason": None,
                    "index": 0,
                }
            ]
        },
        {"choices": [{"delta": {"content": "4"}, "finish_reason": None, "index": 0}]},
        {
            "choices": [{"delta": {}, "finish_reason": "length", "index": 0}],
            "timings": {
                "prompt_n": 2,
                "prompt_ms": 5.0,
                "predicted_n": 3,
                "predicted_ms": 50.0,
            },
        },
    )
    forwarded = _fake_streaming_requests(monkeypatch, sse)

    response = client.post(
        "/api/generate", json=generate_payload(stream=True, think=True)
    )

    assert response.status_code == 200
    lines = _ndjson_lines(response)
    assert lines[0] == {
        "model": "test-model",
        "response": "",
        "thinking": "Let me",
        "done": False,
        **{"created_at": lines[0]["created_at"]},
    }
    assert set(lines[0]) == {"model", "created_at", "response", "thinking", "done"}
    assert lines[1]["response"] == "4"
    assert "thinking" not in lines[1]
    assert lines[-1]["done"] is True
    assert lines[-1]["response"] == ""
    assert "thinking" not in lines[-1]
    assert lines[-1]["done_reason"] == "length"
    assert lines[-1]["eval_count"] == 3
    # think: true maps to a medium reasoning effort on the chat body
    assert forwarded["json"]["reasoning_effort"] == "medium"


def test_generate_streaming_error_chunk_emits_ollama_error_line(
    registered, fake_orchestrator, monkeypatch
):
    # a mid-stream server error travels in-band as an Ollama error line and
    # is never retried: the 200 status is already on the wire
    sleeps = _pin_retry_config(monkeypatch)
    sse = _chat_sse(
        {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None, "index": 0}]},
        {"error": "grammar explosion"},
    )
    calls = _fake_retry_requests(monkeypatch, [FakeStreamResponse(sse)])

    response = client.post("/api/generate", json=generate_payload(stream=True))

    assert response.status_code == 200
    lines = _ndjson_lines(response)
    assert lines[0]["response"] == "Hel"
    assert lines[-1] == {"error": "grammar explosion"}
    assert len(calls) == 1  # mid-stream: no retry
    assert sleeps == []
    assert fake_orchestrator._in_flight == 0
    assert fake_orchestrator._forwarding == 0


def test_generate_streaming_releases_reaper_hold_after_body_consumed(
    registered, fake_orchestrator, monkeypatch
):
    # the hold must survive until the body is fully consumed, then be
    # released: while streaming, the reaper must not stop the container
    sse = _chat_sse(
        {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None, "index": 0}]},
        {
            "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],
            "timings": {
                "prompt_n": 2,
                "prompt_ms": 5.0,
                "predicted_n": 2,
                "predicted_ms": 50.0,
            },
        },
    )
    _fake_streaming_requests(monkeypatch, sse)

    response = client.post(
        "/api/generate",
        json=generate_payload(stream=True),
    )
    assert response.status_code == 200
    _ = response.text  # consume the streamed body (runs tracked_lines to end)

    assert fake_orchestrator._in_flight == 0


def test_generate_unhealthy_server_returns_503(isolate_registry, monkeypatch):
    from jamma.orchestrator import Orchestrator

    isolate_registry.add_model("test-model", make_config())
    clock = FakeClock()
    orch = Orchestrator(
        isolate_registry,
        FakeDockerClient(),
        health_timeout=0.5,
        poll_interval=0.1,
        http=FakeHttp([503]),
        clock=clock,
        sleeper=clock.advance,
    )
    monkeypatch.setattr("jamma.api.main.orchestrator", orch)

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 503
    assert "did not become healthy" in response.json()["error"]


# --- /api/generate retry -------------------------------------------------------


class FakeConnectionError(Exception):
    """Stands in for requests.exceptions.ConnectionError in the fakes."""


def _response(status_code, text="", payload=None):
    def _json():
        return payload if payload is not None else json.loads(text)

    return SimpleNamespace(
        status_code=status_code,
        text=text,
        json=_json,
        close=lambda: None,
    )


def _fake_retry_requests(monkeypatch, outcomes):
    """Replace jamma.api.main.requests with a fake whose POSTs return the
    outcomes in order (a response object, or an exception instance to raise);
    the last outcome repeats. Records every call."""
    calls = []

    class FakeRequests:
        exceptions = SimpleNamespace(
            RequestException=Exception,
            ConnectionError=FakeConnectionError,
        )

        @staticmethod
        def post(url, json=None, timeout=None, stream=False):
            outcome = outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]
            calls.append({"url": url, "json": json, "stream": stream})
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    monkeypatch.setattr("jamma.api.main.requests", FakeRequests)
    return calls


def _pin_retry_config(monkeypatch, retries=5, base_delay=0.5):
    """Fix the retry knobs and record backoff sleeps instead of sleeping."""
    monkeypatch.setattr("jamma.api.main.GENERATE_RETRIES", retries)
    monkeypatch.setattr("jamma.api.main.GENERATE_RETRY_BASE_DELAY", base_delay)
    sleeps = []
    monkeypatch.setattr("jamma.api.main.time.sleep", sleeps.append)
    return sleeps


def test_generate_retries_upstream_503_then_succeeds(
    registered, fake_orchestrator, monkeypatch
):
    # upstream 503 "server is shutting down": the container went away under us;
    # restart and try again
    sleeps = _pin_retry_config(monkeypatch)
    calls = _fake_retry_requests(
        monkeypatch,
        [
            _response(503, text='{"error":{"message":"server is shutting down"}}'),
            _response(200, payload=LLAMA_COMPLETION),
        ],
    )

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 200
    assert response.json()["response"] == "Hello there"
    assert len(calls) == 2
    assert sleeps == [0.5]
    # the dead container was replaced by a fresh one for the second attempt
    assert len(fake_orchestrator.docker.started) == 2
    # no leaked holds or forward windows
    assert fake_orchestrator._in_flight == 0
    assert fake_orchestrator._forwarding == 0


def test_generate_upstream_503_exhausts_retries_with_exponential_backoff(
    registered, fake_orchestrator, monkeypatch
):
    sleeps = _pin_retry_config(monkeypatch, retries=5)
    calls = _fake_retry_requests(
        monkeypatch,
        [_response(503, text='{"error":{"message":"server is shutting down"}}')],
    )

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 502
    assert "503" in response.json()["error"]
    assert len(calls) == 5  # exactly the retry budget, no more
    assert sleeps == [0.5, 1.0, 2.0, 4.0]  # exponential backoff between attempts
    # one hold for the whole request, released once; windows balanced
    assert fake_orchestrator._in_flight == 0
    assert fake_orchestrator._forwarding == 0


def test_generate_retries_connection_errors_then_succeeds(
    registered, fake_orchestrator, monkeypatch
):
    sleeps = _pin_retry_config(monkeypatch)
    calls = _fake_retry_requests(
        monkeypatch,
        [
            FakeConnectionError("connection refused"),
            _response(200, payload=LLAMA_COMPLETION),
        ],
    )

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 200
    assert len(calls) == 2
    assert sleeps == [0.5]
    assert fake_orchestrator._in_flight == 0
    assert fake_orchestrator._forwarding == 0


def test_generate_connection_error_exhausts_retries(
    registered, fake_orchestrator, monkeypatch
):
    sleeps = _pin_retry_config(monkeypatch, retries=3)
    calls = _fake_retry_requests(
        monkeypatch, [FakeConnectionError("connection refused")]
    )

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 502
    assert "connection refused" in response.json()["error"]
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]


def test_generate_upstream_500_is_not_retried(
    registered, fake_orchestrator, monkeypatch
):
    # a real server error (500) is not "the server went away": fail fast
    sleeps = _pin_retry_config(monkeypatch)
    calls = _fake_retry_requests(monkeypatch, [_response(500, text="boom")])

    response = client.post("/api/generate", json=generate_payload())

    assert response.status_code == 502
    assert len(calls) == 1
    assert sleeps == []
    assert fake_orchestrator._in_flight == 0
    assert fake_orchestrator._forwarding == 0


def test_generate_streaming_retries_503_headers_then_streams(
    registered, fake_orchestrator, monkeypatch
):
    # a 503 on the headers of a streaming request is pre-first-byte: retry
    sleeps = _pin_retry_config(monkeypatch)
    sse = _chat_sse(
        {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None, "index": 0}]},
        {
            "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],
            "timings": {
                "prompt_n": 2,
                "prompt_ms": 5.0,
                "predicted_n": 2,
                "predicted_ms": 50.0,
            },
        },
    )
    calls = _fake_retry_requests(
        monkeypatch, [_response(503, text="shutting down"), FakeStreamResponse(sse)]
    )

    response = client.post("/api/generate", json=generate_payload(stream=True))

    assert response.status_code == 200
    lines = _ndjson_lines(response)
    assert [line["response"] for line in lines] == ["Hel", ""]
    assert len(calls) == 2
    assert sleeps == [0.5]
    assert fake_orchestrator._in_flight == 0
    assert fake_orchestrator._forwarding == 0


# --- /api/chat -------------------------------------------------------------------


def chat_payload(**overrides):
    payload = {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Say hi"},
        ],
        "stream": False,
    }
    payload.update(overrides)
    return payload


def test_chat_unknown_model_returns_404():
    response = client.post(
        "/api/chat",
        json={"model": "ghost", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 404
    assert "not registered" in response.json()["error"]


def test_chat_empty_messages_rejected(registered):
    response = client.post("/api/chat", json=chat_payload(messages=[]))
    assert response.status_code == 400


def test_chat_invalid_role_rejected(registered):
    response = client.post(
        "/api/chat",
        json=chat_payload(messages=[{"role": "bogus", "content": "hi"}]),
    )
    assert response.status_code == 400


def test_chat_happy_path(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/chat", json=chat_payload())

    assert response.status_code == 200
    body = response.json()
    # Ollama chat shape: the answer lives inside `message`
    assert body["model"] == "test-model"
    assert body["message"]["role"] == "assistant"
    assert body["message"]["content"] == "Hello there"
    assert body["done"] is True
    assert body["done_reason"] == "stop"
    assert body["prompt_eval_count"] == 5
    assert body["eval_count"] == 12

    # the Ollama message array forwarded verbatim to the llama.cpp server
    forwarded = requests_mock.last_request.json()
    assert forwarded["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Say hi"},
    ]
    assert forwarded["stream"] is False


def test_chat_multi_turn_messages_forwarded(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post(
        "/api/chat",
        json=chat_payload(
            messages=[
                {"role": "user", "content": "What's my name?"},
                {"role": "assistant", "content": "I don't know."},
                {"role": "user", "content": "It's Juan."},
            ]
        ),
    )

    assert response.status_code == 200
    forwarded = requests_mock.last_request.json()
    assert [m["role"] for m in forwarded["messages"]] == [
        "user",
        "assistant",
        "user",
    ]


def test_chat_thinking_lives_inside_message(registered, requests_mock):
    # unlike /api/generate (top-level `thinking`), chat puts it in `message`
    reasoned = {
        **LLAMA_COMPLETION,
        "choices": [
            {
                **LLAMA_COMPLETION["choices"][0],
                "message": {
                    "role": "assistant",
                    "content": "4",
                    "reasoning_content": "2+2 is 4",
                },
            }
        ],
    }
    requests_mock.post(LLAMA_CHAT_URL, json=reasoned)

    response = client.post("/api/chat", json=chat_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["message"]["content"] == "4"
    assert body["message"]["thinking"] == "2+2 is 4"
    assert "thinking" not in body  # not duplicated at the top level


def test_chat_no_thinking_key_when_model_did_not_reason(registered, requests_mock):
    # omitempty parity: message.thinking is absent, not empty
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/chat", json=chat_payload(think=False))

    assert response.status_code == 200
    assert "thinking" not in response.json()["message"]
    assert requests_mock.last_request.json()["reasoning_format"] == "none"


def test_chat_tier_a_options_are_forwarded(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post(
        "/api/chat",
        json=chat_payload(options={"temperature": 0.2, "top_k": 40}),
    )

    assert response.status_code == 200
    forwarded = requests_mock.last_request.json()
    assert forwarded["temperature"] == 0.2
    assert forwarded["top_k"] == 40


def test_chat_num_predict_is_renamed_for_llama_cpp(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/chat", json=chat_payload(options={"num_predict": 64}))

    assert response.status_code == 200
    forwarded = requests_mock.last_request.json()
    assert forwarded["max_tokens"] == 64
    assert "num_predict" not in forwarded


def test_chat_tier_b_options_swap_container_and_are_not_forwarded(
    registered, fake_orchestrator, requests_mock
):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/chat", json=chat_payload(options={"num_ctx": 8192}))

    assert response.status_code == 200
    started = fake_orchestrator.docker.started
    assert started, "expected a container start for the Tier B change"
    command = started[-1]["command"]
    assert "-c" in command
    assert "8192" in command
    assert "num_ctx" not in requests_mock.last_request.json()


def test_chat_format_json_sends_grammar(registered, requests_mock):
    from jamma.inference import JSON_GBNF

    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/chat", json=chat_payload(format="json"))

    assert response.status_code == 200
    assert requests_mock.last_request.json()["grammar"] == JSON_GBNF


def test_chat_think_forwarded_to_chat_body(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/chat", json=chat_payload(think="high"))

    assert response.status_code == 200
    assert requests_mock.last_request.json()["reasoning_effort"] == "high"


def test_chat_keep_alive_forwarded_to_orchestrator(
    registered, fake_orchestrator, requests_mock
):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    response = client.post("/api/chat", json=chat_payload(keep_alive="5m"))

    assert response.status_code == 200
    assert fake_orchestrator.active.keep_alive == 300.0


def test_chat_invalid_keep_alive_returns_400(registered):
    response = client.post("/api/chat", json=chat_payload(keep_alive="soon"))
    assert response.status_code == 400
    assert "keep_alive" in response.json()["error"]


def test_chat_invalid_think_rejected(registered):
    response = client.post("/api/chat", json=chat_payload(think="ultra"))
    assert response.status_code == 400


def test_chat_upstream_error_returns_502(registered, requests_mock):
    requests_mock.post(LLAMA_CHAT_URL, status_code=500, text="boom")

    response = client.post("/api/chat", json=chat_payload())

    assert response.status_code == 502
    assert "500" in response.json()["error"]


def test_chat_releases_reaper_hold_after_success(
    registered, fake_orchestrator, requests_mock
):
    requests_mock.post(LLAMA_CHAT_URL, json=LLAMA_COMPLETION)

    client.post("/api/chat", json=chat_payload())

    assert fake_orchestrator._in_flight == 0
    assert fake_orchestrator._forwarding == 0


def test_chat_releases_reaper_hold_on_unknown_model(fake_orchestrator):
    client.post(
        "/api/chat",
        json={"model": "ghost", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert fake_orchestrator._in_flight == 0


# --- /api/chat v1 rejections (400) ------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": [{"type": "function", "function": {"name": "f"}}]},
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "1", "function": {"name": "f"}}],
                },
                {"role": "user", "content": "hi"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "tool", "content": "result"},
            ]
        },
        {"messages": [{"role": "user", "content": "hi", "images": ["iVBORw0KGgo="]}]},
        {"logprobs": True},
        {"top_logprobs": 5},
    ],
)
def test_chat_unsupported_features_rejected_with_400(registered, extra):
    response = client.post("/api/chat", json=chat_payload(**extra))
    assert response.status_code == 400
    assert "not implemented in jamma v1" in response.json()["error"]


# --- /api/chat streaming ---------------------------------------------------------


def test_chat_streaming_returns_ollama_ndjson(registered, monkeypatch):
    sse = _chat_sse(
        {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None, "index": 0}]},
        {"choices": [{"delta": {"content": "lo"}, "finish_reason": None, "index": 0}]},
        {
            "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],
            "timings": {
                "prompt_n": 2,
                "prompt_ms": 5.0,
                "predicted_n": 2,
                "predicted_ms": 50.0,
            },
        },
    )
    forwarded = _fake_streaming_requests(monkeypatch, sse)

    response = client.post(
        "/api/chat", json=chat_payload(stream=True, options={"num_predict": 32})
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    lines = _ndjson_lines(response)
    assert [line["message"]["content"] for line in lines] == ["Hel", "lo", ""]
    assert lines[0]["message"]["role"] == "assistant"
    assert lines[0]["done"] is False
    assert lines[-1]["done"] is True
    assert lines[-1]["done_reason"] == "stop"
    assert lines[-1]["eval_count"] == 2
    # the upstream request was made streaming with the full message array
    assert forwarded["stream"] is True
    assert forwarded["json"]["stream"] is True
    assert [m["role"] for m in forwarded["json"]["messages"]] == [
        "system",
        "user",
    ]


def test_chat_streaming_thinking_events_match_ollama_shape(registered, monkeypatch):
    # thinking tokens: message.thinking with content ""; answer tokens:
    # message.content with no thinking key; terminal event: stats, no
    # thinking key (Ollama's exact wire convention)
    sse = _chat_sse(
        {
            "choices": [
                {
                    "delta": {"reasoning_content": "Let me"},
                    "finish_reason": None,
                    "index": 0,
                }
            ]
        },
        {"choices": [{"delta": {"content": "4"}, "finish_reason": None, "index": 0}]},
        {
            "choices": [{"delta": {}, "finish_reason": "length", "index": 0}],
            "timings": {
                "prompt_n": 2,
                "prompt_ms": 5.0,
                "predicted_n": 3,
                "predicted_ms": 50.0,
            },
        },
    )
    _fake_streaming_requests(monkeypatch, sse)

    response = client.post("/api/chat", json=chat_payload(stream=True, think=True))

    assert response.status_code == 200
    lines = _ndjson_lines(response)
    assert lines[0] == {
        "model": "test-model",
        "message": {"role": "assistant", "thinking": "Let me", "content": ""},
        "done": False,
        **{"created_at": lines[0]["created_at"]},
    }
    assert set(lines[0]) == {"model", "created_at", "message", "done"}
    assert lines[1]["message"]["content"] == "4"
    assert "thinking" not in lines[1]["message"]
    assert lines[-1]["done"] is True
    assert lines[-1]["message"] == {"role": "assistant", "content": ""}
    assert lines[-1]["done_reason"] == "length"
    assert lines[-1]["eval_count"] == 3


def test_chat_streaming_error_chunk_emits_ollama_error_line(
    registered, fake_orchestrator, monkeypatch
):
    # a mid-stream server error travels in-band as an Ollama error line
    sleeps = _pin_retry_config(monkeypatch)
    sse = _chat_sse(
        {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None, "index": 0}]},
        {"error": "grammar explosion"},
    )
    calls = _fake_retry_requests(monkeypatch, [FakeStreamResponse(sse)])

    response = client.post("/api/chat", json=chat_payload(stream=True))

    assert response.status_code == 200
    lines = _ndjson_lines(response)
    assert lines[0]["message"]["content"] == "Hel"
    assert lines[-1] == {"error": "grammar explosion"}
    assert len(calls) == 1  # mid-stream: no retry
    assert sleeps == []
    assert fake_orchestrator._in_flight == 0
    assert fake_orchestrator._forwarding == 0


def test_chat_streaming_releases_reaper_hold_after_body_consumed(
    registered, fake_orchestrator, monkeypatch
):
    sse = _chat_sse(
        {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None, "index": 0}]},
        {
            "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],
            "timings": {
                "prompt_n": 2,
                "prompt_ms": 5.0,
                "predicted_n": 2,
                "predicted_ms": 50.0,
            },
        },
    )
    _fake_streaming_requests(monkeypatch, sse)

    response = client.post("/api/chat", json=chat_payload(stream=True))
    assert response.status_code == 200
    _ = response.text  # consume the streamed body (runs tracked_lines to end)

    assert fake_orchestrator._in_flight == 0
