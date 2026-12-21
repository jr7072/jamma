import pytest

from jamma.inference import (
    DEFAULT_NUM_PREDICT,
    JSON_GBNF,
    ChatMessage,
    ChatRequest,
    ChatUnsupportedError,
    CompletionStreamError,
    build_chat_body,
    schema_to_gbnf,
    translate_chat,
    translate_chat_stream,
)


def make_request(**overrides):
    payload = {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Say hi"},
        ],
    }
    payload.update(overrides)
    return ChatRequest(**payload)


# --- ChatMessage validation ------------------------------------------------------


def test_chat_message_rejects_unknown_role():
    with pytest.raises(ValueError, match="role"):
        ChatMessage(role="bogus", content="x")


def test_chat_request_rejects_empty_messages():
    with pytest.raises(ValueError, match="messages"):
        ChatRequest(model="m", messages=[])


def test_chat_request_rejects_bad_think_level():
    with pytest.raises(ValueError, match="think"):
        make_request(think="extra")


# --- build_chat_body -------------------------------------------------------------


def test_build_chat_body_forwards_messages_verbatim():
    tier_b, body = build_chat_body(make_request())

    # the Ollama message array maps one-to-one onto llama.cpp's
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Say hi"},
    ]
    assert body["stream"] is True  # Ollama's default
    assert tier_b == {}


def test_build_chat_body_respects_stream_flag():
    _, body = build_chat_body(make_request(stream=False))
    assert body["stream"] is False


def test_build_chat_body_tier_split_and_max_tokens_default():
    tier_b, body = build_chat_body(
        make_request(options={"num_ctx": 8192, "temperature": 0.3})
    )

    assert tier_b == {"num_ctx": 8192}
    assert body["temperature"] == 0.3
    assert body["max_tokens"] == DEFAULT_NUM_PREDICT
    assert "num_ctx" not in body


def test_build_chat_body_num_predict_maps_to_max_tokens():
    _, body = build_chat_body(make_request(options={"num_predict": 64}))
    assert body["max_tokens"] == 64
    assert "num_predict" not in body


def test_build_chat_body_json_format_attaches_grammar():
    tier_b, body = build_chat_body(make_request(format="json"))
    assert tier_b == {}
    assert body["grammar"] == JSON_GBNF


def test_build_chat_body_schema_format_attaches_generated_grammar():
    schema = {"properties": {"name": {"type": "string"}}, "required": ["name"]}
    _, body = build_chat_body(make_request(format=schema))
    assert body["grammar"] == schema_to_gbnf(schema)


def test_build_chat_body_think_absent_sends_nothing():
    _, body = build_chat_body(make_request())
    assert "reasoning_format" not in body
    assert "reasoning_effort" not in body


def test_build_chat_body_think_false_disables_reasoning():
    _, body = build_chat_body(make_request(think=False))
    assert body["reasoning_format"] == "none"
    assert "reasoning_effort" not in body


def test_build_chat_body_think_true_defaults_to_medium():
    _, body = build_chat_body(make_request(think=True))
    assert body["reasoning_effort"] == "medium"


def test_build_chat_body_think_level_passthrough():
    _, body = build_chat_body(make_request(think="high"))
    assert body["reasoning_effort"] == "high"


# --- build_chat_body v1 rejections (400 at the route) ----------------------------


@pytest.mark.parametrize(
    "overrides",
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
                {
                    "role": "tool",
                    "content": "result",
                },
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "hi", "images": ["iVBORw0KGgo="]},
            ]
        },
        {"logprobs": True},
        {"top_logprobs": 5},
    ],
)
def test_build_chat_body_rejects_unsupported_features(overrides):
    with pytest.raises(ChatUnsupportedError):
        build_chat_body(make_request(**overrides))


def test_build_chat_body_accepts_features_left_empty():
    # present-but-empty is fine: the 400 fires only when actually used
    tier_b, body = build_chat_body(
        make_request(
            messages=[
                {"role": "user", "content": "hi", "images": None, "tool_calls": None}
            ]
        )
    )
    assert tier_b == {}
    assert body["messages"] == [{"role": "user", "content": "hi"}]


# --- translate_chat ----------------------------------------------------------------


def test_translate_chat_maps_message_shape():
    # field names match the real llama.cpp /v1/chat/completions response
    data = {
        "choices": [
            {
                "finish_reason": "length",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello",
                    "reasoning_content": "Let me think...",
                },
            }
        ],
        "timings": {
            "prompt_n": 3,
            "prompt_ms": 100.0,
            "predicted_n": 10,
            "predicted_ms": 300.0,
        },
    }

    out = translate_chat("test-model", data)

    # Ollama chat shape: the answer and thinking live inside `message`
    assert out["message"] == {
        "role": "assistant",
        "content": "Hello",
        "thinking": "Let me think...",
    }
    assert out["done"] is True
    assert out["done_reason"] == "length"
    assert out["total_duration"] == 400_000_000
    assert out["prompt_eval_count"] == 3
    assert out["eval_count"] == 10


def test_translate_chat_stop_reason():
    data = {
        "choices": [{"finish_reason": "stop", "message": {"content": "x"}}],
        "timings": {},
    }
    out = translate_chat("m", data)
    assert out["done_reason"] == "stop"
    assert out["total_duration"] == 0


def test_translate_chat_no_thinking_key_when_model_did_not_reason():
    # Ollama omits message.thinking (not empty) when the model reasoned not
    data = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": "hi", "reasoning_content": ""},
            }
        ],
        "timings": {},
    }
    out = translate_chat("m", data)

    assert "thinking" not in out["message"]
    assert out["message"]["content"] == "hi"


# --- translate_chat_stream -----------------------------------------------------------


STREAM_TIMINGS = {
    "prompt_n": 3,
    "prompt_ms": 10.0,
    "predicted_n": 2,
    "predicted_ms": 100.0,
}


def _chunk(delta, finish_reason=None, **top):
    """One llama.cpp chat.completion.chunk, matching the live wire shape."""
    chunk = {
        "choices": [{"delta": delta, "finish_reason": finish_reason, "index": 0}],
        "object": "chat.completion.chunk",
    }
    chunk.update(top)
    return chunk


def test_translate_chat_stream_tokens_then_final():
    chunks = [
        _chunk({"content": "Hel"}),
        _chunk({"content": "lo"}),
        _chunk({}, finish_reason="stop", timings=STREAM_TIMINGS),
    ]
    events = list(translate_chat_stream("test-model", iter(chunks)))

    assert len(events) == 3
    assert events[0]["message"] == {"role": "assistant", "content": "Hel"}
    assert events[0]["done"] is False
    assert "thinking" not in events[0]["message"]
    assert events[1]["message"]["content"] == "lo"
    final = events[-1]
    assert final["done"] is True
    assert final["message"] == {"role": "assistant", "content": ""}
    assert final["done_reason"] == "stop"
    assert final["prompt_eval_count"] == 3
    assert final["eval_count"] == 2


def test_translate_chat_stream_thinking_events():
    # reasoning tokens stream as message.thinking events (content forced to
    # ""), answer tokens as content events; the terminal event carries no
    # thinking key (Ollama's exact convention)
    chunks = [
        _chunk({"reasoning_content": "Let me"}),
        _chunk({"reasoning_content": " think..."}),
        _chunk({"content": "4"}),
        _chunk({}, finish_reason="length", timings=STREAM_TIMINGS),
    ]
    events = list(translate_chat_stream("test-model", iter(chunks)))

    assert [e["message"]["content"] for e in events] == ["", "", "4", ""]
    assert [e["message"].get("thinking") for e in events] == [
        "Let me",
        " think...",
        None,
        None,
    ]
    assert all("thinking" not in e["message"] for e in events[2:])
    assert events[0]["done"] is False
    assert events[-1]["done"] is True
    assert events[-1]["done_reason"] == "length"


def test_translate_chat_stream_final_chunk_trailing_token_splits():
    chunks = [
        _chunk({"content": "a"}),
        _chunk({"content": "!"}, finish_reason="length", timings=STREAM_TIMINGS),
    ]
    events = list(translate_chat_stream("m", iter(chunks)))

    assert [e["message"]["content"] for e in events] == ["a", "!", ""]
    assert events[-1]["done"] is True
    assert events[-1]["done_reason"] == "length"


def test_translate_chat_stream_closes_with_done_event_when_unmarked():
    events = list(translate_chat_stream("m", iter([_chunk({"content": "x"})])))

    assert events[-1]["done"] is True
    assert events[-1]["message"] == {"role": "assistant", "content": ""}


def test_translate_chat_stream_error_chunk_raises():
    chunks = [_chunk({"content": "a"}), {"error": "grammar explosion"}]

    with pytest.raises(CompletionStreamError, match="grammar explosion"):
        list(translate_chat_stream("m", iter(chunks)))
