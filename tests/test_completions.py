import math
import re

import pytest

from jamma.inference import (
    DEFAULT_NUM_PREDICT,
    JSON_GBNF,
    CompletionStreamError,
    GenerateRequest,
    SchemaError,
    build_completion_body,
    parse_keep_alive,
    schema_to_gbnf,
    translate_completion,
    translate_completion_stream,
)


def make_request(**overrides):
    payload = {"model": "test-model", "prompt": "Say hi"}
    payload.update(overrides)
    return GenerateRequest(**payload)


# --- build_completion_body ------------------------------------------------------


def test_build_completion_body_defaults_and_tier_split():
    tier_b, body = build_completion_body(
        make_request(options={"num_ctx": 8192, "temperature": 0.3})
    )

    assert tier_b == {"num_ctx": 8192}
    # the prompt becomes a single user message in the chat body
    assert body["messages"] == [{"role": "user", "content": "Say hi"}]
    assert body["stream"] is True  # Ollama's default
    assert body["temperature"] == 0.3
    assert body["max_tokens"] == DEFAULT_NUM_PREDICT
    assert "num_ctx" not in body


def test_build_completion_body_respects_stream_flag():
    _, body = build_completion_body(make_request(stream=False))
    assert body["stream"] is False


def test_build_completion_body_system_becomes_system_message():
    _, body = build_completion_body(make_request(system="Be brief."))

    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Say hi"},
    ]


def test_build_completion_body_json_format_attaches_grammar():
    tier_b, body = build_completion_body(make_request(format="json"))

    assert tier_b == {}
    assert body["grammar"] == JSON_GBNF


def test_build_completion_body_schema_format_attaches_generated_grammar():
    schema = {"properties": {"name": {"type": "string"}}, "required": ["name"]}
    _, body = build_completion_body(make_request(format=schema))

    assert body["grammar"] == schema_to_gbnf(schema)


def test_build_completion_body_raw_suppresses_system_message():
    _, body = build_completion_body(
        make_request(raw=True, system="be brief", template="{{prompt}}")
    )

    # raw: no system message; the chat endpoint uses the model's own
    # template, so a custom one is not forwarded
    assert body["messages"] == [{"role": "user", "content": "Say hi"}]
    assert "template" not in body


# --- think ----------------------------------------------------------------------


def test_build_completion_body_think_absent_sends_nothing():
    _, body = build_completion_body(make_request())

    assert "reasoning_format" not in body
    assert "reasoning_effort" not in body


def test_build_completion_body_think_false_disables_reasoning():
    _, body = build_completion_body(make_request(think=False))

    assert body["reasoning_format"] == "none"
    assert "reasoning_effort" not in body


def test_build_completion_body_think_true_defaults_to_medium():
    _, body = build_completion_body(make_request(think=True))

    assert body["reasoning_effort"] == "medium"


def test_build_completion_body_think_level_passthrough():
    _, body = build_completion_body(make_request(think="high"))

    assert body["reasoning_effort"] == "high"


# --- parse_keep_alive -----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        (60, 60.0),
        ("30", 30.0),
        ("1.5m", 90.0),
        ("5m", 300.0),
        ("2h", 7200.0),
        ("1d", 86400.0),
        ("inf", math.inf),
    ],
)
def test_parse_keep_alive(raw, expected):
    assert parse_keep_alive(raw) == expected


@pytest.mark.parametrize("raw", ["soon", "-5", "5x", True])
def test_parse_keep_alive_invalid(raw):
    with pytest.raises(ValueError):
        parse_keep_alive(raw)


# --- translate_completion ---------------------------------------------------------


def test_translate_completion_maps_chat_fields():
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

    out = translate_completion("test-model", data)

    assert out["model"] == "test-model"
    assert out["response"] == "Hello"
    assert out["thinking"] == "Let me think..."
    assert out["done"] is True
    assert out["done_reason"] == "length"
    assert out["total_duration"] == 400_000_000
    assert out["prompt_eval_count"] == 3
    assert out["prompt_eval_duration"] == 100_000_000
    assert out["eval_count"] == 10
    assert out["eval_duration"] == 300_000_000


def test_translate_completion_stop_reason():
    data = {
        "choices": [{"finish_reason": "stop", "message": {"content": "x"}}],
        "timings": {},
    }
    out = translate_completion("m", data)

    assert out["done_reason"] == "stop"
    assert out["total_duration"] == 0


def test_translate_completion_no_thinking_key_when_model_did_not_reason():
    # Ollama's thinking field is omitempty: absent (not empty) when the
    # model produced no reasoning (think: false, non-reasoning model)
    data = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": "hi", "reasoning_content": ""},
            }
        ],
        "timings": {},
    }
    out = translate_completion("m", data)

    assert "thinking" not in out
    assert out["response"] == "hi"


# --- translate_completion_stream ---------------------------------------------------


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


def test_translate_completion_stream_tokens_then_final():
    chunks = [
        _chunk({"content": "Hel"}),
        _chunk({"content": "lo"}),
        _chunk({}, finish_reason="stop", timings=STREAM_TIMINGS),
    ]
    lines = list(translate_completion_stream("test-model", iter(chunks)))

    assert len(lines) == 3
    assert lines[0] == {
        "model": "test-model",
        "response": "Hel",
        "done": False,
        **{"created_at": lines[0]["created_at"]},
    }
    assert set(lines[0]) == {"model", "created_at", "response", "done"}
    assert lines[1]["response"] == "lo"
    assert lines[2]["done"] is True
    assert lines[2]["response"] == ""
    assert lines[2]["prompt_eval_count"] == 3
    assert lines[2]["eval_count"] == 2
    assert lines[2]["done_reason"] == "stop"


def test_translate_completion_stream_thinking_lines():
    # reasoning tokens stream as thinking lines (response forced to ""),
    # answer tokens as plain lines; the terminal stats line carries no
    # thinking key (Ollama's exact convention)
    chunks = [
        _chunk({"reasoning_content": "Let me"}),
        _chunk({"reasoning_content": " think..."}),
        _chunk({"content": "4"}),
        _chunk({}, finish_reason="length", timings=STREAM_TIMINGS),
    ]
    lines = list(translate_completion_stream("test-model", iter(chunks)))

    assert [line["response"] for line in lines] == ["", "", "4", ""]
    assert [line.get("thinking") for line in lines] == [
        "Let me",
        " think...",
        None,
        None,
    ]
    assert all("thinking" not in line for line in lines[2:])
    assert lines[0]["done"] is False
    assert lines[-1]["done"] is True
    assert lines[-1]["done_reason"] == "length"


def test_translate_completion_stream_final_chunk_trailing_token_splits():
    # a final chunk that also carries the last token: token line first,
    # then the stats line with an empty response (Ollama's shape)
    chunks = [
        _chunk({"content": "a"}),
        _chunk({"content": "!"}, finish_reason="length", timings=STREAM_TIMINGS),
    ]
    lines = list(translate_completion_stream("m", iter(chunks)))

    assert [line["response"] for line in lines] == ["a", "!", ""]
    assert lines[-1]["done"] is True
    assert lines[-1]["done_reason"] == "length"


def test_translate_completion_stream_closes_with_done_line_when_unmarked():
    lines = list(translate_completion_stream("m", iter([_chunk({"content": "x"})])))

    assert lines[-1]["done"] is True
    assert lines[-1]["response"] == ""


def test_translate_completion_stream_error_chunk_raises():
    chunks = [_chunk({"content": "a"}), {"error": "grammar explosion"}]

    with pytest.raises(CompletionStreamError, match="grammar explosion"):
        list(translate_completion_stream("m", iter(chunks)))


# --- schema_to_gbnf ---------------------------------------------------------------


def test_schema_to_gbnf_object_with_primitives():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "active": {"type": "boolean"},
        },
        "required": ["name"],
    }
    grammar = schema_to_gbnf(schema)
    root = grammar.splitlines()[0]

    # required keys are mandatory, optional keys are per-key `(...)?` groups
    # (zero-or-one: a JSON key may appear at most once); keys are JSON-quoted
    # in the output and pairs are comma-separated
    expected_root = (
        'root ::= "{" ws "\\"name\\"" ":" ws string '
        '("," ws "\\"age\\"" ":" ws number)? '
        '("," ws "\\"active\\"" ":" ws boolean)? "}" ws'
    )
    assert root == expected_root
    assert "string ::=" in grammar
    assert "number ::=" in grammar
    assert "boolean ::=" in grammar
    assert grammar.rstrip().endswith('ws ::= | " " | "\\n" [ \\t]{0,20}')


def test_schema_to_gbnf_string_enum():
    schema = {
        "properties": {"status": {"type": "string", "enum": ["ok", "bad"]}},
        "required": ["status"],
    }
    grammar = schema_to_gbnf(schema)

    assert 'enumstatus ::= ("\\"ok\\"" | "\\"bad\\"")' in grammar
    assert '"\\"status\\"" ":" ws enumstatus' in grammar


def test_schema_to_gbnf_array_of_numbers():
    schema = {"properties": {"scores": {"type": "array", "items": {"type": "number"}}}}
    grammar = schema_to_gbnf(schema)

    assert 'arrscores ::= "[" ws (number ("," ws number)*)? "]" ws' in grammar
    assert '"\\"scores\\"" ":" ws arrscores' in grammar


def test_schema_to_gbnf_nested_object():
    schema = {
        "properties": {
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
        }
    }
    grammar = schema_to_gbnf(schema)

    assert 'objaddress ::= "{" ws "\\"city\\"" ":" ws string "}" ws' in grammar
    assert '"\\"address\\"" ":" ws objaddress' in grammar


def test_schema_to_gbnf_special_key_names_are_safe():
    # underscores and other odd characters in JSON keys must not leak into
    # rule names (llama.cpp's GBNF parser rejects underscored names)
    schema = {
        "properties": {
            "my-key": {"type": "string", "enum": ["a", "b"]},
            "a.b": {"type": "array", "items": {"type": "number"}},
            "9lives": {"type": "object", "properties": {"z": {"type": "boolean"}}},
        }
    }
    grammar = schema_to_gbnf(schema)
    names = [line.split("::=")[0].strip() for line in grammar.splitlines()]

    assert all(re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", n) for n in names)
    assert len(names) == len(set(names))


@pytest.mark.parametrize(
    "schema",
    [
        "not a schema",
        {"type": "array"},
        {"type": "object"},  # no properties
        {"properties": {"x": {"type": "anyof"}}},  # unsupported type
        {"properties": {"x": {"type": "array", "items": {"type": "object"}}}},
        {"properties": {"x": {"type": "string", "enum": ["a", 1]}}},
        {"properties": {"x": {"type": "string", "enum": []}}},
        {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["missing"],
        },
    ],
)
def test_schema_to_gbnf_unsupported_raises(schema):
    with pytest.raises(SchemaError):
        schema_to_gbnf(schema)
