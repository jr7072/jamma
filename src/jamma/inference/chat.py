"""Helpers for the /api/chat route (Ollama chat contract).

Like completions.py, this module has no FastAPI dependency so the logic
stays unit-testable without the app. The message array forwards verbatim
to llama.cpp's /v1/chat/completions — the one conversion is on the way
back: ``reasoning_content`` becomes Ollama's ``message.thinking``.

v1 deliberately rejects (400) the Ollama features this llama.cpp build
cannot serve: tools/tool_calls/tool-role messages, images in messages,
logprobs. They are tracked in COMPATIBILITY.md for a future version.
"""

from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from pydantic import BaseModel, Field, field_validator

from jamma.orchestrator import TIER_B_OPTIONS

from .common import (
    DEFAULT_NUM_PREDICT,
    THINK_LEVELS,
    TIER_A_NAME_MAP,
    CompletionStreamError,
    _delta,
    _done_reason,
    _stats,
    think_args,
)
from .grammar import JSON_GBNF, schema_to_gbnf


class ChatUnsupportedError(ValueError):
    """Raised when a chat feature is requested that jamma v1 rejects.

    The route maps this to a 400 with the reason: failing loudly beats
    silently dropping a feature the client expects to work.
    """


# Ollama's chat message roles (api/types.go)
CHAT_ROLES = ("system", "user", "assistant", "tool")


class ChatMessage(BaseModel):
    role: str
    content: str
    images: Optional[List[str]] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None

    @field_validator("role")
    @classmethod
    def _validate_role(cls, v: str) -> str:
        if v not in CHAT_ROLES:
            raise ValueError(f"role must be one of {', '.join(CHAT_ROLES)}")
        return v


class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage] = Field(min_length=1)
    tools: Optional[List[Dict[str, Any]]] = None
    format: Union[str, Dict[str, Any], None] = None
    options: Optional[Dict[str, Any]] = None
    # Ollama streams by default; the route honours this with NDJSON output
    stream: bool = True
    think: Union[bool, str, None] = None
    keep_alive: Union[str, int, float, None] = None
    # accepted for Ollama compatibility, rejected when actually used (v1)
    logprobs: Optional[bool] = None
    top_logprobs: Optional[int] = None

    @field_validator("think")
    @classmethod
    def _validate_think(cls, v: Union[bool, str, None]):
        if isinstance(v, str) and v not in THINK_LEVELS:
            raise ValueError(
                f"think level must be one of {', '.join(sorted(THINK_LEVELS))}"
            )
        return v

    @field_validator("format")
    @classmethod
    def _validate_format(cls, v: Union[str, Dict[str, Any], None]):
        if v is not None and v != "json" and not isinstance(v, dict):
            raise ValueError("format must be 'json' or a JSON schema object")
        return v


def build_chat_body(request: ChatRequest) -> Tuple[Dict, Dict[str, Any]]:
    """Split the request into Tier B launch options and the chat body.

    Raises :class:`ChatUnsupportedError` for v1-rejected features and
    :class:`SchemaError` when a format schema cannot become a grammar.
    """
    if request.tools:
        raise ChatUnsupportedError(
            "tools (function calling) are not implemented in jamma v1"
        )
    if any(m.tool_calls for m in request.messages):
        raise ChatUnsupportedError("tool_calls are not implemented in jamma v1")
    if any(m.role == "tool" for m in request.messages):
        raise ChatUnsupportedError("tool-role messages are not implemented in jamma v1")
    if any(m.images for m in request.messages):
        raise ChatUnsupportedError("images in messages are not implemented in jamma v1")
    if request.logprobs:
        raise ChatUnsupportedError("logprobs are not implemented in jamma v1")
    if request.top_logprobs is not None:
        raise ChatUnsupportedError("top_logprobs is not implemented in jamma v1")

    options = request.options or {}
    tier_b = {k: v for k, v in options.items() if k in TIER_B_OPTIONS}
    tier_a = {k: v for k, v in options.items() if k not in TIER_B_OPTIONS}
    if "num_predict" not in tier_a:
        tier_a = {**tier_a, "num_predict": DEFAULT_NUM_PREDICT}

    # Ollama's message objects map one-to-one onto llama.cpp's
    body: Dict[str, Any] = {
        "messages": [m.model_dump(exclude_none=True) for m in request.messages],
        "stream": request.stream,
    }
    if request.format == "json":
        body["grammar"] = JSON_GBNF
    elif request.format is not None:
        body["grammar"] = schema_to_gbnf(request.format)
    body.update({TIER_A_NAME_MAP.get(k, k): v for k, v in tier_a.items()})
    body.update(think_args(request.think))
    return tier_b, body


def translate_chat(model_name: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Translate a llama.cpp chat completion response to the Ollama chat shape.

    The answer becomes ``message.content`` and reasoning
    ``message.thinking`` (added only when non-empty, matching Ollama's
    omitempty — unlike /api/generate, thinking lives inside ``message``).
    """
    timings = data.get("timings") or {}
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    out_message: Dict[str, Any] = {
        "role": "assistant",
        "content": message.get("content") or "",
    }
    thinking = message.get("reasoning_content") or ""
    if thinking:
        out_message["thinking"] = thinking
    return {
        "model": model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "message": out_message,
        "done": True,
        "done_reason": _done_reason(choice.get("finish_reason")),
        **_stats(timings),
    }


def _thinking_event(model_name: str, thinking: str) -> Dict[str, Any]:
    # Ollama's thinking stream chunks: thinking text in message.thinking,
    # content forced to ""
    return {
        "model": model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "message": {"role": "assistant", "thinking": thinking, "content": ""},
        "done": False,
    }


def _content_event(model_name: str, content: str) -> Dict[str, Any]:
    return {
        "model": model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "message": {"role": "assistant", "content": content},
        "done": False,
    }


def translate_chat_stream(
    model_name: str, chunks: Iterator[Dict[str, Any]]
) -> Iterator[Dict[str, Any]]:
    """Translate a llama.cpp chat streaming sequence to Ollama chat events.

    ``delta.reasoning_content`` yields a thinking event, ``delta.content``
    a content event. The final chunk (``finish_reason`` set) yields the
    terminal event with an empty content and the stats block. An ``error``
    chunk raises :class:`CompletionStreamError` so the caller can emit an
    Ollama error line and close the stream.
    """
    emitted_final = False
    for chunk in chunks:
        if "error" in chunk:
            raise CompletionStreamError(str(chunk["error"]))
        delta, finish_reason = _delta(chunk)
        if finish_reason is not None:
            # flush any trailing tokens carried on the final chunk, then the
            # terminal event; it never carries a thinking key
            if delta.get("reasoning_content"):
                yield _thinking_event(model_name, delta["reasoning_content"])
            if delta.get("content"):
                yield _content_event(model_name, delta["content"])
            final = translate_chat(model_name, chunk)
            final["message"] = {"role": "assistant", "content": ""}
            yield final
            emitted_final = True
            return
        if delta.get("reasoning_content"):
            yield _thinking_event(model_name, delta["reasoning_content"])
        if delta.get("content"):
            yield _content_event(model_name, delta["content"])
    if not emitted_final:
        # stream ended without a marked final chunk: close with a best-effort
        # done event so clients always see exactly one terminal object
        yield translate_chat(model_name, {})
