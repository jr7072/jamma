"""Helpers for the /api/generate (completion) route.

main.py keeps the routes; this module holds everything the route needs:
the request schema, and the request/response translation. It has no
FastAPI dependency, so the logic stays unit-testable without the app.

Machinery shared with the /api/chat route (option names, ``think``
mapping, response stats, stream-chunk parsing) lives in
:mod:`jamma.inference.common`; the GBNF grammar subsystem (``format``)
lives in :mod:`jamma.inference.grammar`.

Known Ollama-parity gaps (ignored fields, response differences, error
envelope) are tracked in COMPATIBILITY.md at the repo root.
"""

import math
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from pydantic import BaseModel, field_validator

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

# keep_alive duration suffixes, in seconds (Ollama accepts "5m", "1h", ...)
_KEEP_ALIVE_FACTORS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


class GenerateRequest(BaseModel):
    model: str
    prompt: Optional[str] = None
    suffix: Optional[str] = None
    images: Optional[List[str]] = None
    think: Union[bool, str, None] = None
    format: Union[str, Dict[str, Any], None] = None
    options: Optional[Dict[str, Any]] = None
    system: Optional[str] = None
    template: Optional[str] = None
    # Ollama streams by default; the route honours this with NDJSON output
    stream: bool = True
    raw: Optional[bool] = None
    keep_alive: Union[str, int, float, None] = None
    # deprecated by Ollama; accepted for compatibility, ignored
    context: Optional[str] = None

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


def build_completion_body(request: GenerateRequest) -> Tuple[Dict, Dict[str, Any]]:
    """Split the request into Tier B launch options and the chat body.

    jamma forwards /api/generate to llama.cpp's /v1/chat/completions (the
    only endpoint that splits reasoning into ``reasoning_content``), so the
    prompt becomes a single user message and ``system`` a system message.
    Tier B options control container launch flags: a different value means
    the orchestrator swaps the container. Tier A options go in the request
    body and never cause churn.
    """
    options = request.options or {}
    tier_b = {k: v for k, v in options.items() if k in TIER_B_OPTIONS}
    tier_a = {k: v for k, v in options.items() if k not in TIER_B_OPTIONS}
    if "num_predict" not in tier_a:
        tier_a = {**tier_a, "num_predict": DEFAULT_NUM_PREDICT}

    messages = []
    if not request.raw and request.system:
        messages.append({"role": "system", "content": request.system})
    messages.append({"role": "user", "content": request.prompt})

    body: Dict[str, Any] = {"messages": messages, "stream": request.stream}
    if request.format == "json":
        body["grammar"] = JSON_GBNF
    elif request.format is not None:
        body["grammar"] = schema_to_gbnf(request.format)
    body.update({TIER_A_NAME_MAP.get(k, k): v for k, v in tier_a.items()})
    body.update(think_args(request.think))
    return tier_b, body


def translate_completion(model_name: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Translate a llama.cpp chat completion response to the Ollama shape.

    ``message.content`` becomes ``response`` and ``message.reasoning_content``
    becomes ``thinking`` (added only when present, matching Ollama's
    omitempty: a non-thinking response carries no ``thinking`` key at all).
    """
    timings = data.get("timings") or {}
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    result = {
        "model": model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "response": message.get("content") or "",
        "done": True,
        "done_reason": _done_reason(choice.get("finish_reason")),
        **_stats(timings),
    }
    thinking = message.get("reasoning_content") or ""
    if thinking:
        result["thinking"] = thinking
    return result


def parse_keep_alive(value: Union[str, int, float, None]) -> Optional[float]:
    """Parse an Ollama keep_alive value into seconds.

    ``None`` (unspecified) stays ``None``: the caller applies the server
    default. ``"inf"`` returns ``math.inf`` (never stop). Accepts seconds as
    a number or duration strings like ``"30"``, ``"5m"``, ``"2h"``, ``"1d"``.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("keep_alive must be seconds or a duration like '5m'")

    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        text = value.strip().lower()
        if text in ("inf", "infinity", "forever"):
            return math.inf
        seconds = None
        for suffix, factor in _KEEP_ALIVE_FACTORS.items():
            if not text.endswith(suffix):
                continue
            stem = text[: -len(suffix)]
            if stem.replace(".", "", 1).isdigit():
                seconds = float(stem) * factor
                break
        if seconds is None:
            if text.replace(".", "", 1).isdigit():
                seconds = float(text)
            else:
                raise ValueError(f"invalid keep_alive value: {value!r}")
    if seconds < 0:
        raise ValueError("keep_alive must not be negative")
    return seconds


def _partial_line(model_name: str, content: str) -> Dict[str, Any]:
    return {
        "model": model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "response": content,
        "done": False,
    }


def _thinking_line(model_name: str, thinking: str) -> Dict[str, Any]:
    # Ollama's thinking chunks carry the text in ``thinking`` with
    # ``response`` forced to "" (answer chunks carry no thinking key at all)
    return {
        "model": model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "response": "",
        "thinking": thinking,
        "done": False,
    }


def translate_completion_stream(
    model_name: str, chunks: Iterator[Dict[str, Any]]
) -> Iterator[Dict[str, Any]]:
    """Translate a llama.cpp chat streaming sequence to Ollama NDJSON objects.

    ``delta.reasoning_content`` yields a thinking line (``response: ""``),
    ``delta.content`` an answer line. The final chunk (``finish_reason``
    set) yields the stats line with an empty response, matching Ollama's
    shape. An ``error`` chunk raises :class:`CompletionStreamError` so the
    caller can emit an Ollama error line and close the stream.
    """
    emitted_final = False
    for chunk in chunks:
        if "error" in chunk:
            raise CompletionStreamError(str(chunk["error"]))
        delta, finish_reason = _delta(chunk)
        if finish_reason is not None:
            # flush any trailing tokens carried on the final chunk, then the
            # stats line; the terminal object never carries a thinking key
            if delta.get("reasoning_content"):
                yield _thinking_line(model_name, delta["reasoning_content"])
            if delta.get("content"):
                yield _partial_line(model_name, delta["content"])
            final = translate_completion(model_name, chunk)
            final["response"] = ""
            yield final
            emitted_final = True
            return
        if delta.get("reasoning_content"):
            yield _thinking_line(model_name, delta["reasoning_content"])
        if delta.get("content"):
            yield _partial_line(model_name, delta["content"])
    if not emitted_final:
        # stream ended without a marked final chunk: close with a best-effort
        # done line so clients always see exactly one terminal object
        yield translate_completion(model_name, {})
