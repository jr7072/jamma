"""Shared request/response translation for the inference routes.

Both /api/generate (completions) and /api/chat (chat) forward to llama.cpp's
/v1/chat/completions and translate its response back to Ollama's shape. The
option mapping, ``think`` handling, response-stat helpers, and stream-chunk
parsing they share live here so neither route module depends on the other.

No FastAPI dependency, so the logic stays unit-testable without the app.
"""

from typing import Any, Dict, Optional, Tuple, Union

# Thinking levels accepted for the `think` parameter
THINK_LEVELS = {"low", "medium", "high", "max"}

# Ollama option names that llama.cpp's chat completion API spells differently.
# Everything else Ollama accepts (temperature, top_k, top_p, min_p, tfs,
# typical_p, repeat_penalty, repeat_last_n, presence_penalty,
# frequency_penalty, mirostat*, stop, seed) uses the same name in both.
TIER_A_NAME_MAP = {"num_predict": "max_tokens"}

# Token cap applied when the client does not set num_predict. Ollama's own
# default is -1 (unlimited), which runs away on models that never emit stop
# tokens (e.g. base models); an explicit num_predict in the request,
# including -1 to opt back out, always wins.
DEFAULT_NUM_PREDICT = 512


class CompletionStreamError(Exception):
    """Raised when a llama.cpp completion stream reports an error."""


def think_args(think: Union[bool, str, None]) -> Dict[str, str]:
    """Map Ollama's `think` parameter to llama.cpp reasoning parameters.

    llama.cpp takes ``reasoning_format`` (on/off) and ``reasoning_effort``
    (low/medium/high/max). Ollama's boolean true maps to the medium level.
    """
    if think is None:
        return {}
    if think is False:
        return {"reasoning_format": "none"}
    level = "medium" if think is True else think
    return {"reasoning_effort": level}


def _done_reason(finish_reason: Optional[str]) -> str:
    """finish_reason "length" = hit max_tokens; anything else is stop/EOS."""
    return "length" if finish_reason == "length" else "stop"


def _stats(timings: Dict[str, Any]) -> Dict[str, Any]:
    """Ollama's stats block (durations in ns) from llama.cpp ``timings`` (ms).

    ``load_duration`` is always 0: the container is preloaded before the
    request, so jamma never measures a model load.
    """
    prompt_ms = timings.get("prompt_ms", 0) or 0
    predicted_ms = timings.get("predicted_ms", 0) or 0
    return {
        "total_duration": int((prompt_ms + predicted_ms) * 1_000_000),
        "load_duration": 0,
        "prompt_eval_count": timings.get("prompt_n", 0),
        "prompt_eval_duration": int(prompt_ms * 1_000_000),
        "eval_count": timings.get("predicted_n", 0),
        "eval_duration": int(predicted_ms * 1_000_000),
    }


def _delta(chunk: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """Return (delta, finish_reason) for the first choice of a chat chunk."""
    choices = chunk.get("choices") or []
    if not choices:
        return {}, None
    return choices[0].get("delta") or {}, choices[0].get("finish_reason")
