"""Inference helpers: request schemas and Ollama <-> llama.cpp translation.

All modules are FastAPI-free so the logic stays unit-testable without the
app. ``completions`` serves /api/generate (Ollama's completion contract);
``chat`` serves /api/chat (Ollama's chat contract, where ``thinking`` lives
inside ``message``). ``common`` holds the option/think/stats helpers both
routes share; ``grammar`` holds the GBNF subsystem for ``format`` requests.
Neither route module depends on the other.
"""

from .chat import (
    CHAT_ROLES,
    ChatMessage,
    ChatRequest,
    ChatUnsupportedError,
    build_chat_body,
    translate_chat,
    translate_chat_stream,
)
from .common import (
    DEFAULT_NUM_PREDICT,
    THINK_LEVELS,
    CompletionStreamError,
    think_args,
)
from .completions import (
    GenerateRequest,
    build_completion_body,
    parse_keep_alive,
    translate_completion,
    translate_completion_stream,
)
from .grammar import JSON_GBNF, SchemaError, schema_to_gbnf

__all__ = [
    "CHAT_ROLES",
    "ChatMessage",
    "ChatRequest",
    "ChatUnsupportedError",
    "DEFAULT_NUM_PREDICT",
    "GenerateRequest",
    "JSON_GBNF",
    "THINK_LEVELS",
    "CompletionStreamError",
    "SchemaError",
    "build_chat_body",
    "build_completion_body",
    "parse_keep_alive",
    "schema_to_gbnf",
    "think_args",
    "translate_chat",
    "translate_chat_stream",
    "translate_completion",
    "translate_completion_stream",
]
