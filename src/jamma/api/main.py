import json
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, Optional

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from jamma import __version__
from jamma.config import (
    GENERATE_RETRIES,
    GENERATE_RETRY_BASE_DELAY,
    GENERATE_TIMEOUT,
    JAMMA_REGISTRY_PATH,
)
from jamma.inference import (
    ChatRequest,
    ChatUnsupportedError,
    CompletionStreamError,
    GenerateRequest,
    SchemaError,
    build_chat_body,
    build_completion_body,
    parse_keep_alive,
    translate_chat,
    translate_chat_stream,
    translate_completion,
    translate_completion_stream,
)
from jamma.models.registration import register_model
from jamma.models.registry import ModelRegistry
from jamma.orchestrator import (
    DrainTimeoutError,
    ModelNotFoundError,
    Orchestrator,
    ServerNotHealthyError,
)

app = FastAPI(title="Jamma API")
registry = ModelRegistry(JAMMA_REGISTRY_PATH)
orchestrator = Orchestrator(registry)
# stop containers that have been idle past their keep_alive window
orchestrator.start_idle_reaper()


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    # Ollama parity: every error body is {"error": "..."} on every failure.
    # Ollama clients (Open WebUI, the Python SDK, ...) read ["error"] and
    # would otherwise see FastAPI's {"detail": ...} as an empty failure
    detail = exc.detail if isinstance(exc.detail, str) else json.dumps(exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": detail},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # Ollama answers 400 (not FastAPI's 422) for client input errors and
    # carries the reason in the same single "error" string
    parts = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()) if part != "body")
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return JSONResponse(status_code=400, content={"error": "; ".join(parts)})


class CreateModelRequest(BaseModel):
    name: str
    content: str


@app.get("/api/version")
async def get_version():
    return {"version": __version__}


@app.get("/api/tags")
async def list_tags():
    # the registry file may have grown out-of-band (e.g. `jamma create`)
    registry.reload()
    models_list = []
    for name, config in registry.models.items():
        models_list.append(
            {
                "name": name,
                "model": name,
                "modified_at": config.metadata.get("created_at"),
                "size": config.size,
                "digest": config.digest,
                "details": config.details,
                "capabilities": config.capabilities,
            }
        )
    return {"models": models_list}


@app.get("/api/ps")
async def list_loaded():
    # Ollama's "which models are loaded" probe; Open WebUI polls it for the
    # in-memory indicator. The registry file stays the source of truth, so
    # refresh before reading (a model can be deleted out-of-band).
    registry.reload()
    info = orchestrator.active_info()
    if info is None:
        return {"models": []}
    name, remaining = info
    config = registry.get_model(name)
    if config is None:
        # deleted from the registry after its container started: nothing
        # honest to report
        return {"models": []}
    entry = {
        "name": name,
        "model": name,
        "size": config.size,
        "digest": config.digest,
        "details": config.details,
    }
    if not math.isinf(remaining):
        # Ollama omits expires_at for models set to never expire
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=remaining)
        entry["expires_at"] = expires_at.isoformat(timespec="microseconds").replace(
            "+00:00", "Z"
        )
    # CPU serving: the whole model sits in RAM, which Ollama reports as vram
    entry["size_vram"] = config.size
    context_length = (config.details or {}).get("context_length")
    if context_length is not None:
        entry["context_length"] = context_length
    entry["runner"] = "llamacpp"
    return {"models": [entry]}


@app.post("/api/create")
async def create_model(request: CreateModelRequest):
    try:
        # refresh first: save() writes the whole in-memory dict, so a stale
        # one would clobber out-of-band entries (e.g. `jamma create`)
        registry.reload()
        register_model(registry, request.name, request.content)
        return {"status": "success", "model": request.name}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/generate")
def generate(request: GenerateRequest):
    registry.reload()
    if request.prompt is None:
        raise HTTPException(status_code=400, detail="prompt is required")

    try:
        keep_alive = parse_keep_alive(request.keep_alive)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        tier_b, body = build_completion_body(request)
    except SchemaError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    return _serve_forward(
        request.model,
        tier_b,
        keep_alive,
        body,
        request.stream,
        translate_completion,
        translate_completion_stream,
    )


@app.post("/api/chat")
def chat(request: ChatRequest):
    registry.reload()
    try:
        keep_alive = parse_keep_alive(request.keep_alive)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        tier_b, body = build_chat_body(request)
    except (ChatUnsupportedError, SchemaError) as e:
        # v1-rejected features (tools, images, logprobs, tool role) and
        # unservable format schemas both surface as a 400 with the reason
        raise HTTPException(status_code=400, detail=str(e)) from e

    return _serve_forward(
        request.model,
        tier_b,
        keep_alive,
        body,
        request.stream,
        translate_chat,
        translate_chat_stream,
    )


def _serve_forward(
    model: str,
    tier_b: Optional[Dict[str, Any]],
    keep_alive: Optional[float],
    body: Dict[str, Any],
    stream: bool,
    translate,
    translate_stream,
):
    """Serve a forwarded request for /api/generate and /api/chat.

    The two routes only differ in the request schema and the response
    translators; the reaper hold, the retry, and the streaming teardown
    must stay identical, so they share this path.
    """
    # Hold the keep-alive reaper for the life of this request: serve(), the
    # forward, and (for streaming) the entire response body. Without this the
    # reaper can stop the container mid-request and the request fails against
    # a shutting-down llama.cpp server.
    orchestrator.request_started()
    handed_off = False
    try:
        response = _forward_with_retry(model, tier_b, keep_alive, body, stream)

        if not stream:
            try:
                payload = response.json()
            finally:
                orchestrator.forward_finished()
            orchestrator.note_activity()
            return translate(model, payload)

        def tracked_lines() -> Iterator[str]:
            try:
                yield from _iter_ollama_lines(model, response, translate_stream)
            finally:
                # Stream fully consumed (or the client disconnected): close
                # the forward window, refresh the idle window, and release
                # the reaper hold
                orchestrator.forward_finished()
                orchestrator.note_activity()
                orchestrator.request_finished()

        stream_response = StreamingResponse(
            tracked_lines(), media_type="application/x-ndjson"
        )
        handed_off = True
        return stream_response
    finally:
        # Everything that did not hand off to tracked_lines releases the
        # reaper hold here; the forward window is closed by
        # _forward_with_retry before it raises
        if not handed_off:
            orchestrator.request_finished()


def _forward_with_retry(
    model: str,
    tier_b: Optional[Dict[str, Any]],
    keep_alive: Optional[float],
    body: Dict[str, Any],
    stream: bool,
):
    """serve() + POST, retrying transient failures before the first byte.

    Retried (GENERATE_RETRIES attempts, exponential backoff): connection
    errors and upstream 503 — the server went away under us (reaper, OOM,
    manual docker stop). On such a failure the container state is
    invalidated so the next attempt re-validates or restarts it. Every
    other failure (4xx, 500, read timeout, drain timeout) fails
    immediately. On success the forward window stays open; the caller
    closes it once the response is fully handled.
    """
    max_attempts = max(1, GENERATE_RETRIES)
    last_error = "unknown error"

    for attempt in range(1, max_attempts + 1):
        try:
            url = orchestrator.serve(model, tier_b or None, keep_alive=keep_alive)
        except ModelNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except ServerNotHealthyError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        except DrainTimeoutError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e

        orchestrator.forward_started()
        try:
            # chat endpoint (not /completion): it is the only llama.cpp path
            # that splits reasoning into reasoning_content, which jamma maps
            # to Ollama's `thinking` field
            response = requests.post(
                f"{url}/v1/chat/completions",
                json=body,
                timeout=GENERATE_TIMEOUT,
                stream=stream,
            )
        except requests.exceptions.RequestException as e:
            orchestrator.forward_finished()
            if not isinstance(e, requests.exceptions.ConnectionError):
                raise HTTPException(
                    status_code=502,
                    detail=f"llama.cpp server request failed: {e}",
                ) from e
            last_error = f"llama.cpp server request failed: {e}"
        else:
            if response.status_code == 200:
                return response
            last_error = (
                f"llama.cpp server returned {response.status_code}: "
                f"{response.text[:200]}"
            )
            response.close()
            orchestrator.forward_finished()
            if response.status_code != 503:
                raise HTTPException(status_code=502, detail=last_error)

        # transient failure with attempts remaining: drop the stale
        # container state and back off before the next attempt
        orchestrator.invalidate()
        if attempt < max_attempts:
            time.sleep(GENERATE_RETRY_BASE_DELAY * (2 ** (attempt - 1)))

    raise HTTPException(status_code=502, detail=last_error)


def _iter_ollama_lines(model_name: str, response, translate_stream) -> Iterator[str]:
    """Yield Ollama NDJSON lines for a streaming llama.cpp SSE response.

    ``translate_stream`` is the route-specific translator (completions or
    chat). A mid-stream server error is emitted as an Ollama-style
    ``{"error": ...}`` line and closes the stream (the HTTP status is
    already sent, so errors after the first byte travel in-band).
    """

    def sse_chunks():
        for line in response.iter_lines():
            if not line:
                continue
            text = (
                line.decode("utf-8", "replace")
                if isinstance(line, (bytes, bytearray))
                else str(line)
            )
            if text.startswith("data:"):
                text = text[5:].strip()
            if not text:
                continue
            try:
                chunk = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk, dict):
                yield chunk

    try:
        for obj in translate_stream(model_name, sse_chunks()):
            yield json.dumps(obj) + "\n"
    except CompletionStreamError as e:
        yield json.dumps({"error": str(e)}) + "\n"
