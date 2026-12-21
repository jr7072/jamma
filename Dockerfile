FROM python:3.12-slim

# uv (standalone binary) for frozen, lockfile-based installs
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# API listen address. Defaults match Ollama (11434) so Ollama clients work
# with zero configuration; override via env or compose.
ENV JAMMA_API_HOST=0.0.0.0 \
    JAMMA_API_PORT=11434

# Install the project and its runtime deps from the lockfile
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

# State (registry.json + models/) lives outside the image: a volume is
# mounted at /root/.jamma at runtime, which is the default JAMMA_HOME.
EXPOSE 11434

HEALTHCHECK --interval=15s --timeout=5s --retries=3 --start-period=15s \
    CMD sh -c "python -c 'import os,urllib.request;urllib.request.urlopen(\"http://127.0.0.1:%s/api/tags\" % os.environ.get(\"JAMMA_API_PORT\", \"11434\"), timeout=3)'"

# Single worker: the orchestrator's container state is in-process, so
# multiple workers would each spawn their own model containers.
CMD ["sh", "-c", ".venv/bin/uvicorn jamma.api.main:app --host $JAMMA_API_HOST --port $JAMMA_API_PORT"]
