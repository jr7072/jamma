# jamma
mini ollama style wrapper with more granular control

## Running

### Dev

```bash
uv sync
uv run uvicorn jamma.api.main:app --host 0.0.0.0 --port 11434
```

State — `registry.json` and the `models/` folder of gguf files — lives in
`JAMMA_HOME` (default `/root/.jamma`; set it to a real directory in `.env`).
The server listens on `JAMMA_API_HOST`/`JAMMA_API_PORT`
(default `0.0.0.0:11434`). The `jamma` CLI registers models directly into
the registry file — no server required:

```bash
uv run jamma create my.modelfile --name my-model:v1
```

A running server picks up CLI registrations on the next request (it
re-reads the file per request). Concurrent CLI and API writes are
last-write-wins; one user at a time is the supported pattern.

### Docker

```bash
docker compose up -d --build
```

jamma itself runs in a container but still orchestrates the **host** Docker
daemon (via the mounted `/var/run/docker.sock`), which spawns the
`jamma-llama-cpp` model container on the shared `jamma-net` network. Model
gguf files are read from `$JAMMA_HOME/models` and bind-mounted to `/models`
inside the model container; the registry is read from and written to
`$JAMMA_HOME/registry.json`, so state survives rebuilds.

- The API listens on **11434** by default (Ollama parity): existing Ollama
  clients can point at `127.0.0.1:11434` unchanged.
- The single-worker server is required: the orchestrator's container state
  is in-process.
- Mounting the Docker socket grants full control of the host's daemon
  (effectively root on the host). Fine for a local MVP — avoid in
  untrusted environments.

## API

- `GET /api/version` — server version (from `pyproject.toml`); the
  endpoint Ollama clients probe to verify the connection
- `GET /api/tags` — list registered models
- `GET /api/ps` — list loaded models (Ollama's in-memory probe; Open
  WebUI polls it for its "loaded" indicator)
- `POST /api/generate` — Ollama's generate contract (`prompt`/`system`);
  reasoning arrives in the top-level `thinking` field
- `POST /api/chat` — Ollama's chat contract (multi-turn `messages`);
  reasoning arrives in `message.thinking`
- `POST /api/create` — register a model from Modelfile content
  (`{"name": ..., "content": ...}`); the same pipeline the CLI runs
  directly against the registry file

Both accept `stream`, `think`, `format`, `options` (per-request and
launch-flag tiers), and `keep_alive`, and both forward to the model's
llama.cpp chat endpoint so thinking tokens are split from the answer.

## Ollama compatibility

Error responses use Ollama's `{"error": "..."}` envelope (validation
failures included, with a 400 like real Ollama). See
[COMPATIBILITY.md](./COMPATIBILITY.md) for the known gaps and tracked
follow-ups (ignored request fields, response differences, and
`/api/chat` features rejected with a 400 in v1).
