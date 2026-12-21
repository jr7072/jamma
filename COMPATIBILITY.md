# Ollama compatibility

jamma's `POST /api/generate` and `POST /api/chat` mirror Ollama's generate
and chat contracts (request and response shapes verified against real Ollama
output), but the following are accepted without being fully honored. Tracked
here for later versions.

## Request fields ignored or partially mapped

| Field           | Ollama behavior                      | jamma behavior                 | Proposed fix |
| --------------- | ------------------------------------ | ------------------------------ | ------------ |
| `images`        | base64 data → vision input           | `/api/generate`: ignored; `/api/chat`: 400 (see below) | map to llama.cpp chat multimodal message (`content` array with `image_url` parts) |
| `suffix`        | appended after generation            | ignored                        | append to the user message with a delimiter, or drop from the schema |
| `context`       | deprecated `[]int` token-state array | accepted as `str`, ignored     | widen the type to `List[int]`, keep ignoring |
| `raw`           | skip chat template, send raw prompt  | only suppresses `system`       | no clean chat-path equivalent; document as best-effort |
| `tfs_z`         | sampler name used by Ollama clients  | forwarded as `tfs_z`, silently dropped by llama.cpp | add `"tfs_z": "tfs"` to `TIER_A_NAME_MAP` in `jamma/inference/completions.py` (one line) |
| `options` extras | `num_batch`, `penalty_prompt`, `penalize_newline`, `num_keep`, `num_memory`, `num_unbatch`, ... | forwarded verbatim; llama.cpp ignores unknown body fields | map `num_batch` → `-b` launch flag (Tier B); drop or map the rest |

## Response differences

| Field                      | Ollama                    | jamma |
| -------------------------- | ------------------------- | ----- |
| `context` (token-ID array) | present                   | omitted — llama.cpp's chat API doesn't return the raw token stream |
| `prompt_eval_cached_count` | present                   | omitted — upstream exposes `timings.cache_n` only; could map trivially |
| `eval_count`               | answer tokens only        | thinking + answer tokens (upstream doesn't expose the split) |
| `load_duration`            | container/model load time | always `0` (container is preloaded before the request) |

## Error envelope

Ollama returns `{"error": "..."}` on all failures; jamma returns FastAPI's
`{"detail": "..."}`. Ollama Python/HTTP clients that read `["error"]` will
miss jamma's 4xx/5xx bodies. Proposed fix: exception handlers in
`jamma/api/main.py` translating `HTTPException` → `{"error": ...}`.

## Rejected in v1 (400) — `/api/chat`

Failing loudly beats silently dropping a feature the client expects to work,
so `POST /api/chat` rejects these Ollama features with a 400
("...not implemented in jamma v1") instead of ignoring them:

| Field                      | Ollama behavior        | Proposed v2 fix |
| -------------------------- | ---------------------- | --------------- |
| `tools`                    | function-calling defs  | map to llama.cpp's tool-calling request shape |
| `messages[].tool_calls`    | assistant tool calls   | same — part of the tools flow |
| `messages[].role: "tool"`  | tool result message    | same — part of the tools flow |
| `messages[].images`        | per-message vision     | multimodal message content (as with `images` above) |
| `logprobs` / `top_logprobs`| token log probabilities | llama.cpp chat API does not surface logprobs yet |

## Not yet implemented

- `POST /api/show`, `GET /api/version`, `GET /api/ps`
- per-model reasoning capability flag — to reject `think` on non-reasoning
  models with a 400 instead of silently no-op'ing
- vision (`images`) support, see above
