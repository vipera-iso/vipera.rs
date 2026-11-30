# `vipera serve` HTTP API

Copy-paste examples for the routes implemented in this checkout. The machine-readable contract is
[`docs/openapi.yaml`](openapi.yaml); both files describe the router in
`crates/vipera-server/src/serve.rs`, not an aspirational API.

## Start a server

```bash
./target/release/vipera serve model.gguf --port 8080 --api-key sk-local
```

In a second terminal, set the two variables used below:

```bash
BASE=http://localhost:8080
KEY=sk-local
```

`vipera serve` binds `127.0.0.1:8080` by default. With `--tls-cert`/`--tls-key`, use `https://` instead;
with no `--api-key`, omit the `authorization` header. Binding to a non-loopback address without a key
is refused at startup. Each connection serves one request with `Connection: close`; request bodies
must be `Content-Length` framed (no chunked bodies).

## Routes and authentication

With `--api-key KEY`, every route below except `/health` requires `Authorization: Bearer KEY`.
Without `--api-key`, no route checks credentials. An `OPTIONS` preflight is answered on any path
with 204 before auth or rate limiting. All routes except `/health` are subject to the per-key (or
per-peer) budget: 600 requests/minute by default, `--rate-limit N` to change it, `--rate-limit 0`
to disable it.

| Method | Path | Purpose | Auth with `--api-key` |
|--------|------|---------|-----------------------|
| GET | `/health` | Liveness (`{"status":"ok"}`) | No |
| GET | `/ready` | Readiness plus served model id | Yes |
| GET | `/v1/models` | The single served model | Yes |
| GET | `/metrics` | Prometheus text exposition | Yes |
| GET | `/slots` | Live sequences, phase and KV usage | Yes |
| POST | `/v1/chat/completions` | Chat completion, JSON or SSE | Yes |
| POST | `/v1/completions` | Text completion, JSON or SSE | Yes |
| POST | `/v1/embeddings` | L2-normalised embedding vectors | Yes |
| POST | `/tokenize` | Text to token ids and pieces | Yes |
| POST | `/detokenize` | Token ids to text | Yes |
| OPTIONS | any path | CORS preflight (204) | No |

There is no `/v1/messages` or `/api/*` route in this revision. A route that is not listed returns
404 with the error envelope below; a method outside GET/POST/PUT/DELETE/PATCH returns 405.

## Examples

### Liveness, readiness, models

```bash
curl -sS "$BASE/health"
# {"status":"ok"}

curl -sS -H "authorization: Bearer $KEY" "$BASE/ready"
# {"status":"ready","model":"model"}

curl -sS -H "authorization: Bearer $KEY" "$BASE/v1/models"
# {"object":"list","data":[{"id":"model","object":"model","owned_by":"local"}]}
```

The model id is `--model-id`, or the GGUF file stem when the flag is absent.

### Chat completion

```bash
curl -sS -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi."}],"max_tokens":16,"temperature":0}' \
  "$BASE/v1/chat/completions"
```

Response shape (values vary):

```json
{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"model","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}
```

Streaming uses `-N` so curl prints frames as they arrive:

```bash
curl -sS -N -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi."}],"stream":true,"stream_options":{"include_usage":true}}' \
  "$BASE/v1/chat/completions"
```

Frames are `data: {...}` lines terminated by `data: [DONE]`; the optional usage frame has
`"choices":[]`. A mid-stream failure arrives as `data: {"error":"message"}` with HTTP 200.

Sampling knobs accepted by both generation routes: `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
`repetition_penalty`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `stop`, `n`,
`logprobs`, `top_logprobs`, `response_format`, `max_tokens`, `stream` and `stream_options`.
`stop` takes a string or up to four strings. `n` is 1..4 and requires `stream: false`;
`top_logprobs` is 0..5 and requires `logprobs: true`; `response_format: {"type":"json_object"}`
requires `stream: false`. `response_format: {"type":"json_schema", "json_schema": {...}}` compiles
the schema to a grammar and may stream. Tool calls are emitted as `tool_calls` deltas when `tools`
are supplied.

### Text completion

```bash
curl -sS -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8,"temperature":0}' \
  "$BASE/v1/completions"

curl -sS -N -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"prompt":"Once upon a time","stream":true}' "$BASE/v1/completions"
```

### Embeddings

```bash
curl -sS -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"input":["Xin chào Việt Nam","hello"]}' "$BASE/v1/embeddings"

curl -sS -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"input":"hello","model":"anything"}' "$BASE/v1/embeddings"
```

`input` is one string or a non-empty array of strings; every string must encode to at least one
token. `model` must be a string when supplied but is ignored — the response always reports the
model this process actually loaded, and a different `model` value is not an error here. Vectors
are L2-normalised, and `data` entries keep request order:

```json
{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.12,-0.34,0.93]}],"model":"model","usage":{"prompt_tokens":9,"total_tokens":9}}
```

There is no streaming mode. An empty `input` array or a non-string entry returns 400; a token id
outside the vocabulary returns 422.

### Tokenize and detokenize

```bash
curl -sS -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"text":"Xin chào Việt Nam 😀"}' "$BASE/tokenize"
# {"text":"Xin chào Việt Nam 😀","tokens":["..."],"ids":[...]}

curl -sS -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"ids":[1,2,3]}' "$BASE/detokenize"
```

Both return `text`, `tokens` (one vocabulary piece per id) and `ids`. `/tokenize` needs a string
`text`; `/detokenize` needs an array of integers in 0..=4294967295. An id outside the vocabulary
returns 422.

### Slots and metrics

```bash
curl -sS -H "authorization: Bearer $KEY" "$BASE/slots"
# {"slots":[{"id":1,"phase":"decode","processed":128,"kv_blocks":8,"kv_bytes":4194304}]}

curl -sS -H "authorization: Bearer $KEY" "$BASE/metrics"
```

`/slots` lists only sequences that have a handler waiting. `/metrics` is Prometheus text: request
counts by endpoint and status, duration and time-to-first-token histograms, generated tokens,
KV blocks in use, prompt/decode token totals and rates, and OOM events.

### Preflight

```bash
curl -sS -i -X OPTIONS "$BASE/v1/chat/completions" \
  -H 'origin: http://localhost:3000' -H 'access-control-request-method: POST'
```

## Errors

All HTTP errors use one envelope:

```json
{"error":{"message":"missing or wrong API key","type":"authentication_error","code":"unauthorized"}}
```

`type` is one of `authentication_error`, `invalid_request_error`, `rate_limit_error`,
`server_error`. Common codes: `unauthorized` (401), `not_found` (404), `invalid_request` (400),
`model_not_found` (404), `context_too_long` (422), `invalid_tool_call` / `invalid_json_output`
(422), `rate_limited` (429, with `Retry-After`), `overloaded` (503) and `internal_error` /
`server_error` (500). Bodies over 8 MiB are refused with 413.
