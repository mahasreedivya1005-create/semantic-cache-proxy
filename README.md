# semantic-cache-proxy

[![CI](https://github.com/mahasreedivya1005-create/semantic-cache-proxy/actions/workflows/ci.yml/badge.svg)](https://github.com/mahasreedivya1005-create/semantic-cache-proxy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**An exact-match fast path plus a tenant-isolated semantic cache behind an OpenAI-compatible `/v1/chat/completions` proxy.** LLM inference is expensive, and exact caches miss paraphrases; this service answers deterministic support and developer questions from a SHA-256 exact key first, then from nearest-neighbor cosine search when it is safe to do so.

It is deliberately small enough to read end to end, but it is not a mock: embeddings run the real quantized `Xenova/all-MiniLM-L6-v2` ONNX model, the proxy is FastAPI, upstream transport is `httpx`, and [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) contains only measured values from the included benchmark.

## What it does

- Serves `POST /v1/chat/completions` with OpenAI-compatible JSON and forwards to any compatible upstream.
- Answers exact repeats from a SHA-256 key over tenant + canonical request without calling the embedding model.
- On a repeatable miss, embeds the final user turn and finds the nearest cached embedding inside a strict namespace.
- Returns `X-Semcache: exact | semantic | miss | bypass | error`; semantic hits add `X-Semcache-Similarity`.
- Exposes `GET /healthz`, `GET /stats` (JSON), and `GET /metrics` (Prometheus text).

## Architecture

```mermaid
flowchart LR
    C[Client] -->|POST /v1/chat/completions| P[FastAPI proxy]
    P --> Q{Policy: text, no stream/tools,<br/>temperature ≤ 0.2 or absent}
    Q -- bypass --> U[Upstream]
    Q -- eligible --> E{Exact key hit?}
    E -- yes --> H[Cached response<br/>X-Semcache: exact]
    E -- no --> V[Embed last user turn]
    V --> N[Cosine search in Namespace<br/>tenant + model + prefix hash + options hash]
    N -- similarity ≥ threshold --> S[Cached response<br/>X-Semcache: semantic + similarity]
    N -- miss --> U
    U --> OK{2xx?}
    OK -- yes --> ST[Store: TTL + per-namespace LRU] --> R[Return<br/>X-Semcache: miss]
    OK -- no --> ERR[Return non-2xx, not cached<br/>X-Semcache: error]
    Q -. stream bypass .-> SSE[Pipe SSE<br/>X-Semcache: bypass]
    P --> O[healthz / stats / metrics]
```

## Features

- **Two lookup paths:** O(1) exact match first; cosine similarity only after an exact miss.
- **Real ONNX embedding:** `onnxruntime` + `tokenizers`, masked mean pooling, L2 normalization, 384-d output, max length 256.
- **Pluggable test embedder:** deterministic `HashingEmbedder` needs no download and keeps CI fast; it is a lexical baseline, not a MiniLM replacement.
- **Isolation by construction:** semantic neighbors must share tenant, model, hash of every prior message (including system/developer instructions), and hash of response-shaping options.
- **Conservative policy:** default temperature absent or `<= 0.2`, no streaming, no tools/functions/tool messages, `n=1`, text-only content, `top_p` absent or 1.
- **Correctness safeguards:** only non-empty 2xx bodies under a size cap are stored; non-2xx is never cached; cache faults fail open with `X-Semcache: error` and an upstream response.
- **Bounded storage:** TTL from insertion, per-namespace LRU eviction, access refreshes recency, and a `threading.RLock` protects state.
- **Observability with no extra services:** runtime-generated Prometheus counters/histogram and JSON stats for hits, bypass reasons, errors, entries, evictions, expirations, and lookup buckets.
- **Real CLI/factory:** `semcache serve`, `semcache download-models`, `python -m semcache`, and `create_app(Settings(...))`.

## Install

Requires Python `>=3.10`; developed and benchmarked on Python 3.12 with [`uv`](https://docs.astral.sh/uv/). Runtime dependencies are FastAPI, Uvicorn, httpx, NumPy, and Pydantic; the `onnx` extra adds `onnxruntime` + `tokenizers`, and `dev` adds `pytest`.

```bash
uv sync --python 3.12 --extra dev --extra onnx
```

## Model download

`scripts/download_models.py` fetches the pinned files into gitignored `models/`, follows Hugging Face redirects with an explicit user agent, writes to a temporary file, and atomically installs only a file whose SHA-256 matches the pin. Models are never committed.

```bash
uv run --python 3.12 python scripts/download_models.py
uv run --python 3.12 python scripts/download_models.py --verify-only
uv run --python 3.12 semcache download-models          # equivalent CLI subcommand
```

| File | Source | SHA-256 |
|---|---|---|
| `model_quantized.onnx` | `Xenova/all-MiniLM-L6-v2` | `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1` |
| `tokenizer.json` | `Xenova/all-MiniLM-L6-v2` | `da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0` |

## Quickstart

### Built-in mock upstream (no API key)

`MockUpstream` returns deterministic OpenAI-shaped responses with a configurable 350 ms default delay, so cache hits are visibly faster.

```bash
uv run --python 3.12 python scripts/download_models.py
uv run --python 3.12 semcache serve --host 127.0.0.1 --port 8000
```

Defaults: ONNX MiniLM, threshold `0.80`, TTL 3600 s, 256 entries per namespace. For a zero-model lexical demo use `--embedder hashing --threshold 0.65`; keep the real model for quality numbers.

### OpenAI-compatible upstream

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"   # include the version prefix
export OPENAI_API_KEY="sk-..."                       # optional for local compatible servers
uv run --python 3.12 semcache serve --port 8000
# local example: --upstream-base-url http://127.0.0.1:11434/v1
```

`HTTPUpstream` posts to `<base_url>/chat/completions`, attaches a bearer token only when configured, and streams SSE bytes unchanged for `stream=true` requests without caching them. Precedence is `--upstream-base-url`, then `OPENAI_BASE_URL`, otherwise the mock upstream.

### curl walkthrough

Start the mock-backed server, then run:

```bash
URL="http://127.0.0.1:8000/v1/chat/completions"; H='Content-Type: application/json'
CANON='{"model":"gpt-4o-mini","messages":[{"role":"user","content":"How do I reset my password for the customer portal?"}]}'
PARA='{"model":"gpt-4o-mini","messages":[{"role":"user","content":"I forgot my password to the customer portal, what should I do?"}]}'

curl -sS -D - -o /dev/null "$URL" -H "$H" -H 'X-Tenant-Id: acme' -d "$CANON"   # x-semcache: miss; reason: stored
curl -sS -D - -o /dev/null "$URL" -H "$H" -H 'X-Tenant-Id: acme' -d "$CANON"   # x-semcache: exact
curl -sS -D - -o /dev/null "$URL" -H "$H" -H 'X-Tenant-Id: acme' -d "$PARA"    # x-semcache: semantic + similarity
```

With the mock upstream, the first miss echoes the prompt in a deterministic body; with a real upstream the provider's JSON is returned. Repeating either request with `X-Tenant-Id: globex` (or omitting the header, which selects `default`) cannot read the `acme` entry.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat/completions` | OpenAI-compatible proxy + exact/semantic cache |
| `GET` | `/healthz` | Liveness: `{"status":"ok","version":...}` |
| `GET` | `/stats` | Cache, configuration, backend, and traffic snapshot (JSON) |
| `GET` | `/metrics` | Prometheus text exposition |

| Response header | Meaning |
|---|---|
| `X-Semcache` | `exact`, `semantic`, `miss`, `bypass`, or `error` |
| `X-Semcache-Similarity` | Cosine similarity, present on semantic hits (e.g. `0.88…`) |
| `X-Semcache-Reason` | Bypass/store/error detail: `stream`, `tools`, `non_deterministic_temperature`, `stored`, `not_stored_too_large`, `upstream_status_429`, `cache_error`, ... |

**Eligible by default:** JSON object with non-empty `model` and `messages`, text final user message, no `tools`/`functions`/`tool_choice`, no tool/function messages or tool calls, non-streaming, `n=1`, no audio/prediction/multimodal request, `top_p` absent or 1, and `temperature` absent or `0 <= temperature <= 0.2`. Absent temperature is allowed by design; see limitations.

**Bypass codes** include `stream`, `tools`, `non_deterministic_temperature`, `non_deterministic_top_p`, `invalid_temperature`, `multiple_choices`, `unsupported_modalities`, `unsupported_option`, `last_message_not_user`, `non_text_content`, `empty_query` and `invalid_request`. Bypassed non-stream requests are forwarded; streaming requests are streamed directly.

**Exact key:** SHA-256 over tenant plus canonical JSON of the complete request; no embedding is needed on a hit.

**Semantic namespace:** `(tenant, model, prefix_hash, options_hash)`. `prefix_hash` covers every message before the final user turn, including all system/developer instructions and prior context. `options_hash` covers all other fields except routing/observability fields (`stream`, `stream_options`, `user`, `store`, `metadata`), so `max_tokens`, `stop`, `seed`, `response_format`, `temperature`, penalties, and unknown provider fields cannot cross-match. Entries only compete inside an identical namespace.

**TTL and LRU:** TTL starts at insertion and hits do not extend it. Each namespace is an `OrderedDict` LRU; a full namespace evicts the least-recently-hit entry. Expiry is lazy on lookup, insert, snapshot, and metrics scrapes.

## Configuration

```python
from semcache import HashingEmbedder, MockUpstream, Settings

settings = Settings(
    embedder=HashingEmbedder(dimension=256), upstream=MockUpstream(delay_seconds=0.0),
    similarity_threshold=0.65, ttl_seconds=3600.0, max_entries_per_namespace=256,
    max_response_bytes=1_048_576, max_temperature=0.2,
    tenant_header="X-Tenant-Id", default_tenant="default",
)
# app = create_app(settings)
```

`semcache serve --help` lists all flags; values map directly to `Settings`.

| Flag | Default | Notes |
|---|---|---|
| `--embedder` | `onnx` | `hashing` for tests/offline lexical baseline |
| `--threshold` | `0.80` | Cosine similarity threshold |
| `--ttl-seconds` | `3600` | Expiry is insertion time + TTL, not sliding |
| `--max-entries` | `256` | Per namespace |
| `--max-temperature` | `0.2` | Requests above it bypass |
| `--max-response-bytes` | `1048576` | Larger 2xx bodies are served but not cached |
| `--tenant-header` / `--default-tenant` | `X-Tenant-Id` / `default` | Only a trusted gateway should set tenant identity |

## Benchmark results

Measured by [`benchmarks/bench.py`](benchmarks/bench.py) on **2026-12-29** on an **Apple M3, 8 GiB RAM, Python 3.12.7**, CPU ONNX Runtime, quantized Xenova/all-MiniLM-L6-v2, at an index size of **500 entries in one namespace** (12 curated anchors + 488 synthetic template filler). Full threshold sweep, per-query scores, model hashes, and reproduction command are in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) and [`benchmarks/results.json`](benchmarks/results.json).

| Quality metric at threshold 0.80 | Result |
|---|---:|
| Paraphrase strict correct hits (48 curated paraphrases) | 18 / 48 = **37.5%** |
| Exact-only hits on those paraphrases | 0 / 48 = 0.0% |
| Exact repeats (12 anchors) | 12 / 12 = 100.0% |
| All positives (48 paraphrases + 12 repeats) | exact-only 20.0% vs semantic cache **50.0%** |
| Negative false positives (48 total) | 2 / 48 = **4.2%** (hard 2/24 = 8.3%, unrelated 0/24) |

| Latency (real ONNX CPU path, index size 500) | p50 | p95 |
|---|---:|---:|
| Exact key lookup (direct cache call) | 3.29 µs | 3.79 µs |
| Query tokenization + embedding + semantic lookup | **1.031 ms** | **1.394 ms** |
| End-to-end HTTP exact hit (uvicorn + httpx) | 0.376 ms | 0.405 ms |
| End-to-end HTTP semantic hit | 1.612 ms | 1.747 ms |
| Mock upstream miss (configured 350 ms delay) | 359.478 ms | 367.682 ms |

The benchmark warms 500 entries in 0.305 s and takes 480 direct semantic-path measurements (96 queries × 5 passes). The threshold is selected in-sample by maximizing paraphrase recall subject to total negative FPR ≤ 5%: at 0.75 the cache would hit 50.0% of paraphrases but mis-hit 12.5% of negatives, while 0.80 keeps negative FPR at 4.2%. This is deliberately conservative; see the full sweep in `RESULTS.md`.

```bash
uv run --python 3.12 --extra onnx python benchmarks/bench.py \
  --index-size 500 --upstream-delay-ms 350 --latency-repeats 5 --hit-samples 20
```

The benchmark is honest about scope: 108 curated queries are not production traffic, the 488 filler entries can interfere with nearest-neighbor selection, and hard negatives (different error type, runtime, permission level, or adjacent action) are genuinely hard for a 384-d MiniLM encoder. Regenerate `RESULTS.md` after any model/data change; do not copy numbers from another machine or resume.

## Design decisions and trade-offs

- **Exact before embedding:** repeated deterministic questions avoid tokenization and model inference; direct exact-key lookup measures ~3 µs here.
- **Namespace isolation over global search:** restricting semantic neighbors by tenant, model, prior-conversation hash, and options prevents cross-tenant and cross-system leakage at the cost of more namespaces and less sharing. `user` is excluded from the namespace so end users within one tenant can share deterministic answers.
- **Conservative deterministic policy:** stream, tool/function calling, multiple choices, multimodal input, and sampling controls that can change an answer bypass read and write. This favors correct reuse over maximum hit rate.
- **Fail open on cache faults, never on upstream errors:** cache/embedding exceptions are logged and the request goes upstream uncached with `X-Semcache: error`; an upstream non-2xx is returned with `X-Semcache: error` and is never stored.
- **Per-namespace LRU:** a noisy tenant cannot evict another tenant's entries, and hot entries stay resident inside a namespace. Namespace cardinality itself is not globally capped; see limitations.
- **No extra observability service:** counters and a small histogram are lock-protected and rendered directly in Prometheus text format.

## Limitations

- **Only repeatable settings are cached.** Absent temperature is allowed even though some providers default to 1.0 when omitted; strict deployments should require an explicit temperature or add an admission layer. `top_p` < 1 is always bypassed.
- **In-memory and per-process.** No Redis/shared index, persistence, background expiry thread, cross-replica invalidation, or request coalescing (concurrent identical misses can each call the upstream). Replication needs a shared store or sticky routing.
- **Linear scan per namespace.** Best-cosine search is O(entries in that namespace); fast at hundreds, but should become an ANN index/two-stage filter for hundreds of thousands. Namespace count is bounded only by process memory.
- **Threshold risk.** MiniLM similarity is not a calibrated probability. At the conservative benchmark threshold many true paraphrases fall below it and some hard negatives sit near the boundary. Calibrate on real traffic against the false-positive cost you can tolerate.
- **Multi-turn sharing is exact-context only.** Only the final user turn is embedded, and prior conversation is hashed into the namespace; rewording an earlier turn changes the namespace.
- **Streaming is pass-through only.** SSE responses bypass the cache; a mid-stream upstream failure cannot change an already-sent status code. Cache hits are returned as normal JSON.
- **Trusted tenant header.** `X-Tenant-Id` is only an isolation key when a gateway authenticates requests and strips client-supplied values. This standalone app has no user auth, rate limiting, or quota controls.
- **Model-specific numbers.** Models are downloaded separately; CI skips real-ONNX tests without `models/`. Latency is CPU/Apple Silicon-specific. Upstream response headers other than content type are not forwarded.

## Tests

```bash
uv run --python 3.12 --extra dev --extra onnx pytest -q
# 76 passed (model files present for the local ONNX test)
```

The suite covers exact hits, semantic nearest-neighbor hits, threshold misses, tenant and system-prefix isolation, multi-turn/options isolation, TTL expiry, LRU eviction and access refresh, namespace-local capacity, concurrent stores/lookups, upstream non-2xx not cached, oversized bodies not stored, stream/tool/temperature bypasses, cache-failure fail-open, Mock/HTTP upstream transports, API integration through FastAPI `TestClient`, stats/Prometheus output, hashing and real-ONNX embedders, model hashes, and the CLI. CI runs Python 3.11 and 3.12 via `.github/workflows/ci.yml`; without downloaded models the four model-dependent tests skip as designed.

## Project layout

```text
src/semcache/
  cache.py       exact map + namespaced LRU semantic buckets + TTL
  policy.py      eligibility policy, canonical request key, namespace hashing
  embedders.py   HashingEmbedder + OnnxMiniLMEmbedder
  model_store.py pinned hashes, verification, atomic downloader
  upstream.py    MockUpstream + HTTPUpstream
  app.py         FastAPI factory and request flow
  metrics.py     dependency-free Prometheus counters/histogram
  settings.py    typed runtime configuration
  cli.py         `semcache serve` and `semcache download-models`
scripts/download_models.py
benchmarks/bench.py, data/*.jsonl, results.json, RESULTS.md
tests/
```

## License

Code is released under the [MIT License](LICENSE). Downloaded `Xenova/all-MiniLM-L6-v2` files are third-party artifacts under their own model-card terms and are not part of this repository.
