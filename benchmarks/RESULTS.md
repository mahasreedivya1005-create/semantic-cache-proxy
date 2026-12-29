# Benchmark results

Generated programmatically by [`benchmarks/bench.py`](./bench.py). Every number below is from the run recorded here; do not edit by hand.

## Run and environment

- **Generated (UTC):** `2026-12-29T11:20:23Z`
- **Hardware:** Apple M3 (arm64), 8.0 GiB memory
- **OS:** `macOS-27.0.1-arm64-arm-64bit`
- **Python:** `3.12.7`
- **Packages:** `numpy 2.6.0`, `onnxruntime 1.32.0`, `tokenizers 0.23.3`, `fastapi 0.170.2`, `uvicorn 0.58.0`, `httpx 0.29.0`
- **Embedding model:** `Xenova/all-MiniLM-L6-v2`, quantized ONNX (`onnx-minilm-l6-v2-quantized`), dim 384
  - `model_quantized.onnx` SHA-256 `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1`
  - `tokenizer.json` SHA-256 `da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0`
- **Command:** `uv run --python 3.12 --extra onnx python benchmarks/bench.py --index-size 500 --upstream-delay-ms 350 --latency-repeats 5 --hit-samples 20`

The cache was warmed with **500** entries in one namespace: 12 curated canonical intents and 488 synthetic support prompts generated from a deterministic template grid. The filler is explicitly synthetic and is not part of the quality labels.

## Semantic cache quality

**Chosen threshold: `0.80`** — maximize paraphrase recall over 0.30..0.95 in 0.01 steps subject to total negative FPR <= 5%; ties prefer lower FPR, then the higher threshold. automatic selection; this is a single curated benchmark, not a held-out production sample.

| Query set | N | Exact-only hits | Exact-only hit rate | Semantic-cache hits | Semantic-cache hit rate |
|---|---:|---:|---:|---:|---:|
| Paraphrases (strict, correct intent) | 48 | 0 | 0.0% | 18 | 37.5% |
| Exact repeats | 12 | 12 | 100.0% | 12 | 100.0% |
| All positives | 60 | 12 | 20.0% | 30 | 50.0% |

On paraphrases, the exact-only cache records 0 hits; the semantic cache records **18 strict correct hits** (37.5%). Raw nearest-neighbor matches of any kind at the threshold: 18 (37.5%); a raw match is only counted as a hit above when its nearest entry is the correct intent's canonical anchor. Exact repeats are answered by the exact fast path, with no embedding call.

| Negative set | N | False positives | False-positive rate |
|---|---:|---:|---:|
| Hard negatives | 24 | 2 | 8.3% |
| Unrelated | 24 | 0 | 0.0% |
| All negatives | 48 | 2 | 4.2% |

A negative is a false positive when any cached entry in its namespace has cosine similarity at or above the threshold. Hard negatives are near-domain requests with a different action, object, language/runtime, or risk; unrelated negatives are off-domain requests.

### Threshold sensitivity

| Threshold | Correct paraphrase hits | Paraphrase recall | Negative false positives | Negative FPR | Youden J |
|---:|---:|---:|---:|---:|---:|
| 0.45 | 47/48 | 97.9% | 21/48 | 43.8% | 0.542 |
| 0.50 | 47/48 | 97.9% | 18/48 | 37.5% | 0.604 |
| 0.55 | 44/48 | 91.7% | 15/48 | 31.2% | 0.604 |
| 0.60 | 42/48 | 87.5% | 14/48 | 29.2% | 0.583 |
| 0.65 | 38/48 | 79.2% | 12/48 | 25.0% | 0.542 |
| 0.70 | 30/48 | 62.5% | 9/48 | 18.8% | 0.438 |
| 0.75 | 24/48 | 50.0% | 6/48 | 12.5% | 0.375 |
| 0.80 **(selected)** | 18/48 | 37.5% | 2/48 | 4.2% | 0.333 |
| 0.85 | 10/48 | 20.8% | 0/48 | 0.0% | 0.208 |
| 0.90 | 5/48 | 10.4% | 0/48 | 0.0% | 0.104 |

The selection rule above is applied to the paraphrases and negatives shown here (the label set is curated and small). The sweep exposes the recall/FPR trade-off rather than claiming a universal threshold; calibrate on real traffic before production use.

## Latency

Direct in-process measurements at an index size of **500** entries (single warm process, CPU execution provider). The semantic path measures `query tokenization + ONNX embedding + cache lookup + cosine scan` over 96 non-exact queries repeated 5 times. Warm-index construction (batch embedding + storing 500 entries) took **0.305 s**.

| Operation | Samples | p50 | p95 | Mean |
|---|---:|---:|---:|---:|
| Exact key lookup (fast path) | 2000 | 3.29 µs | 3.79 µs | 3.33 µs |
| Query embedding + semantic lookup | 480 | 1.031 ms | 1.394 ms | 1.099 ms |

## End-to-end HTTP proxy vs simulated upstream

Measured through a real local `uvicorn` server on loopback with an `httpx` client. The upstream is `MockUpstream(delay_seconds=0.35)`, so an uncached request sleeps 350 ms before returning; it is not a real vendor API call.

| Path | Samples | p50 | p95 | Mean |
|---|---:|---:|---:|---:|
| Exact cache hit | 20 | 0.38 ms | 0.41 ms | 0.38 ms |
| Semantic cache hit | 20 | 1.61 ms | 1.75 ms | 1.61 ms |
| Mock-upstream miss | 5 | 359.48 ms | 367.68 ms | 360.45 ms |

At the median, the exact hit is **930.9x** faster than the 350 ms simulated upstream delay, and the semantic hit is **217.1x** faster. End-to-end numbers include FastAPI routing, JSON parsing, cache work, and loopback HTTP overhead.

## Interpretation and limitations

- **Curated, in-sample labels.** The 48 paraphrases and 48 negatives were written for this project; the threshold is chosen on the same labels. These are not production hit-rate or FPR guarantees.
- **Filler interference is real.** The 488 synthetic prompts share the namespace, so a paraphrase can occasionally be pulled toward a filler entry instead of its intended anchor. Strict hit accounting reports that rather than hiding it.
- **Hard negatives are adversarial.** Language-specific, error-type, permission-level, and adjacent-action requests often have high embedding similarity to the right-looking answer. Raising the threshold trades away paraphrase recall.
- **Latency scope.** Numbers are single-process CPU measurements from this machine. ONNX Runtime thread count, CPU frequency scaling, thermal state, batch traffic, namespace size, and response size all move them.
- **Cache scope.** The cache is in-memory and per-process, uses per-namespace LRU with TTL, and does not share state across replicas. A production deployment usually adds a shared index and/or negative-caching policy. The mock upstream is not a real provider.
- **Threshold selection rule.** maximize paraphrase recall over 0.30..0.95 in 0.01 steps subject to total negative FPR <= 5%; ties prefer lower FPR, then the higher threshold.

## Reproduce

```bash
uv sync --python 3.12 --extra dev --extra onnx
uv run --python 3.12 python scripts/download_models.py
uv run --python 3.12 --extra dev --extra onnx pytest -q
uv run --python 3.12 --extra onnx python benchmarks/bench.py --index-size 500 --upstream-delay-ms 350 --latency-repeats 5 --hit-samples 20
```
