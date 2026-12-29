#!/usr/bin/env python3
"""Reproducible benchmark for the real ONNX MiniLM semantic cache.

The benchmark deliberately keeps every number programmatic: threshold sweep,
hit rates, false-positive rates, latency percentiles, and the end-to-end HTTP
comparison against the built-in mock upstream are all measured in this run.

Usage:
    uv run --python 3.12 --extra onnx python benchmarks/bench.py
    uv run --python 3.12 --extra onnx python benchmarks/bench.py --threshold 0.80
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from semcache.app import create_app  # noqa: E402
from semcache.cache import CachedResponse, SemanticCache  # noqa: E402
from semcache.embedders import OnnxMiniLMEmbedder  # noqa: E402
from semcache.policy import build_namespace, request_key  # noqa: E402
from semcache.settings import Settings  # noqa: E402
from semcache.upstream import MockUpstream  # noqa: E402

BENCH_MODEL = "semantic-cache-benchmark-model"
BENCH_TENANT = "benchmark"
CACHE_TTL_SECONDS = 86_400.0
EXTRA_NAMESPACE_CAPACITY = 64
SCHEMA_VERSION = 1

ACTIONS = (
    "configure",
    "enable",
    "disable",
    "reset",
    "rotate",
    "debug",
    "monitor",
    "audit",
    "migrate",
    "back up",
    "restore",
    "install",
    "upgrade",
    "troubleshoot",
    "schedule",
    "automate",
    "secure",
    "restrict",
    "scale",
    "document",
)
OBJECTS = (
    "webhook retries",
    "billing invoices",
    "team permissions",
    "API rate limits",
    "OAuth scopes",
    "SSO login",
    "audit logs",
    "database indexes",
    "queue workers",
    "TLS certificates",
    "DNS records",
    "container secrets",
    "cron jobs",
    "load balancer health checks",
    "cache headers",
    "structured logs",
    "feature flags",
    "staging environments",
    "service accounts",
    "network policies",
    "alert thresholds",
    "backup schedules",
    "error budgets",
    "release pipelines",
    "user sessions",
    "email templates",
    "data retention rules",
    "secret rotations",
    "webhook endpoints",
    "custom domains",
    "access tokens",
    "team invitations",
)
SURFACES = ("the dashboard", "the REST API", "the admin console", "the CLI", "the Python SDK")


@dataclass(frozen=True)
class WarmItem:
    id: str
    text: str
    vector: np.ndarray


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            records.append(value)
    return records


def load_dataset(data_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    anchors = load_jsonl(data_dir / "anchors.jsonl")
    paraphrases = load_jsonl(data_dir / "paraphrases.jsonl")
    negatives = load_jsonl(data_dir / "negatives.jsonl")

    if len(anchors) < 1:
        raise ValueError("anchors.jsonl is empty")
    if len(paraphrases) < 40:
        raise ValueError(f"need at least 40 paraphrases, found {len(paraphrases)}")
    if len(negatives) < 40:
        raise ValueError(f"need at least 40 negatives, found {len(negatives)}")

    anchor_ids = [item["id"] for item in anchors]
    if len(anchor_ids) != len(set(anchor_ids)):
        raise ValueError("duplicate anchor ids")
    if any(not isinstance(item.get("canonical"), str) or not item["canonical"].strip() for item in anchors):
        raise ValueError("every anchor needs a non-empty canonical prompt")

    known_intents = set(anchor_ids)
    paraphrase_ids = [item["id"] for item in paraphrases]
    negative_ids = [item["id"] for item in negatives]
    all_ids = anchor_ids + paraphrase_ids + negative_ids
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("record ids must be unique across all three files")
    for item in paraphrases:
        if item.get("intent") not in known_intents:
            raise ValueError(f"paraphrase {item.get('id')} references unknown intent {item.get('intent')}")
        if not isinstance(item.get("query"), str) or not item["query"].strip():
            raise ValueError(f"paraphrase {item.get('id')} has an empty query")
    for item in negatives:
        if item.get("category") not in {"hard", "unrelated"}:
            raise ValueError(f"negative {item.get('id')} has invalid category {item.get('category')}")
        if not isinstance(item.get("query"), str) or not item["query"].strip():
            raise ValueError(f"negative {item.get('id')} has an empty query")

    all_texts = [item["canonical"] for item in anchors] + [item["query"] for item in paraphrases + negatives]
    if len(all_texts) != len(set(all_texts)):
        raise ValueError("query/canonical strings must be unique across dataset files")
    return anchors, paraphrases, negatives


def generate_filler(excluded: set[str], count: int) -> list[str]:
    """Build a deterministic, evenly-strided slice of a synthetic support-prompt grid.

    The filler is only there to make the measured index size realistic (500
    entries in the same namespace).  It is generated from a 20 x 32 x 5 grid of
    action/object/surface templates and never reuses an evaluation query.
    """

    if count < 0:
        raise ValueError("filler count cannot be negative")
    if count == 0:
        return []
    candidates: list[str] = []
    seen: set[str] = set()
    for action in ACTIONS:
        for obj in OBJECTS:
            for surface in SURFACES:
                text = f"How can I {action} {obj} using {surface}?"
                if text in excluded or text in seen:
                    continue
                seen.add(text)
                candidates.append(text)
    if len(candidates) < count:
        raise ValueError(
            f"template grid only produced {len(candidates)} unique filler prompts, need {count}"
        )
    if count == 1:
        return [candidates[0]]
    last = len(candidates) - 1
    indices = [round(i * last / (count - 1)) for i in range(count)]
    if len(set(indices)) != count:
        raise ValueError("strided filler selection produced duplicate indices")
    return [candidates[index] for index in indices]


def make_payload(query: str, *, system: str | None = None) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": query})
    return {"model": BENCH_MODEL, "messages": messages}


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("cannot compute a percentile of an empty sample")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q, method="linear"))


def latency_ms(values: list[float]) -> dict[str, float | int]:
    return {
        "samples": len(values),
        "p50_ms": round(percentile(values, 50), 3),
        "p95_ms": round(percentile(values, 95), 3),
        "mean_ms": round(float(np.mean(values)), 3),
        "min_ms": round(float(np.min(values)), 3),
        "max_ms": round(float(np.max(values)), 3),
    }


def latency_us(values: list[float]) -> dict[str, float | int]:
    return {
        "samples": len(values),
        "p50_us": round(percentile(values, 50), 2),
        "p95_us": round(percentile(values, 95), 2),
        "mean_us": round(float(np.mean(values)), 2),
    }


def warm_cache(cache: SemanticCache, tenant: str, warm: list[WarmItem]) -> float:
    started = time.perf_counter()
    for item in warm:
        cache.store(
            tenant,
            make_payload(item.text),
            item.vector,
            CachedResponse(
                body=json.dumps({"warm_id": item.id}, separators=(",", ":")).encode("utf-8"),
                status_code=200,
                media_type="application/json",
            ),
        )
    return time.perf_counter() - started


def nearest_for(cache: SemanticCache, query: str, vector: np.ndarray, key_to_id: dict[str, str]) -> dict[str, Any]:
    namespace = build_namespace(BENCH_TENANT, make_payload(query))
    result = cache.semantic_lookup(namespace, vector)
    nearest_id = key_to_id.get(result.entry.request_key) if result.entry is not None else None
    similarity = float(result.similarity) if result.similarity is not None else -1.0
    return {
        "nearest_id": nearest_id,
        "similarity": similarity,
        "matched": nearest_id is not None and similarity >= cache.similarity_threshold,
    }


def threshold_point(
    threshold: float,
    paraphrases: list[dict[str, Any]],
    negatives: list[dict[str, Any]],
) -> dict[str, Any]:
    correct = sum(
        1
        for item in paraphrases
        if item["nearest_id"] == f"anchor:{item['intent']}" and item["similarity"] >= threshold
    )
    false_positives = sum(
        1 for item in negatives if item["nearest_id"] is not None and item["similarity"] >= threshold
    )
    tpr = correct / len(paraphrases)
    fpr = false_positives / len(negatives)
    return {
        "threshold": round(float(threshold), 4),
        "correct_paraphrase_hits": correct,
        "paraphrase_recall": tpr,
        "false_positives": false_positives,
        "negative_fpr": fpr,
        "youden_j": tpr - fpr,
    }


def select_threshold(
    paraphrase_scores: list[dict[str, Any]],
    negative_scores: list[dict[str, Any]],
    *,
    max_fpr: float = 0.05,
) -> tuple[float, dict[str, Any], list[dict[str, Any]], str]:
    grid = [round(0.30 + 0.01 * index, 2) for index in range(66)]  # 0.30 .. 0.95
    points = [threshold_point(value, paraphrase_scores, negative_scores) for value in grid]
    feasible = [point for point in points if point["negative_fpr"] <= max_fpr + 1e-12]
    if feasible:
        best = max(
            feasible,
            key=lambda point: (
                point["paraphrase_recall"],
                -point["negative_fpr"],
                point["threshold"],
            ),
        )
        rule = (
            f"maximize paraphrase recall over 0.30..0.95 in 0.01 steps subject to total negative FPR <= {max_fpr:.0%}; "
            "ties prefer lower FPR, then the higher threshold"
        )
    else:
        # Degenerate dataset: no threshold met the budget. Pick the least-bad
        # observed trade-off, still using only the labels at hand.
        best = max(
            points,
            key=lambda point: (
                point["paraphrase_recall"],
                -point["negative_fpr"],
                point["threshold"],
            ),
        )
        rule = (
            "no threshold met the FPR budget; fallback maximizes paraphrase recall, "
            "then minimizes FPR, then prefers the higher threshold"
        )
    return float(best["threshold"]), best, points, rule


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True, timeout=5).strip()
    except Exception:
        return None


def hardware_info() -> dict[str, Any]:
    cpu: str | None = None
    memory_bytes: int | None = None
    if platform.system() == "Darwin":
        cpu = _sysctl("machdep.cpu.brand_string")
        raw_memory = _sysctl("hw.memsize")
        if raw_memory and raw_memory.isdigit():
            memory_bytes = int(raw_memory)
    elif platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    memory_bytes = int(line.split()[1]) * 1024
                    break
        except (OSError, ValueError, IndexError):
            pass
    cpu = cpu or platform.processor() or platform.machine()
    return {
        "cpu": cpu,
        "architecture": platform.machine(),
        "memory_gib": round(memory_bytes / (1024**3), 1) if memory_bytes else None,
        "os": platform.platform(),
    }


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in ("numpy", "onnxruntime", "tokenizers", "fastapi", "uvicorn", "httpx"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run_end_to_end(
    cache: SemanticCache,
    embedder: OnnxMiniLMEmbedder,
    *,
    threshold: float,
    simulated_delay_ms: float,
    hit_samples: int,
    miss_samples: int,
    exact_payload: dict[str, Any],
    semantic_payloads: list[dict[str, Any]],
    index_size: int,
) -> dict[str, Any]:
    import httpx
    import uvicorn

    settings = Settings(
        embedder=embedder,
        upstream=MockUpstream(delay_seconds=simulated_delay_ms / 1000.0),
        similarity_threshold=threshold,
        ttl_seconds=CACHE_TTL_SECONDS,
        max_entries_per_namespace=index_size + EXTRA_NAMESPACE_CAPACITY,
        max_response_bytes=1_048_576,
        default_tenant=BENCH_TENANT,
    )
    app = create_app(settings, cache=cache)
    semantic_payloads = list(semantic_payloads)
    if not semantic_payloads:
        raise RuntimeError("no paraphrase hits at the selected threshold; cannot measure semantic hit latency")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.listen(128)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20.0
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("uvicorn failed to start")
        if time.monotonic() > deadline:
            server.should_exit = True
            raise RuntimeError("timed out waiting for uvicorn to start")
        time.sleep(0.02)

    url = "/v1/chat/completions"
    exact_latencies: list[float] = []
    semantic_latencies: list[float] = []
    miss_latencies: list[float] = []

    def timed_post(client: httpx.Client, payload: dict[str, Any], expected_header: str) -> float:
        started = time.perf_counter()
        response = client.post(url, json=payload)
        elapsed = (time.perf_counter() - started) * 1000.0
        if response.status_code != 200:
            raise RuntimeError(f"e2e request returned HTTP {response.status_code}: {response.text[:200]}")
        actual = response.headers.get("x-semcache")
        if actual != expected_header:
            raise RuntimeError(f"expected X-Semcache={expected_header}, got {actual} ({response.text[:200]})")
        return elapsed

    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15.0) as client:
            # Connection and parser warm-up.
            for _ in range(3):
                timed_post(client, exact_payload, "exact")
                timed_post(client, semantic_payloads[0], "semantic")

            for index in range(hit_samples):
                exact_latencies.append(timed_post(client, exact_payload, "exact"))
                semantic_latencies.append(
                    timed_post(client, semantic_payloads[index % len(semantic_payloads)], "semantic")
                )

            for index in range(miss_samples):
                unique_prompt = f"How do I reset my password for the customer portal? Benchmark probe {index}."
                payload = make_payload(unique_prompt, system=f"Benchmark miss probe namespace {index}.")
                miss_latencies.append(timed_post(client, payload, "miss"))
    finally:
        server.should_exit = True
        thread.join(timeout=15.0)
        sock.close()
        if thread.is_alive():
            raise RuntimeError("uvicorn server thread did not stop cleanly")

    exact_summary = latency_ms(exact_latencies)
    semantic_summary = latency_ms(semantic_latencies)
    miss_summary = latency_ms(miss_latencies)
    return {
        "transport": "uvicorn on 127.0.0.1 (ephemeral port) + httpx.Client",
        "mock_upstream_delay_ms": simulated_delay_ms,
        "exact_hit": exact_summary,
        "semantic_hit": semantic_summary,
        "mock_upstream_miss": miss_summary,
        "speedup_vs_mock_delay_median": {
            "exact_hit": round(simulated_delay_ms / float(exact_summary["p50_ms"]), 2),
            "semantic_hit": round(simulated_delay_ms / float(semantic_summary["p50_ms"]), 2),
        },
    }


def fmt_pct(numerator: int, denominator: int) -> str:
    return f"{(100.0 * numerator / denominator):.1f}%" if denominator else "n/a"


def render_markdown(results: dict[str, Any], *, threshold_sweep: list[dict[str, Any]]) -> str:
    environment = results["environment"]
    dataset = results["dataset"]
    hit_rates = results["hit_rates"]
    false_positive = results["false_positive"]
    latency = results["latency"]
    e2e = results["end_to_end_http"]
    threshold = results["threshold"]
    model = results["model"]

    lines: list[str] = []
    lines.append("# Benchmark results")
    lines.append("")
    lines.append(
        "Generated programmatically by [`benchmarks/bench.py`](./bench.py). "
        "Every number below is from the run recorded here; do not edit by hand."
    )
    lines.append("")
    lines.append("## Run and environment")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{results['generated_at_utc']}`")
    lines.append(f"- **Hardware:** {environment['cpu']} ({environment['architecture']}), {environment['memory_gib']} GiB memory")
    lines.append(f"- **OS:** `{environment['os']}`")
    lines.append(f"- **Python:** `{environment['python']}`")
    versions = environment["packages"]
    lines.append(
        "- **Packages:** "
        + ", ".join(f"`{name} {version}`" for name, version in versions.items() if version is not None)
    )
    lines.append(f"- **Embedding model:** `{model['repository']}`, quantized ONNX (`{model['name']}`), dim {model['dimension']}")
    for filename, digest in model["model_files"].items():
        lines.append(f"  - `{filename}` SHA-256 `{digest}`")
    lines.append(f"- **Command:** `{results['command']}`")
    lines.append("")
    lines.append(
        f"The cache was warmed with **{dataset['index_entries']}** entries in one namespace: "
        f"{dataset['anchor_entries']} curated canonical intents and {dataset['synthetic_filler_entries']} "
        "synthetic support prompts generated from a deterministic template grid. "
        "The filler is explicitly synthetic and is not part of the quality labels."
    )
    lines.append("")
    lines.append("## Semantic cache quality")
    lines.append("")
    lines.append(
        f"**Chosen threshold: `{threshold['selected']:.2f}`** — {threshold['selection_rule']}. "
        f"{threshold['selection']} selection; this is a single curated benchmark, not a held-out production sample."
    )
    lines.append("")
    lines.append("| Query set | N | Exact-only hits | Exact-only hit rate | Semantic-cache hits | Semantic-cache hit rate |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key, label in (
        ("paraphrases", "Paraphrases (strict, correct intent)"),
        ("exact_repeats", "Exact repeats"),
        ("all_positives", "All positives"),
    ):
        row = hit_rates[key]
        lines.append(
            f"| {label} | {row['count']} | {row['exact_only_hits']} | {fmt_pct(row['exact_only_hits'], row['count'])} "
            f"| {row['semantic_cache_hits']} | {fmt_pct(row['semantic_cache_hits'], row['count'])} |"
        )
    lines.append("")
    raw_hits = hit_rates["paraphrases"]["raw_semantic_matches"]
    lines.append(
        f"On paraphrases, the exact-only cache records {hit_rates['paraphrases']['exact_only_hits']} hits; "
        f"the semantic cache records **{hit_rates['paraphrases']['semantic_hits']} strict correct hits** "
        f"({fmt_pct(hit_rates['paraphrases']['semantic_hits'], hit_rates['paraphrases']['count'])}). "
        f"Raw nearest-neighbor matches of any kind at the threshold: {raw_hits} "
        f"({fmt_pct(raw_hits, hit_rates['paraphrases']['count'])}); a raw match is only counted as a hit above "
        "when its nearest entry is the correct intent's canonical anchor. "
        "Exact repeats are answered by the exact fast path, with no embedding call."
    )
    lines.append("")
    lines.append("| Negative set | N | False positives | False-positive rate |")
    lines.append("|---|---:|---:|---:|")
    for key, label in (("hard", "Hard negatives"), ("unrelated", "Unrelated"), ("all", "All negatives")):
        row = false_positive[key]
        lines.append(
            f"| {label} | {row['count']} | {row['false_positives']} | {fmt_pct(row['false_positives'], row['count'])} |"
        )
    lines.append("")
    lines.append(
        "A negative is a false positive when any cached entry in its namespace has cosine similarity "
        "at or above the threshold. Hard negatives are near-domain requests with a different action, "
        "object, language/runtime, or risk; unrelated negatives are off-domain requests."
    )
    lines.append("")
    lines.append("### Threshold sensitivity")
    lines.append("")
    lines.append("| Threshold | Correct paraphrase hits | Paraphrase recall | Negative false positives | Negative FPR | Youden J |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for point in threshold_sweep:
        marker = " **(selected)**" if abs(point["threshold"] - threshold["selected"]) < 1e-9 else ""
        lines.append(
            f"| {point['threshold']:.2f}{marker} | {point['correct_paraphrase_hits']}/{dataset['paraphrases']} | "
            f"{fmt_pct(point['correct_paraphrase_hits'], dataset['paraphrases'])} | "
            f"{point['false_positives']}/{dataset['negatives']} | {fmt_pct(point['false_positives'], dataset['negatives'])} | "
            f"{point['youden_j']:.3f} |"
        )
    lines.append("")
    lines.append(
        "The selection rule above is applied to the paraphrases and negatives shown here "
        "(the label set is curated and small). The sweep exposes the recall/FPR trade-off rather than "
        "claiming a universal threshold; calibrate on real traffic before production use."
    )
    lines.append("")
    lines.append("## Latency")
    lines.append("")
    lines.append(
        f"Direct in-process measurements at an index size of **{latency['index_size']}** entries "
        f"(single warm process, CPU execution provider). The semantic path measures "
        f"`query tokenization + ONNX embedding + cache lookup + cosine scan` over {latency['semantic_query_count']} "
        f"non-exact queries repeated {latency['repeats']} times. Warm-index construction "
        f"(batch embedding + storing {latency['index_size']} entries) took **{latency['warm_index_seconds']:.3f} s**."
    )
    lines.append("")
    lines.append("| Operation | Samples | p50 | p95 | Mean |")
    lines.append("|---|---:|---:|---:|---:|")
    exact_direct = latency["exact_key_lookup"]
    semantic_direct = latency["embedding_plus_semantic_lookup"]
    lines.append(
        f"| Exact key lookup (fast path) | {exact_direct['samples']} | {exact_direct['p50_us']:.2f} µs | "
        f"{exact_direct['p95_us']:.2f} µs | {exact_direct['mean_us']:.2f} µs |"
    )
    lines.append(
        f"| Query embedding + semantic lookup | {semantic_direct['samples']} | {semantic_direct['p50_ms']:.3f} ms | "
        f"{semantic_direct['p95_ms']:.3f} ms | {semantic_direct['mean_ms']:.3f} ms |"
    )
    lines.append("")
    lines.append("## End-to-end HTTP proxy vs simulated upstream")
    lines.append("")
    lines.append(
        "Measured through a real local `uvicorn` server on loopback with an `httpx` client. The upstream is "
        f"`MockUpstream(delay_seconds={e2e['mock_upstream_delay_ms'] / 1000.0})`, so an uncached request sleeps "
        f"{e2e['mock_upstream_delay_ms']:.0f} ms before returning; it is not a real vendor API call."
    )
    lines.append("")
    lines.append("| Path | Samples | p50 | p95 | Mean |")
    lines.append("|---|---:|---:|---:|---:|")
    for key, label in (
        ("exact_hit", "Exact cache hit"),
        ("semantic_hit", "Semantic cache hit"),
        ("mock_upstream_miss", "Mock-upstream miss"),
    ):
        row = e2e[key]
        lines.append(
            f"| {label} | {row['samples']} | {row['p50_ms']:.2f} ms | {row['p95_ms']:.2f} ms | {row['mean_ms']:.2f} ms |"
        )
    speedup = e2e["speedup_vs_mock_delay_median"]
    lines.append("")
    lines.append(
        f"At the median, the exact hit is **{speedup['exact_hit']:.1f}x** faster than the "
        f"{e2e['mock_upstream_delay_ms']:.0f} ms simulated upstream delay, and the semantic hit is "
        f"**{speedup['semantic_hit']:.1f}x** faster. End-to-end numbers include FastAPI routing, JSON parsing, "
        "cache work, and loopback HTTP overhead."
    )
    lines.append("")
    lines.append("## Interpretation and limitations")
    lines.append("")
    lines.append(
        "- **Curated, in-sample labels.** The 48 paraphrases and 48 negatives were written for this project; "
        "the threshold is chosen on the same labels. These are not production hit-rate or FPR guarantees."
    )
    lines.append(
        "- **Filler interference is real.** The 488 synthetic prompts share the namespace, so a paraphrase can "
        "occasionally be pulled toward a filler entry instead of its intended anchor. Strict hit accounting "
        "reports that rather than hiding it."
    )
    lines.append(
        "- **Hard negatives are adversarial.** Language-specific, error-type, permission-level, and adjacent-action "
        "requests often have high embedding similarity to the right-looking answer. Raising the threshold "
        "trades away paraphrase recall."
    )
    lines.append(
        "- **Latency scope.** Numbers are single-process CPU measurements from this machine. ONNX Runtime "
        "thread count, CPU frequency scaling, thermal state, batch traffic, namespace size, and response size all move them."
    )
    lines.append(
        "- **Cache scope.** The cache is in-memory and per-process, uses per-namespace LRU with TTL, and "
        "does not share state across replicas. A production deployment usually adds a shared index and/or "
        "negative-caching policy. The mock upstream is not a real provider."
    )
    lines.append(
        "- **Threshold selection rule.** " + threshold["selection_rule"] + "."
    )
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("uv sync --python 3.12 --extra dev --extra onnx")
    lines.append("uv run --python 3.12 python scripts/download_models.py")
    lines.append("uv run --python 3.12 --extra dev --extra onnx pytest -q")
    lines.append(results["command"])
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "benchmarks" / "data")
    parser.add_argument("--index-size", type=int, default=500, help="total entries in the evaluated namespace")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="fixed cosine threshold; default maximizes paraphrase recall under a 5%% negative-FPR budget",
    )
    parser.add_argument("--upstream-delay-ms", type=float, default=350.0, help="simulated MockUpstream delay")
    parser.add_argument("--latency-repeats", type=int, default=5, help="passes over paraphrases + negatives for direct latency")
    parser.add_argument("--hit-samples", type=int, default=20, help="end-to-end exact and semantic hit samples")
    parser.add_argument("--miss-samples", type=int, default=5, help="end-to-end mock-upstream miss samples")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "results.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "benchmarks" / "RESULTS.md")
    args = parser.parse_args(argv)

    if args.index_size < 1:
        parser.error("--index-size must be positive")
    if args.upstream_delay_ms < 0:
        parser.error("--upstream-delay-ms must be non-negative")
    if args.latency_repeats < 1 or args.hit_samples < 1 or args.miss_samples < 1:
        parser.error("sample counts and repeats must be positive")
    if args.threshold is not None and not (0.0 <= args.threshold <= 1.0):
        parser.error("--threshold must be in [0, 1]")

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    command_parts = ["uv run", "--python", "3.12", "--extra", "onnx", "python", "benchmarks/bench.py"]
    if sys.argv[1:]:
        command_parts.extend(sys.argv[1:])
    command = " ".join(command_parts)

    print(f"[bench] loading dataset from {args.data_dir}")
    anchors, paraphrases, negatives = load_dataset(args.data_dir)
    if args.index_size < len(anchors):
        parser.error(f"--index-size must be at least the number of anchors ({len(anchors)})")
    filler_count = args.index_size - len(anchors)
    eval_texts = (
        {item["canonical"] for item in anchors}
        | {item["query"] for item in paraphrases}
        | {item["query"] for item in negatives}
    )
    fillers = generate_filler(eval_texts, filler_count)
    warm_texts = [item["canonical"] for item in anchors] + fillers
    if len(set(warm_texts)) != args.index_size:
        raise RuntimeError("warm index texts are not unique")

    print(f"[bench] loading ONNX model from {args.model_dir}")
    embedder = OnnxMiniLMEmbedder(args.model_dir)
    model_info = embedder.info()
    model_info["repository"] = "Xenova/all-MiniLM-L6-v2"
    model_info["source_url"] = "https://huggingface.co/Xenova/all-MiniLM-L6-v2"

    print(f"[bench] embedding and warming {args.index_size} entries")
    warm_started = time.perf_counter()
    warm_vectors = embedder.embed(warm_texts)
    embedding_seconds = time.perf_counter() - warm_started
    if warm_vectors.shape != (args.index_size, embedder.dimension):
        raise RuntimeError(f"unexpected warm vector shape {warm_vectors.shape}")
    warm_ids = [f"anchor:{item['id']}" for item in anchors] + [
        f"filler:{index:04d}" for index in range(len(fillers))
    ]
    warm = [WarmItem(warm_id, text, vector) for warm_id, text, vector in zip(warm_ids, warm_texts, warm_vectors)]

    scoring_cache = SemanticCache(
        embedder,
        similarity_threshold=0.0,
        ttl_seconds=CACHE_TTL_SECONDS,
        max_entries_per_namespace=args.index_size + EXTRA_NAMESPACE_CAPACITY,
    )
    warm_seconds = warm_cache(scoring_cache, BENCH_TENANT, warm)
    key_to_id = {request_key(BENCH_TENANT, make_payload(item.text)): item.id for item in warm}
    if len(key_to_id) != args.index_size:
        raise RuntimeError("warm request keys collided")

    print("[bench] scoring paraphrases, exact repeats, and negatives")
    paraphrase_scores: list[dict[str, Any]] = []
    for item in paraphrases:
        vector = embedder.embed([item["query"]])[0]
        nearest = nearest_for(scoring_cache, item["query"], vector, key_to_id)
        exact_hit = scoring_cache.exact_lookup(BENCH_TENANT, make_payload(item["query"])).kind == "exact"
        paraphrase_scores.append(
            {
                "id": item["id"],
                "intent": item["intent"],
                "query": item["query"],
                "exact_hit": exact_hit,
                "nearest_id": nearest["nearest_id"],
                "similarity": round(nearest["similarity"], 6),
            }
        )
    repeat_scores: list[dict[str, Any]] = []
    for anchor in anchors:
        exact_hit = scoring_cache.exact_lookup(BENCH_TENANT, make_payload(anchor["canonical"])).kind == "exact"
        repeat_scores.append({"id": anchor["id"], "query": anchor["canonical"], "exact_hit": exact_hit})
    negative_scores: list[dict[str, Any]] = []
    for item in negatives:
        vector = embedder.embed([item["query"]])[0]
        nearest = nearest_for(scoring_cache, item["query"], vector, key_to_id)
        negative_scores.append(
            {
                "id": item["id"],
                "category": item["category"],
                "query": item["query"],
                "nearest_id": nearest["nearest_id"],
                "similarity": round(nearest["similarity"], 6),
            }
        )

    if args.threshold is not None:
        selected_threshold = float(args.threshold)
        threshold_selection = "fixed via --threshold"
        selected_point = threshold_point(selected_threshold, paraphrase_scores, negative_scores)
        points = [
            threshold_point(round(0.30 + 0.01 * index, 2), paraphrase_scores, negative_scores)
            for index in range(66)
        ]
        rule = "fixed by caller; not selected on these labels"
    else:
        selected_threshold, selected_point, points, rule = select_threshold(
            paraphrase_scores, negative_scores
        )
        threshold_selection = "automatic"
    selected_threshold = round(float(selected_threshold), 2)
    selected_point = threshold_point(selected_threshold, paraphrase_scores, negative_scores)

    for item in paraphrase_scores:
        item["correct_hit_at_threshold"] = (
            item["nearest_id"] == f"anchor:{item['intent']}" and item["similarity"] >= selected_threshold
        )
        item["raw_match_at_threshold"] = (
            item["nearest_id"] is not None and item["similarity"] >= selected_threshold
        )
    for item in negative_scores:
        item["false_positive_at_threshold"] = (
            item["nearest_id"] is not None and item["similarity"] >= selected_threshold
        )
    for item in repeat_scores:
        item["hit_at_threshold"] = item["exact_hit"]

    paraphrase_count = len(paraphrase_scores)
    repeat_count = len(repeat_scores)
    negative_count = len(negative_scores)
    correct_paraphrase_hits = sum(1 for item in paraphrase_scores if item["correct_hit_at_threshold"])
    raw_paraphrase_matches = sum(1 for item in paraphrase_scores if item["raw_match_at_threshold"])
    exact_paraphrase_hits = sum(1 for item in paraphrase_scores if item["exact_hit"])
    exact_repeat_hits = sum(1 for item in repeat_scores if item["exact_hit"])
    exact_only_hits_all = exact_paraphrase_hits + exact_repeat_hits
    semantic_cache_hits_all = correct_paraphrase_hits + exact_repeat_hits

    hard_negatives = [item for item in negative_scores if item["category"] == "hard"]
    unrelated_negatives = [item for item in negative_scores if item["category"] == "unrelated"]
    hard_fp = sum(1 for item in hard_negatives if item["false_positive_at_threshold"])
    unrelated_fp = sum(1 for item in unrelated_negatives if item["false_positive_at_threshold"])
    total_fp = hard_fp + unrelated_fp

    hit_rates = {
        "paraphrases": {
            "count": paraphrase_count,
            "exact_only_hits": exact_paraphrase_hits,
            "exact_only_hit_rate": exact_paraphrase_hits / paraphrase_count,
            "semantic_cache_hits": correct_paraphrase_hits,
            "semantic_cache_hit_rate": correct_paraphrase_hits / paraphrase_count,
            "semantic_hits": correct_paraphrase_hits,
            "semantic_hit_rate": correct_paraphrase_hits / paraphrase_count,
            "raw_semantic_matches": raw_paraphrase_matches,
            "raw_semantic_match_rate": raw_paraphrase_matches / paraphrase_count,
        },
        "exact_repeats": {
            "count": repeat_count,
            "exact_only_hits": exact_repeat_hits,
            "exact_only_hit_rate": exact_repeat_hits / repeat_count,
            "semantic_cache_hits": exact_repeat_hits,
            "semantic_cache_hit_rate": exact_repeat_hits / repeat_count,
            "semantic_hits": exact_repeat_hits,
            "semantic_hit_rate": exact_repeat_hits / repeat_count,
        },
        "all_positives": {
            "count": paraphrase_count + repeat_count,
            "exact_only_hits": exact_only_hits_all,
            "exact_only_hit_rate": exact_only_hits_all / (paraphrase_count + repeat_count),
            "semantic_cache_hits": semantic_cache_hits_all,
            "semantic_cache_hit_rate": semantic_cache_hits_all / (paraphrase_count + repeat_count),
            "semantic_hits": semantic_cache_hits_all,
            "semantic_hit_rate": semantic_cache_hits_all / (paraphrase_count + repeat_count),
        },
    }
    false_positive = {
        "negatives": negative_count,
        "false_positives": total_fp,
        "fpr": total_fp / negative_count,
        "hard": {
            "count": len(hard_negatives),
            "false_positives": hard_fp,
            "fpr": hard_fp / len(hard_negatives),
        },
        "unrelated": {
            "count": len(unrelated_negatives),
            "false_positives": unrelated_fp,
            "fpr": unrelated_fp / len(unrelated_negatives),
        },
        "all": {
            "count": negative_count,
            "false_positives": total_fp,
            "fpr": total_fp / negative_count,
        },
    }

    print(
        f"[bench] selected threshold {selected_threshold:.2f}: "
        f"paraphrase correct hits {correct_paraphrase_hits}/{paraphrase_count}, "
        f"negative FPs {total_fp}/{negative_count} (hard {hard_fp}, unrelated {unrelated_fp})"
    )

    print(f"[bench] building final warmed cache ({args.index_size} entries)")
    cache = SemanticCache(
        embedder,
        similarity_threshold=selected_threshold,
        ttl_seconds=CACHE_TTL_SECONDS,
        max_entries_per_namespace=args.index_size + EXTRA_NAMESPACE_CAPACITY,
    )
    final_warm_seconds = warm_cache(cache, BENCH_TENANT, warm)
    if cache.snapshot()["entries"] != args.index_size:
        raise RuntimeError("final cache warm-up did not produce the expected entry count")

    # Direct exact-key fast-path lookup latency.
    exact_payload = make_payload(anchors[0]["canonical"])
    for _ in range(100):
        if cache.exact_lookup(BENCH_TENANT, exact_payload).kind != "exact":
            raise RuntimeError("exact warm-up lookup missed")
    exact_latencies_us: list[float] = []
    for _ in range(2000):
        started_ns = time.perf_counter_ns()
        result = cache.exact_lookup(BENCH_TENANT, exact_payload)
        elapsed_us = (time.perf_counter_ns() - started_ns) / 1000.0
        if result.kind != "exact":
            raise RuntimeError("exact lookup unexpectedly missed during latency measurement")
        exact_latencies_us.append(elapsed_us)

    # Direct embedding + semantic lookup latency over non-exact queries.
    semantic_queries = [("paraphrase", item) for item in paraphrases] + [
        ("negative", item) for item in negatives
    ]
    for _, item in semantic_queries[:12]:
        query = item["query"]
        cache.semantic_lookup(build_namespace(BENCH_TENANT, make_payload(query)), embedder.embed([query])[0])

    semantic_latencies_ms: list[float] = []
    raw_by_id = {item["id"]: item for item in paraphrase_scores + negative_scores}
    checked: set[str] = set()
    for _ in range(args.latency_repeats):
        for _, item in semantic_queries:
            query = item["query"]
            namespace = build_namespace(BENCH_TENANT, make_payload(query))
            started = time.perf_counter()
            vector = embedder.embed([query])[0]
            result = cache.semantic_lookup(namespace, vector)
            semantic_latencies_ms.append((time.perf_counter() - started) * 1000.0)
            if item["id"] not in checked:
                checked.add(item["id"])
                nearest_id = key_to_id.get(result.entry.request_key) if result.entry is not None else None
                actual_similarity = float(result.similarity) if result.similarity is not None else -1.0
                expected = raw_by_id[item["id"]]
                score_drifted = abs(actual_similarity - expected["similarity"]) > 1e-4
                wrong_live_neighbor = (
                    nearest_id is not None and nearest_id != expected["nearest_id"]
                )
                unexpected_hit = nearest_id is None and actual_similarity >= selected_threshold
                if score_drifted or wrong_live_neighbor or unexpected_hit:
                    raise RuntimeError(
                        f"single-query score drifted for {item['id']}: "
                        f"got (returned={nearest_id}, raw={actual_similarity}) expected "
                        f"({expected['nearest_id']}, {expected['similarity']})"
                    )

    if cache.snapshot()["entries"] != args.index_size:
        raise RuntimeError("semantic lookups changed the warmed index size")

    latency = {
        "index_size": args.index_size,
        "semantic_query_count": len(semantic_queries),
        "repeats": args.latency_repeats,
        "exact_key_lookup": latency_us(exact_latencies_us),
        "embedding_plus_semantic_lookup": latency_ms(semantic_latencies_ms),
        "warm_index_seconds": round(embedding_seconds + final_warm_seconds, 4),
        "warm_embedding_seconds": round(embedding_seconds, 4),
        "warm_store_seconds": round(final_warm_seconds, 4),
    }

    print(
        f"[bench] direct semantic path p50={latency['embedding_plus_semantic_lookup']['p50_ms']:.3f} ms, "
        f"p95={latency['embedding_plus_semantic_lookup']['p95_ms']:.3f} ms"
    )

    semantic_payloads = [
        make_payload(item["query"])
        for item in paraphrase_scores
        if item["correct_hit_at_threshold"]
    ]
    if len(semantic_payloads) != correct_paraphrase_hits:
        raise RuntimeError("internal mismatch building semantic hit payloads")
    print(f"[bench] end-to-end loopback HTTP with MockUpstream delay={args.upstream_delay_ms:.0f} ms")
    end_to_end = run_end_to_end(
        cache,
        embedder,
        threshold=selected_threshold,
        simulated_delay_ms=args.upstream_delay_ms,
        hit_samples=args.hit_samples,
        miss_samples=args.miss_samples,
        exact_payload=exact_payload,
        semantic_payloads=semantic_payloads,
        index_size=args.index_size,
    )
    print(
        f"[bench] e2e p50 ms: exact={end_to_end['exact_hit']['p50_ms']:.2f}, "
        f"semantic={end_to_end['semantic_hit']['p50_ms']:.2f}, "
        f"mock-miss={end_to_end['mock_upstream_miss']['p50_ms']:.2f}"
    )

    sweep_values = {0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90}
    sweep_values.add(selected_threshold)
    all_points = {
        round(0.30 + 0.01 * index, 2): threshold_point(
            round(0.30 + 0.01 * index, 2), paraphrase_scores, negative_scores
        )
        for index in range(66)
    }
    threshold_sweep = [all_points[value] for value in sorted(sweep_values)]

    selected_point = threshold_point(selected_threshold, paraphrase_scores, negative_scores)

    results: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": generated_at,
        "command": command,
        "environment": {
            **hardware_info(),
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "packages": package_versions(),
        },
        "model": model_info,
        "dataset": {
            "anchors": len(anchors),
            "paraphrases": paraphrase_count,
            "exact_repeats": repeat_count,
            "negatives": negative_count,
            "negatives_hard": len(hard_negatives),
            "negatives_unrelated": len(unrelated_negatives),
            "index_entries": args.index_size,
            "anchor_entries": len(anchors),
            "synthetic_filler_entries": len(fillers),
            "filler_generator": "deterministic strided grid: 'How can I {action} {object} using {surface}?'",
            "files": ["benchmarks/data/anchors.jsonl", "benchmarks/data/paraphrases.jsonl", "benchmarks/data/negatives.jsonl"],
        },
        "threshold": {
            "selected": selected_threshold,
            "selection": threshold_selection,
            "selection_rule": rule,
            "objective": "maximum paraphrase recall subject to total negative FPR <= 5%, in-sample",
            "grid": {"min": 0.30, "max": 0.95, "step": 0.01},
            "selected_point": selected_point,
        },
        "threshold_sweep": threshold_sweep,
        "hit_rates": hit_rates,
        "false_positive": false_positive,
        "latency": latency,
        "end_to_end_http": end_to_end,
        "scores": {
            "paraphrases": paraphrase_scores,
            "exact_repeats": repeat_scores,
            "negatives": negative_scores,
        },
        "methodology_notes": [
            "Exact-only baseline uses the same warmed cache and looks up the full canonical request only.",
            "Semantic-cache hits on paraphrases require the nearest cached entry to be the correct intent's anchor at or above the threshold.",
            "False positives count any negative whose nearest cached entry has similarity at or above the threshold.",
            "Threshold is selected in-sample on this curated dataset; production thresholds should be calibrated on real traffic.",
            "The 488 synthetic filler entries are generated from templates and share the benchmark namespace.",
            "Latency excludes index warm-up; end-to-end latency includes a real uvicorn loopback server and httpx client.",
        ],
    }

    markdown = render_markdown(results, threshold_sweep=threshold_sweep)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.markdown.write_text(markdown, encoding="utf-8")
    print(f"[bench] wrote {args.output} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
