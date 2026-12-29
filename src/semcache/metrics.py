"""Small dependency-free Prometheus metrics registry for the proxy."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from threading import Lock
from typing import Any

_OUTCOMES = ("exact", "semantic", "miss", "bypass", "error")
_LOOKUP_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(**labels: str) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{key}="{_escape_label(value)}"' for key, value in labels.items())
    return "{" + inner + "}"


class Metrics:
    """Thread-safe request counters and a lookup-duration histogram."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests = {outcome: 0 for outcome in _OUTCOMES}
        self._bypass_reasons: dict[str, int] = defaultdict(int)
        self._error_types: dict[str, int] = defaultdict(int)
        self._store_skips: dict[str, int] = defaultdict(int)
        self._duration_count = 0
        self._duration_sum = 0.0
        self._bucket_counts = [0] * len(_LOOKUP_BUCKETS)

    def record_outcome(self, outcome: str) -> None:
        if outcome not in self._requests:
            raise ValueError(f"unknown outcome: {outcome}")
        with self._lock:
            self._requests[outcome] += 1

    def record_bypass(self, reason: str) -> None:
        with self._lock:
            self._bypass_reasons[reason] += 1

    def record_error(self, error_type: str) -> None:
        with self._lock:
            self._error_types[error_type] += 1

    def record_store_skip(self, reason: str) -> None:
        with self._lock:
            self._store_skips[reason] += 1

    def observe_lookup(self, seconds: float) -> None:
        seconds = max(0.0, float(seconds))
        with self._lock:
            self._duration_count += 1
            self._duration_sum += seconds
            for index, bound in enumerate(_LOOKUP_BUCKETS):
                if seconds <= bound:
                    self._bucket_counts[index] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            buckets = []
            for bound, count in zip(_LOOKUP_BUCKETS, self._bucket_counts):
                buckets.append({"le": bound, "count": count})
            buckets.append({"le": "+Inf", "count": self._duration_count})
            return {
                "requests": dict(self._requests),
                "bypass_reasons": dict(sorted(self._bypass_reasons.items())),
                "error_types": dict(sorted(self._error_types.items())),
                "store_skips": dict(sorted(self._store_skips.items())),
                "lookup_duration_seconds": {
                    "count": self._duration_count,
                    "sum": self._duration_sum,
                    "avg": (self._duration_sum / self._duration_count) if self._duration_count else None,
                    "buckets": buckets,
                },
            }

    def prometheus(
        self,
        *,
        cache: Mapping[str, Any],
        version: str,
        embedder: str,
        upstream: str,
    ) -> str:
        snap = self.snapshot()
        lines: list[str] = []

        lines.append("# HELP semcache_requests_total Chat completion requests by final cache outcome.")
        lines.append("# TYPE semcache_requests_total counter")
        for outcome in _OUTCOMES:
            lines.append(f"semcache_requests_total{_labels(outcome=outcome)} {snap['requests'][outcome]}")

        lines.append("# HELP semcache_bypasses_total Requests that bypassed the cache, by reason.")
        lines.append("# TYPE semcache_bypasses_total counter")
        for reason, count in snap["bypass_reasons"].items():
            lines.append(f"semcache_bypasses_total{_labels(reason=reason)} {count}")

        lines.append("# HELP semcache_errors_total Requests ending with a cache or upstream error.")
        lines.append("# TYPE semcache_errors_total counter")
        for error_type, count in snap["error_types"].items():
            lines.append(f"semcache_errors_total{_labels(type=error_type)} {count}")

        lines.append("# HELP semcache_store_skips_total Upstream 2xx responses not stored, by reason.")
        lines.append("# TYPE semcache_store_skips_total counter")
        for reason, count in snap["store_skips"].items():
            lines.append(f"semcache_store_skips_total{_labels(reason=reason)} {count}")

        lines.append("# HELP semcache_lookup_duration_seconds Exact key lookup, or query embedding plus semantic search.")
        lines.append("# TYPE semcache_lookup_duration_seconds histogram")
        for bucket in snap["lookup_duration_seconds"]["buckets"]:
            lines.append(
                "semcache_lookup_duration_seconds_bucket"
                f'{_labels(le=str(bucket["le"]))} {bucket["count"]}'
            )
        lines.append(f"semcache_lookup_duration_seconds_sum {snap['lookup_duration_seconds']['sum']!r}")
        lines.append(f"semcache_lookup_duration_seconds_count {snap['lookup_duration_seconds']['count']}")

        lines.append("# HELP semcache_cache_entries Current live cached responses.")
        lines.append("# TYPE semcache_cache_entries gauge")
        lines.append(f"semcache_cache_entries {int(cache['entries'])}")
        lines.append("# HELP semcache_cache_namespaces Current non-empty isolation namespaces.")
        lines.append("# TYPE semcache_cache_namespaces gauge")
        lines.append(f"semcache_cache_namespaces {int(cache['namespaces'])}")

        lines.append("# HELP semcache_cache_stores_total Successful cache inserts or replacements.")
        lines.append("# TYPE semcache_cache_stores_total counter")
        lines.append(f"semcache_cache_stores_total {int(cache['stores'])}")
        lines.append("# HELP semcache_cache_evictions_total LRU evictions from full namespaces.")
        lines.append("# TYPE semcache_cache_evictions_total counter")
        lines.append(f"semcache_cache_evictions_total {int(cache['evictions'])}")
        lines.append("# HELP semcache_cache_expirations_total Entries removed because their TTL elapsed.")
        lines.append("# TYPE semcache_cache_expirations_total counter")
        lines.append(f"semcache_cache_expirations_total {int(cache['expirations'])}")

        lines.append("# HELP semcache_info Build and backend information.")
        lines.append("# TYPE semcache_info gauge")
        lines.append(
            f"semcache_info{_labels(version=version, embedder=embedder, upstream=upstream)} 1"
        )
        return "\n".join(lines) + "\n"


__all__ = ["Metrics"]
