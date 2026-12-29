"""Thread-safe in-memory semantic cache with exact and cosine-similarity lookup."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import RLock
from typing import Any, Literal

import numpy as np

from .policy import Namespace, build_namespace, request_key, validate_tenant

MatchKind = Literal["exact", "semantic", "miss"]


@dataclass(frozen=True)
class CachedResponse:
    """The only upstream response fields retained by the cache."""

    body: bytes
    status_code: int = 200
    media_type: str = "application/json"


@dataclass
class CacheEntry:
    namespace: Namespace
    request_key: str
    embedding: np.ndarray  # unit-norm float32, shape (dimension,)
    response: CachedResponse
    created_at: float
    expires_at: float
    last_access: float


@dataclass(frozen=True)
class LookupResult:
    kind: MatchKind
    entry: CacheEntry | None = None
    similarity: float | None = None


def _unit_vector(embedding: np.ndarray | Any, dimension: int) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vector.size != dimension:
        raise ValueError(f"embedding has dimension {vector.size}, expected {dimension}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("embedding contains non-finite values")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return np.zeros(dimension, dtype=np.float32)
    return (vector / norm).astype(np.float32, copy=False)


class SemanticCache:
    """In-memory exact + semantic cache.

    * Exact keys are SHA-256 over the full request + tenant.
    * Semantic neighbors are searched only inside an isolation ``Namespace``.
    * TTL is measured with a monotonic clock from entry creation.
    * Each namespace is LRU-bounded; any hit refreshes recency.
    """

    def __init__(
        self,
        embedder: Any,
        *,
        similarity_threshold: float = 0.80,
        ttl_seconds: float = 3600.0,
        max_entries_per_namespace: int = 256,
        max_response_bytes: int = 1_048_576,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not (0.0 <= float(similarity_threshold) <= 1.0):
            raise ValueError("similarity_threshold must be between 0 and 1")
        if float(ttl_seconds) <= 0.0:
            raise ValueError("ttl_seconds must be positive")
        if int(max_entries_per_namespace) < 1:
            raise ValueError("max_entries_per_namespace must be at least 1")
        if int(max_response_bytes) < 1:
            raise ValueError("max_response_bytes must be positive")

        self.embedder = embedder
        self.dimension = int(embedder.dimension)
        self.similarity_threshold = float(similarity_threshold)
        self.ttl_seconds = float(ttl_seconds)
        self.max_entries_per_namespace = int(max_entries_per_namespace)
        self.max_response_bytes = int(max_response_bytes)
        self._clock = clock
        self._lock = RLock()
        self._exact: dict[str, CacheEntry] = {}
        self._namespaces: dict[Namespace, OrderedDict[str, CacheEntry]] = {}
        self._stores = 0
        self._replacements = 0
        self._evictions = 0
        self._expirations = 0

    # ------------------------------------------------------------------ locking helpers
    def _remove_locked(self, entry: CacheEntry) -> None:
        exact = self._exact.get(entry.request_key)
        if exact is entry:
            del self._exact[entry.request_key]
        bucket = self._namespaces.get(entry.namespace)
        if bucket is not None:
            current = bucket.get(entry.request_key)
            if current is entry:
                del bucket[entry.request_key]
            if not bucket:
                self._namespaces.pop(entry.namespace, None)

    def _purge_expired_locked(self, namespace: Namespace, bucket: OrderedDict[str, CacheEntry], now: float) -> None:
        expired = [key for key, entry in bucket.items() if now >= entry.expires_at]
        for key in expired:
            entry = bucket.pop(key)
            if self._exact.get(key) is entry:
                del self._exact[key]
            self._expirations += 1
        if not bucket:
            self._namespaces.pop(namespace, None)

    def _touch_locked(self, entry: CacheEntry, now: float) -> None:
        entry.last_access = now
        bucket = self._namespaces[entry.namespace]
        bucket.move_to_end(entry.request_key)

    # ------------------------------------------------------------------ public API
    def exact_lookup(self, tenant: str, request: Mapping[str, Any]) -> LookupResult:
        """O(1) exact-match lookup; does not invoke the embedding model."""

        validate_tenant(tenant)
        key = request_key(tenant, request)
        with self._lock:
            entry = self._exact.get(key)
            if entry is None:
                return LookupResult("miss")
            now = self._clock()
            if now >= entry.expires_at:
                self._remove_locked(entry)
                self._expirations += 1
                return LookupResult("miss")
            self._touch_locked(entry, now)
            return LookupResult("exact", entry, 1.0)

    def semantic_lookup(
        self,
        namespace: Namespace,
        embedding: np.ndarray | Any,
    ) -> LookupResult:
        """Nearest-neighbor cosine lookup restricted to one namespace."""

        if not isinstance(namespace, Namespace):
            raise TypeError("namespace must be a Namespace")
        validate_tenant(namespace.tenant)
        vector = _unit_vector(embedding, self.dimension)
        if not np.any(vector):
            return LookupResult("miss")

        with self._lock:
            now = self._clock()
            bucket = self._namespaces.get(namespace)
            if bucket is None:
                return LookupResult("miss")
            self._purge_expired_locked(namespace, bucket, now)
            bucket = self._namespaces.get(namespace)
            if not bucket:
                return LookupResult("miss")

            best_entry: CacheEntry | None = None
            best_similarity = -2.0
            for entry in bucket.values():
                similarity = float(np.dot(vector, entry.embedding))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_entry = entry

            if best_entry is None or best_similarity < self.similarity_threshold:
                return LookupResult("miss", similarity=best_similarity if best_entry is not None else None)

            self._touch_locked(best_entry, now)
            return LookupResult(
                "semantic",
                best_entry,
                min(1.0, max(-1.0, best_similarity)),
            )

    def store(
        self,
        tenant: str,
        request: Mapping[str, Any],
        embedding: np.ndarray | Any,
        response: CachedResponse,
    ) -> CacheEntry:
        """Insert or replace a successful response and enforce namespace LRU.

        Non-2xx responses are rejected here as well as in the proxy so an
        error can never enter the cache through a caller mistake.
        """

        validate_tenant(tenant)
        if not isinstance(response, CachedResponse):
            raise TypeError("response must be a CachedResponse")
        if not (200 <= response.status_code < 300):
            raise ValueError("only 2xx responses can be cached")
        if not response.body:
            raise ValueError("empty response bodies are not cached")
        if len(response.body) > self.max_response_bytes:
            raise ValueError(
                f"response body is {len(response.body)} bytes, above max_response_bytes={self.max_response_bytes}"
            )

        namespace = build_namespace(tenant, request)
        key = request_key(tenant, request)
        vector = _unit_vector(embedding, self.dimension)
        now = self._clock()
        entry = CacheEntry(
            namespace=namespace,
            request_key=key,
            embedding=vector,
            response=response,
            created_at=now,
            expires_at=now + self.ttl_seconds,
            last_access=now,
        )

        with self._lock:
            bucket = self._namespaces.get(namespace)
            if bucket is None:
                bucket = OrderedDict()
                self._namespaces[namespace] = bucket
            else:
                self._purge_expired_locked(namespace, bucket, now)
                bucket = self._namespaces.get(namespace)
                if bucket is None:
                    bucket = OrderedDict()
                    self._namespaces[namespace] = bucket

            existing = bucket.get(key)
            if existing is not None:
                bucket.pop(key, None)
                if self._exact.get(key) is existing:
                    del self._exact[key]
                self._replacements += 1

            bucket[key] = entry
            self._exact[key] = entry
            self._stores += 1

            while len(bucket) > self.max_entries_per_namespace:
                evicted_key, evicted = bucket.popitem(last=False)
                if self._exact.get(evicted_key) is evicted:
                    del self._exact[evicted_key]
                self._evictions += 1

        return entry

    def remove_namespace(self, namespace: Namespace) -> int:
        """Drop every entry in a namespace (useful for invalidation/tests)."""

        with self._lock:
            bucket = self._namespaces.pop(namespace, None)
            if bucket is None:
                return 0
            for key, entry in bucket.items():
                if self._exact.get(key) is entry:
                    del self._exact[key]
            return len(bucket)

    def snapshot(self) -> dict[str, int | float]:
        """Purge expired entries and return a consistent storage snapshot."""

        with self._lock:
            now = self._clock()
            for namespace, bucket in list(self._namespaces.items()):
                self._purge_expired_locked(namespace, bucket, now)
            return {
                "entries": len(self._exact),
                "namespaces": len(self._namespaces),
                "stores": self._stores,
                "replacements": self._replacements,
                "evictions": self._evictions,
                "expirations": self._expirations,
                "max_entries_per_namespace": self.max_entries_per_namespace,
                "ttl_seconds": self.ttl_seconds,
                "similarity_threshold": self.similarity_threshold,
                "max_response_bytes": self.max_response_bytes,
            }


__all__ = [
    "CacheEntry",
    "CachedResponse",
    "LookupResult",
    "Namespace",
    "SemanticCache",
]

