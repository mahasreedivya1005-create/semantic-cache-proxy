from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from semcache.cache import CachedResponse, SemanticCache
from semcache.policy import build_namespace
from tests.helpers import chat_request


class FrozenClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class FixedEmbedder:
    name = "fixed"

    def __init__(self, dimension: int = 3) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts):
        return np.zeros((len(texts), self._dimension), dtype=np.float32)

    def info(self):
        return {"name": self.name, "dimension": self._dimension}


def make_cache(
    *,
    clock: FrozenClock | None = None,
    threshold: float = 0.8,
    ttl: float = 60.0,
    max_entries: int = 16,
    max_response_bytes: int = 1024,
) -> SemanticCache:
    return SemanticCache(
        FixedEmbedder(),
        similarity_threshold=threshold,
        ttl_seconds=ttl,
        max_entries_per_namespace=max_entries,
        max_response_bytes=max_response_bytes,
        clock=clock or FrozenClock(),
    )


def store_prompt(
    cache: SemanticCache,
    prompt: str,
    vector,
    *,
    tenant: str = "tenant-a",
    status_code: int = 200,
    body: bytes | None = None,
    **extra,
):
    request = chat_request(prompt, **extra)
    if body is None:
        body = json.dumps({"prompt": prompt}).encode("utf-8")
    cache.store(
        tenant,
        request,
        np.asarray(vector, dtype=np.float32),
        CachedResponse(body=body, status_code=status_code),
    )
    return request


def test_exact_hit_has_priority_and_does_not_need_embedding() -> None:
    clock = FrozenClock(100.0)
    cache = make_cache(clock=clock)
    request = store_prompt(cache, "How do I reset my password?", [1, 0, 0], body=b'{"answer":"reset"}')

    result = cache.exact_lookup("tenant-a", request)

    assert result.kind == "exact"
    assert result.similarity == 1.0
    assert result.entry is not None
    assert result.entry.response.body == b'{"answer":"reset"}'

    assert cache.exact_lookup("tenant-a", {**request, "temperature": 0}).kind == "miss"
    assert cache.exact_lookup("tenant-b", request).kind == "miss"


def test_exact_hit_refreshes_lru_recency() -> None:
    clock = FrozenClock()
    cache = make_cache(clock=clock, max_entries=2)
    request_a = store_prompt(cache, "prompt-a", [1, 0, 0])
    clock.advance(1)
    request_b = store_prompt(cache, "prompt-b", [0, 1, 0])
    clock.advance(1)

    hit = cache.exact_lookup("tenant-a", request_a)
    assert hit.kind == "exact"
    assert hit.entry is not None
    assert hit.entry.last_access == clock.now

    store_prompt(cache, "prompt-c", [0, 0, 1])
    snapshot = cache.snapshot()
    assert snapshot["entries"] == 2
    assert snapshot["evictions"] == 1
    assert cache.exact_lookup("tenant-a", request_a).kind == "exact"
    assert cache.exact_lookup("tenant-a", request_b).kind == "miss"


def test_semantic_lookup_returns_nearest_above_threshold_with_similarity() -> None:
    clock = FrozenClock()
    cache = make_cache(clock=clock, threshold=0.8)
    request_a = store_prompt(cache, "prompt-a", [1, 0, 0])
    store_prompt(cache, "prompt-b", [0, 1, 0])
    namespace = build_namespace("tenant-a", request_a)
    clock.advance(5)

    result = cache.semantic_lookup(namespace, np.asarray([9.0, 1.0, 0.0], dtype=np.float32))

    assert result.kind == "semantic"
    assert result.entry is not None
    assert result.entry.response.body == b'{"prompt": "prompt-a"}'
    assert result.similarity is not None
    assert result.similarity == pytest.approx(9.0 / np.sqrt(82.0), abs=1e-6)
    assert result.entry.last_access == clock.now


def test_semantic_lookup_below_threshold_misses_but_reports_nearest_score() -> None:
    cache = make_cache(threshold=0.8)
    request_a = store_prompt(cache, "prompt-a", [1, 0, 0])
    namespace = build_namespace("tenant-a", request_a)

    result = cache.semantic_lookup(namespace, np.asarray([1.0, 1.0, 1.0], dtype=np.float32))

    assert result.kind == "miss"
    assert result.entry is None
    assert result.similarity == pytest.approx(1.0 / np.sqrt(3.0), abs=1e-6)


def test_semantic_hit_refreshes_lru_recency() -> None:
    clock = FrozenClock()
    cache = make_cache(clock=clock, max_entries=2)
    request_a = store_prompt(cache, "prompt-a", [1, 0, 0])
    clock.advance(1)
    request_b = store_prompt(cache, "prompt-b", [0, 1, 0])
    namespace = build_namespace("tenant-a", request_a)
    clock.advance(1)

    hit = cache.semantic_lookup(namespace, np.asarray([1.0, 0.0, 0.0], dtype=np.float32))
    assert hit.kind == "semantic"

    store_prompt(cache, "prompt-c", [0, 0, 1])
    snapshot = cache.snapshot()
    assert snapshot["entries"] == 2
    assert snapshot["evictions"] == 1
    assert cache.exact_lookup("tenant-a", request_a).kind == "exact"
    assert cache.exact_lookup("tenant-a", request_b).kind == "miss"


def test_semantic_lookup_is_isolated_by_tenant_model_system_and_context() -> None:
    cache = make_cache()
    request = store_prompt(cache, "How do I reset my password?", [1, 0, 0], system="You are a support agent.")
    query = np.asarray([0.99, 0.01, 0.0], dtype=np.float32)

    assert cache.semantic_lookup(build_namespace("tenant-a", request), query).kind == "semantic"
    assert cache.semantic_lookup(build_namespace("tenant-b", request), query).kind == "miss"

    other_model = chat_request("How do I reset my password?", model="other-model", system="You are a support agent.")
    assert cache.semantic_lookup(build_namespace("tenant-a", other_model), query).kind == "miss"

    other_system = chat_request("How do I reset my password?", system="You are a legal assistant.")
    assert cache.semantic_lookup(build_namespace("tenant-a", other_system), query).kind == "miss"

    with_context = chat_request(
        "How do I reset my password?",
        system="You are a support agent.",
        context=[
            {"role": "user", "content": "My account is locked."},
            {"role": "assistant", "content": "I can help with that."},
        ],
    )
    assert cache.semantic_lookup(build_namespace("tenant-a", with_context), query).kind == "miss"

    different_temperature = chat_request(
        "How do I reset my password?", system="You are a support agent.", temperature=0.1
    )
    assert cache.semantic_lookup(build_namespace("tenant-a", different_temperature), query).kind == "miss"


def test_zero_or_malformed_embeddings_never_hit() -> None:
    cache = make_cache()
    request = store_prompt(cache, "prompt-a", [1, 0, 0])
    namespace = build_namespace("tenant-a", request)

    assert cache.semantic_lookup(namespace, np.zeros(3, dtype=np.float32)).kind == "miss"
    with pytest.raises(ValueError, match="dimension"):
        cache.semantic_lookup(namespace, np.ones(2, dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        cache.semantic_lookup(namespace, np.asarray([np.nan, 0.0, 0.0], dtype=np.float32))


def test_ttl_expiry_removes_exact_and_semantic_entries() -> None:
    clock = FrozenClock(100.0)
    cache = make_cache(clock=clock, ttl=10.0)
    request = store_prompt(cache, "prompt-a", [1, 0, 0])
    namespace = build_namespace("tenant-a", request)

    clock.advance(9.999)
    assert cache.exact_lookup("tenant-a", request).kind == "exact"
    clock.advance(0.001)  # now == expires_at, so it is expired

    assert cache.exact_lookup("tenant-a", request).kind == "miss"
    snapshot = cache.snapshot()
    assert snapshot["entries"] == 0
    assert snapshot["namespaces"] == 0
    assert snapshot["expirations"] == 1
    assert cache.semantic_lookup(namespace, np.asarray([1, 0, 0], dtype=np.float32)).kind == "miss"


def test_hits_do_not_extend_ttl() -> None:
    clock = FrozenClock(0.0)
    cache = make_cache(clock=clock, ttl=10.0)
    request = store_prompt(cache, "prompt-a", [1, 0, 0])
    namespace = build_namespace("tenant-a", request)

    clock.advance(6.0)
    assert cache.semantic_lookup(namespace, np.asarray([1, 0, 0], dtype=np.float32)).kind == "semantic"
    clock.advance(4.0)  # now 10: still expired relative to creation time

    assert cache.exact_lookup("tenant-a", request).kind == "miss"
    assert cache.snapshot()["expirations"] == 1


def test_semantic_lookup_purges_only_expired_entries() -> None:
    clock = FrozenClock(0.0)
    cache = make_cache(clock=clock, ttl=10.0)
    request_a = store_prompt(cache, "prompt-a", [1, 0, 0])
    clock.advance(5.0)
    request_b = store_prompt(cache, "prompt-b", [0, 1, 0])
    namespace = build_namespace("tenant-a", request_a)
    clock.advance(5.0)  # A is 10s old; B is 5s old

    result = cache.semantic_lookup(namespace, np.asarray([1, 0, 0], dtype=np.float32))

    assert result.kind == "miss"
    snapshot = cache.snapshot()
    assert snapshot["entries"] == 1
    assert snapshot["expirations"] == 1
    assert cache.exact_lookup("tenant-a", request_a).kind == "miss"
    assert cache.exact_lookup("tenant-a", request_b).kind == "exact"


def test_store_replaces_same_request_without_eviction() -> None:
    cache = make_cache(max_entries=1)
    request = store_prompt(cache, "prompt-a", [1, 0, 0], body=b'{"version":1}')
    store_prompt(cache, "prompt-a", [1, 0, 0], body=b'{"version":2}')

    snapshot = cache.snapshot()
    assert snapshot["stores"] == 2
    assert snapshot["replacements"] == 1
    assert snapshot["evictions"] == 0
    assert snapshot["entries"] == 1
    hit = cache.exact_lookup("tenant-a", request)
    assert hit.kind == "exact" and hit.entry is not None
    assert hit.entry.response.body == b'{"version":2}'


def test_lru_limit_is_per_namespace() -> None:
    cache = make_cache(max_entries=1)
    request_a = store_prompt(cache, "prompt-a", [1, 0, 0], tenant="tenant-a")
    request_b = store_prompt(cache, "prompt-b", [0, 1, 0], tenant="tenant-b")

    snapshot = cache.snapshot()
    assert snapshot["entries"] == 2
    assert snapshot["namespaces"] == 2
    assert snapshot["evictions"] == 0
    assert cache.exact_lookup("tenant-a", request_a).kind == "exact"
    assert cache.exact_lookup("tenant-b", request_b).kind == "exact"


def test_store_rejects_errors_empty_and_oversized_bodies() -> None:
    cache = make_cache(max_response_bytes=8)
    request = chat_request("prompt-a")
    vector = np.asarray([1, 0, 0], dtype=np.float32)

    with pytest.raises(ValueError, match="2xx"):
        cache.store("tenant-a", request, vector, CachedResponse(body=b"error", status_code=500))
    with pytest.raises(ValueError, match="2xx"):
        cache.store("tenant-a", request, vector, CachedResponse(body=b"redirect", status_code=302))
    with pytest.raises(ValueError, match="empty"):
        cache.store("tenant-a", request, vector, CachedResponse(body=b"", status_code=200))
    with pytest.raises(ValueError, match="max_response_bytes"):
        cache.store("tenant-a", request, vector, CachedResponse(body=b"123456789", status_code=200))

    cache.store("tenant-a", request, vector, CachedResponse(body=b"ok", status_code=201))
    assert cache.exact_lookup("tenant-a", request).entry.response.status_code == 201
    assert cache.snapshot()["entries"] == 1


def test_remove_namespace_invalidates_only_that_bucket() -> None:
    cache = make_cache()
    request_a = store_prompt(cache, "prompt-a", [1, 0, 0], tenant="tenant-a")
    request_b = store_prompt(cache, "prompt-b", [1, 0, 0], tenant="tenant-b")
    namespace = build_namespace("tenant-a", request_a)

    assert cache.remove_namespace(namespace) == 1
    assert cache.semantic_lookup(namespace, np.asarray([1, 0, 0], dtype=np.float32)).kind == "miss"
    assert cache.exact_lookup("tenant-a", request_a).kind == "miss"
    assert cache.exact_lookup("tenant-b", request_b).kind == "exact"
    assert cache.remove_namespace(namespace) == 0


def test_concurrent_stores_and_lookups_keep_namespace_bounded() -> None:
    cache = make_cache(max_entries=16, threshold=0.8)
    total = 240

    def worker(worker_id: int) -> None:
        for index in range(30):
            prompt = f"worker-{worker_id}-request-{index}"
            request = chat_request(prompt)
            vector = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
            cache.store("tenant-a", request, vector, CachedResponse(body=prompt.encode("utf-8")))
            assert cache.exact_lookup("tenant-a", request).kind in {"exact", "miss"}
            cache.semantic_lookup(build_namespace("tenant-a", request), vector)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))

    snapshot = cache.snapshot()
    assert snapshot["entries"] == 16
    assert snapshot["namespaces"] == 1
    assert snapshot["stores"] == total
    assert snapshot["evictions"] == total - 16
    assert cache.snapshot()["entries"] == 16


def test_cache_validates_configuration() -> None:
    embedder = FixedEmbedder()
    with pytest.raises(ValueError):
        SemanticCache(embedder, similarity_threshold=1.1)
    with pytest.raises(ValueError):
        SemanticCache(embedder, ttl_seconds=0)
    with pytest.raises(ValueError):
        SemanticCache(embedder, max_entries_per_namespace=0)
    with pytest.raises(ValueError):
        SemanticCache(embedder, max_response_bytes=0)

