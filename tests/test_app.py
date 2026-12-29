from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from semcache.app import create_app
from semcache.cache import SemanticCache
from semcache.embedders import HashingEmbedder
from semcache.settings import Settings
from semcache.upstream import MockUpstream, UpstreamResponse, UpstreamTransportError
from tests.helpers import chat_request

URL = "/v1/chat/completions"


class FixedClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class ScriptedUpstream:
    name = "scripted"

    def __init__(self, responses: list[tuple[int, bytes]]) -> None:
        self.responses = responses
        self.complete_calls = 0
        self.stream_calls = 0

    async def complete(self, request):
        self.complete_calls += 1
        status, body = self.responses[min(self.complete_calls - 1, len(self.responses) - 1)]
        return UpstreamResponse(status_code=status, content=body, media_type="application/json")

    async def open_stream(self, request):
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


class FailingUpstream:
    name = "failing"

    async def complete(self, request):
        raise UpstreamTransportError("connection refused")

    async def open_stream(self, request):
        raise UpstreamTransportError("connection refused")

    async def aclose(self) -> None:
        return None


class BrokenEmbedder:
    name = "broken"
    dimension = 3

    def embed(self, texts):
        raise RuntimeError("embedding backend unavailable")

    def info(self):
        return {"name": self.name, "dimension": self.dimension}


def make_test_app(
    *,
    upstream=None,
    embedder=None,
    cache=None,
    **overrides,
):
    embedder = embedder or HashingEmbedder()
    upstream = upstream or MockUpstream()
    settings_kwargs = {
        "embedder": embedder,
        "upstream": upstream,
        "similarity_threshold": 0.65,
        "ttl_seconds": 60.0,
        "max_entries_per_namespace": 16,
    }
    settings_kwargs.update(overrides)
    settings = Settings(**settings_kwargs)
    app = create_app(settings, cache=cache)
    return app, upstream, settings


def test_exact_semantic_miss_flow_stats_and_metrics() -> None:
    app, upstream, _ = make_test_app()
    canonical = chat_request("How do I reset my password?")

    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        first = client.post(URL, json=canonical)
        assert first.status_code == 200
        assert first.headers["x-semcache"] == "miss"
        assert first.headers["x-semcache-reason"] == "stored"
        assert upstream.complete_calls == 1
        assert "How do I reset my password?" in first.json()["choices"][0]["message"]["content"]

        second = client.post(URL, json=canonical)
        assert second.status_code == 200
        assert second.headers["x-semcache"] == "exact"
        assert "x-semcache-similarity" not in second.headers
        assert second.content == first.content
        assert upstream.complete_calls == 1

        third = client.post(URL, json=chat_request("Reset my password"))
        assert third.status_code == 200
        assert third.headers["x-semcache"] == "semantic"
        assert "x-semcache-similarity" in third.headers
        similarity = float(third.headers["x-semcache-similarity"])
        assert 0.65 <= similarity < 1.0
        assert third.content == first.content
        assert upstream.complete_calls == 1

        stats = client.get("/stats")
        assert stats.status_code == 200
        data = stats.json()
        assert data["version"] == "0.1.0"
        assert data["embedder"]["name"] == "hashing"
        assert data["upstream"]["name"] == "mock"
        assert data["config"]["similarity_threshold"] == 0.65
        assert data["cache"]["entries"] == 1
        assert data["cache"]["namespaces"] == 1
        assert data["cache"]["stores"] == 1
        assert data["traffic"]["requests"] == {
            "exact": 1,
            "semantic": 1,
            "miss": 1,
            "bypass": 0,
            "error": 0,
        }
        assert data["traffic"]["lookup_duration_seconds"]["count"] == 3
        assert data["traffic"]["lookup_duration_seconds"]["avg"] >= 0

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert metrics.headers["content-type"].startswith("text/plain; version=0.0.4")
        text = metrics.text
        assert 'semcache_requests_total{outcome="exact"} 1' in text
        assert 'semcache_requests_total{outcome="semantic"} 1' in text
        assert 'semcache_requests_total{outcome="miss"} 1' in text
        assert 'semcache_requests_total{outcome="bypass"} 0' in text
        assert 'semcache_requests_total{outcome="error"} 0' in text
        assert "semcache_cache_entries 1" in text
        assert "semcache_cache_namespaces 1" in text
        assert "semcache_lookup_duration_seconds_count 3" in text
        assert '# TYPE semcache_lookup_duration_seconds histogram' in text
        assert 'semcache_info{version="0.1.0",embedder="hashing",upstream="mock"} 1' in text
        assert text.endswith("\n")


def test_tenant_isolation_end_to_end() -> None:
    app, upstream, _ = make_test_app()
    canonical = chat_request("How do I reset my password?")
    paraphrase = chat_request("Reset my password")
    acme = {"X-Tenant-Id": "acme"}
    globex = {"X-Tenant-Id": "globex"}

    with TestClient(app) as client:
        assert client.post(URL, json=canonical, headers=acme).headers["x-semcache"] == "miss"
        # Same wording in another tenant must miss both exact and semantic lookup.
        response = client.post(URL, json=canonical, headers=globex)
        assert response.headers["x-semcache"] == "miss"
        assert upstream.complete_calls == 2

        assert client.post(URL, json=paraphrase, headers=globex).headers["x-semcache"] == "semantic"
        assert client.post(URL, json=paraphrase, headers=acme).headers["x-semcache"] == "semantic"
        assert upstream.complete_calls == 2

        # No tenant header uses the separate "default" tenant, never an earlier one.
        response = client.post(URL, json=paraphrase)
        assert response.headers["x-semcache"] == "miss"
        assert upstream.complete_calls == 3

        stats = client.get("/stats").json()
        assert stats["cache"]["namespaces"] == 3
        # Canonical requests in acme/globex and the default-tenant paraphrase
        # were stored; semantic hits on the acme/globex paraphrases do not add entries.
        assert stats["cache"]["entries"] == 3
        assert stats["traffic"]["requests"]["semantic"] == 2
        assert stats["traffic"]["requests"]["miss"] == 3


def test_system_prompt_prefix_isolation_end_to_end() -> None:
    app, upstream, _ = make_test_app()
    finance = chat_request("How do I reset my password?", system="You are a finance assistant.")
    legal = chat_request("How do I reset my password?", system="You are a legal assistant.")
    finance_paraphrase = chat_request("Reset my password", system="You are a finance assistant.")

    with TestClient(app) as client:
        assert client.post(URL, json=finance).headers["x-semcache"] == "miss"
        other = client.post(URL, json=legal)
        assert other.headers["x-semcache"] == "miss"
        assert upstream.complete_calls == 2

        paraphrase = client.post(URL, json=finance_paraphrase)
        assert paraphrase.headers["x-semcache"] == "semantic"
        assert upstream.complete_calls == 2
        stats = client.get("/stats").json()
        assert stats["cache"]["namespaces"] == 2


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (chat_request("hi", temperature=0.5), "non_deterministic_temperature"),
        (chat_request("hi", top_p=0.9), "non_deterministic_top_p"),
        (
            chat_request(
                "hi",
                tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
            ),
            "tools",
        ),
        (chat_request("hi", n=2), "multiple_choices"),
    ],
)
def test_nonrepeatable_requests_bypass_without_caching(payload, reason) -> None:
    app, upstream, _ = make_test_app()

    with TestClient(app) as client:
        for _ in range(2):
            response = client.post(URL, json=payload)
            assert response.status_code == 200
            assert response.headers["x-semcache"] == "bypass"
            assert response.headers["x-semcache-reason"] == reason
        assert upstream.complete_calls == 2
        stats = client.get("/stats").json()
        assert stats["cache"]["entries"] == 0
        assert stats["traffic"]["requests"]["bypass"] == 2
        assert stats["traffic"]["bypass_reasons"] == {reason: 2}


def test_streaming_request_bypasses_and_passes_through_sse() -> None:
    app, upstream, _ = make_test_app()
    payload = chat_request("Stream this please.", stream=True)

    with TestClient(app) as client:
        for _ in range(2):
            response = client.post(URL, json=payload)
            assert response.status_code == 200
            assert response.headers["x-semcache"] == "bypass"
            assert response.headers["x-semcache-reason"] == "stream"
            assert response.headers["content-type"].startswith("text/event-stream")
            assert "data: [DONE]" in response.text
            assert '"chat.completion.chunk"' in response.text

        assert upstream.stream_calls == 2
        assert upstream.complete_calls == 0
        stats = client.get("/stats").json()
        assert stats["cache"]["entries"] == 0
        assert stats["traffic"]["requests"]["bypass"] == 2
        metrics = client.get("/metrics").text
        assert 'semcache_bypasses_total{reason="stream"} 2' in metrics


def test_upstream_http_error_is_not_cached_and_returns_error_header() -> None:
    upstream = ScriptedUpstream(
        [
            (500, b'{"error":{"message":"upstream exploded"}}'),
            (200, b'{"id":"ok-1","choices":[{"message":{"content":"hi"}}]}'),
        ]
    )
    app, _, _ = make_test_app(upstream=upstream)
    payload = chat_request("How do I reset my password?")

    with TestClient(app) as client:
        first = client.post(URL, json=payload)
        assert first.status_code == 500
        assert first.headers["x-semcache"] == "error"
        assert first.headers["x-semcache-reason"] == "upstream_status_500"
        assert b"upstream exploded" in first.content

        second = client.post(URL, json=payload)
        assert second.status_code == 200
        assert second.headers["x-semcache"] == "miss"
        assert second.headers["x-semcache-reason"] == "stored"
        assert upstream.complete_calls == 2

        third = client.post(URL, json=payload)
        assert third.status_code == 200
        assert third.headers["x-semcache"] == "exact"
        assert upstream.complete_calls == 2
        assert third.json()["id"] == "ok-1"

        stats = client.get("/stats").json()
        assert stats["cache"]["entries"] == 1
        assert stats["traffic"]["requests"]["error"] == 1
        assert stats["traffic"]["requests"]["miss"] == 1
        assert stats["traffic"]["requests"]["exact"] == 1
        assert stats["traffic"]["error_types"] == {"upstream_status": 1}
        metrics = client.get("/metrics").text
        assert 'semcache_errors_total{type="upstream_status"} 1' in metrics


def test_oversized_response_is_served_but_never_cached() -> None:
    body = b'{"payload":"' + (b"x" * 64) + b'"}'
    upstream = ScriptedUpstream([(200, body)])
    app, _, _ = make_test_app(upstream=upstream, max_response_bytes=32)
    payload = chat_request("How do I reset my password?")

    with TestClient(app) as client:
        for _ in range(2):
            response = client.post(URL, json=payload)
            assert response.status_code == 200
            assert response.content == body
            assert response.headers["x-semcache"] == "miss"
            assert response.headers["x-semcache-reason"] == "not_stored_too_large"
        assert upstream.complete_calls == 2
        stats = client.get("/stats").json()
        assert stats["cache"]["entries"] == 0
        assert stats["traffic"]["store_skips"] == {"too_large": 2}
        assert 'semcache_store_skips_total{reason="too_large"} 2' in client.get("/metrics").text


def test_upstream_transport_error_returns_502_and_is_not_cached() -> None:
    app, _, _ = make_test_app(upstream=FailingUpstream())

    with TestClient(app) as client:
        response = client.post(URL, json=chat_request("hello"))
        assert response.status_code == 502
        assert response.headers["x-semcache"] == "error"
        assert response.headers["x-semcache-reason"] == "upstream_transport"
        assert response.json()["error"]["type"] == "upstream_error"

        stats = client.get("/stats").json()
        assert stats["cache"]["entries"] == 0
        assert stats["traffic"]["requests"]["error"] == 1
        assert stats["traffic"]["error_types"] == {"transport": 1}
        assert 'semcache_errors_total{type="transport"} 1' in client.get("/metrics").text


def test_cache_failure_fails_open_with_error_header() -> None:
    app, upstream, _ = make_test_app(embedder=BrokenEmbedder())
    payload = chat_request("hello")

    with TestClient(app) as client:
        response = client.post(URL, json=payload)
        assert response.status_code == 200
        assert response.headers["x-semcache"] == "error"
        assert response.headers["x-semcache-reason"] == "cache_error"
        assert "Mock completion" in response.json()["choices"][0]["message"]["content"]
        assert upstream.complete_calls == 1

        stats = client.get("/stats").json()
        assert stats["cache"]["entries"] == 0
        assert stats["traffic"]["requests"]["error"] == 1
        assert stats["traffic"]["error_types"] == {"cache": 1}


def test_ttl_expiry_through_api_with_injected_cache() -> None:
    clock = FixedClock(100.0)
    embedder = HashingEmbedder()
    cache = SemanticCache(embedder, similarity_threshold=0.65, ttl_seconds=10.0, clock=clock)
    app, upstream, _ = make_test_app(embedder=embedder, cache=cache)
    payload = chat_request("How do I reset my password?")

    with TestClient(app) as client:
        assert client.post(URL, json=payload).headers["x-semcache"] == "miss"
        clock.advance(11.0)
        assert client.post(URL, json=payload).headers["x-semcache"] == "miss"
        assert client.post(URL, json=payload).headers["x-semcache"] == "exact"
        assert upstream.complete_calls == 2
        stats = client.get("/stats").json()
        assert stats["cache"]["entries"] == 1
        assert stats["cache"]["expirations"] == 1
        assert stats["traffic"]["requests"] == {
            "exact": 1,
            "semantic": 0,
            "miss": 2,
            "bypass": 0,
            "error": 0,
        }


def test_malformed_body_list_body_and_invalid_tenant_bypass() -> None:
    app, upstream, _ = make_test_app()

    with TestClient(app) as client:
        malformed = client.post(URL, content=b"{not-json", headers={"content-type": "application/json"})
        assert malformed.status_code == 400
        assert malformed.headers["x-semcache"] == "bypass"
        assert malformed.headers["x-semcache-reason"] == "invalid_json"

        not_object = client.post(URL, json=[1, 2, 3])
        assert not_object.status_code == 400
        assert not_object.headers["x-semcache-reason"] == "invalid_request"

        bad_tenant = client.post(
            URL,
            json=chat_request("hello"),
            headers={"X-Tenant-Id": "not a valid tenant!"},
        )
        assert bad_tenant.status_code == 400
        assert bad_tenant.headers["x-semcache-reason"] == "invalid_tenant"
        assert upstream.complete_calls == 0

        stats = client.get("/stats").json()
        assert stats["traffic"]["requests"]["bypass"] == 3
        assert stats["traffic"]["bypass_reasons"] == {
            "invalid_json": 1,
            "invalid_request": 1,
            "invalid_tenant": 1,
        }
        assert stats["cache"]["entries"] == 0
