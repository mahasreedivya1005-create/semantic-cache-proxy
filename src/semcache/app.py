"""FastAPI application: OpenAI-compatible proxy endpoints and cache observability."""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from . import __version__
from .cache import CachedResponse, LookupResult, SemanticCache
from .metrics import Metrics
from .policy import evaluate_cache_policy, validate_tenant
from .policy import build_namespace
from .settings import Settings
from .upstream import UpstreamResponse, UpstreamStream, UpstreamTransportError

logger = logging.getLogger("semcache")


def _cache_headers(
    outcome: str,
    *,
    similarity: float | None = None,
    reason: str | None = None,
) -> dict[str, str]:
    headers = {"X-Semcache": outcome}
    if similarity is not None:
        headers["X-Semcache-Similarity"] = f"{similarity:.4f}"
    if reason is not None:
        headers["X-Semcache-Reason"] = reason
    return headers


def _error_response(
    status_code: int,
    message: str,
    error_type: str,
    *,
    headers: dict[str, str],
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type}},
        headers=headers,
    )


def create_app(settings: Settings, *, cache: SemanticCache | None = None) -> FastAPI:
    """Build the proxy app around an explicit :class:`Settings` instance.

    Supplying ``cache`` is useful for tests and benchmarks that pre-warm the
    index.  Otherwise a fresh cache is built from the settings.
    """

    if not isinstance(settings, Settings):
        raise TypeError("settings must be a semcache.settings.Settings instance")
    semantic_cache = cache if cache is not None else settings.build_cache()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            try:
                await settings.upstream.aclose()
            except Exception:  # pragma: no cover - defensive shutdown logging
                logger.exception("error while closing upstream")

    app = FastAPI(
        title="semantic-cache-proxy",
        version=__version__,
        description=(
            "OpenAI-compatible chat completions proxy with an exact-match fast path "
            "and tenant-isolated semantic cache."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.cache = semantic_cache
    app.state.metrics = metrics

    def _entry_response(result: LookupResult) -> Response:
        assert result.entry is not None
        headers = _cache_headers(
            result.kind,
            similarity=result.similarity if result.kind == "semantic" else None,
        )
        stored = result.entry.response
        return Response(
            content=stored.body,
            status_code=stored.status_code,
            media_type=stored.media_type,
            headers=headers,
        )

    async def _forward_bypass(payload: dict[str, Any], reason: str) -> Response:
        headers = _cache_headers("bypass", reason=reason)
        if bool(payload.get("stream", False)):
            try:
                upstream_stream: UpstreamStream = await settings.upstream.open_stream(payload)
            except UpstreamTransportError as exc:
                logger.warning("upstream stream transport error: %s", exc)
                metrics.record_outcome("error")
                metrics.record_error("transport")
                return _error_response(
                    502,
                    "Upstream request failed",
                    "upstream_error",
                    headers=_cache_headers("error", reason="upstream_transport"),
                )

            async def body() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream_stream:
                        yield chunk
                finally:
                    await upstream_stream.aclose()

            metrics.record_outcome("bypass")
            metrics.record_bypass(reason)
            return StreamingResponse(
                body(),
                status_code=upstream_stream.status_code,
                media_type=upstream_stream.media_type,
                headers=headers,
                background=BackgroundTask(upstream_stream.aclose),
            )

        try:
            upstream_response: UpstreamResponse = await settings.upstream.complete(payload)
        except UpstreamTransportError as exc:
            logger.warning("upstream transport error: %s", exc)
            metrics.record_outcome("error")
            metrics.record_error("transport")
            return _error_response(
                502,
                "Upstream request failed",
                "upstream_error",
                headers=_cache_headers("error", reason="upstream_transport"),
            )

        metrics.record_outcome("bypass")
        metrics.record_bypass(reason)
        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            media_type=upstream_response.media_type,
            headers=headers,
        )

    async def _forward_after_cache_error(payload: dict[str, Any]) -> Response:
        """Fail open when embedding or cache internals raise."""

        headers = _cache_headers("error", reason="cache_error")
        try:
            upstream_response = await settings.upstream.complete(payload)
        except UpstreamTransportError as exc:
            logger.warning("upstream transport error after cache failure: %s", exc)
            metrics.record_error("transport")
            return _error_response(
                502,
                "Upstream request failed",
                "upstream_error",
                headers=_cache_headers("error", reason="upstream_transport"),
            )
        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            media_type=upstream_response.media_type,
            headers=headers,
        )

    async def _handle_cacheable(
        payload: dict[str, Any],
        tenant: str,
        query_text: str,
    ) -> Response:
        started = time.perf_counter()
        try:
            # Fast path: no tokenization, model call, or vector math.
            exact = semantic_cache.exact_lookup(tenant, payload)
            if exact.kind == "exact":
                metrics.observe_lookup(time.perf_counter() - started)
                metrics.record_outcome("exact")
                return _entry_response(exact)

            namespace = build_namespace(tenant, payload)
            embedded = await run_in_threadpool(semantic_cache.embedder.embed, [query_text])
            embedding_array = np.asarray(embedded, dtype=np.float32)
            if embedding_array.ndim != 2 or embedding_array.shape != (1, semantic_cache.dimension):
                raise ValueError(
                    "embedder returned shape "
                    f"{embedding_array.shape}, expected (1, {semantic_cache.dimension})"
                )
            vector = embedding_array[0]
            semantic = semantic_cache.semantic_lookup(namespace, vector)
            metrics.observe_lookup(time.perf_counter() - started)
        except Exception as exc:
            logger.exception("cache lookup failed; forwarding without cache: %s", exc)
            metrics.record_outcome("error")
            metrics.record_error("cache")
            return await _forward_after_cache_error(payload)

        if semantic.kind == "semantic":
            metrics.record_outcome("semantic")
            return _entry_response(semantic)

        try:
            upstream_response = await settings.upstream.complete(payload)
        except UpstreamTransportError as exc:
            logger.warning("upstream transport error: %s", exc)
            metrics.record_outcome("error")
            metrics.record_error("transport")
            return _error_response(
                502,
                "Upstream request failed",
                "upstream_error",
                headers=_cache_headers("error", reason="upstream_transport"),
            )

        if not (200 <= upstream_response.status_code < 300):
            metrics.record_outcome("error")
            metrics.record_error("upstream_status")
            return Response(
                content=upstream_response.content,
                status_code=upstream_response.status_code,
                media_type=upstream_response.media_type,
                headers=_cache_headers("error", reason=f"upstream_status_{upstream_response.status_code}"),
            )

        metrics.record_outcome("miss")
        store_reason = "stored"
        if not upstream_response.content:
            metrics.record_store_skip("empty_response")
            store_reason = "not_stored_empty"
        elif len(upstream_response.content) > semantic_cache.max_response_bytes:
            metrics.record_store_skip("too_large")
            store_reason = "not_stored_too_large"
        else:
            try:
                semantic_cache.store(
                    tenant,
                    payload,
                    vector,
                    CachedResponse(
                        body=upstream_response.content,
                        status_code=upstream_response.status_code,
                        media_type=upstream_response.media_type,
                    ),
                )
            except Exception as exc:
                logger.exception("failed to store response in cache: %s", exc)
                metrics.record_store_skip("cache_error")
                store_reason = "not_stored_cache_error"

        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            media_type=upstream_response.media_type,
            headers=_cache_headers("miss", reason=store_reason),
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            metrics.record_outcome("bypass")
            metrics.record_bypass("invalid_json")
            return _error_response(
                400,
                "Request body must be valid JSON",
                "invalid_request_error",
                headers=_cache_headers("bypass", reason="invalid_json"),
            )
        if not isinstance(payload, dict):
            metrics.record_outcome("bypass")
            metrics.record_bypass("invalid_request")
            return _error_response(
                400,
                "Request body must be a JSON object",
                "invalid_request_error",
                headers=_cache_headers("bypass", reason="invalid_request"),
            )

        raw_tenant = request.headers.get(settings.tenant_header)
        tenant = raw_tenant.strip() if raw_tenant and raw_tenant.strip() else settings.default_tenant
        try:
            tenant = validate_tenant(tenant)
        except ValueError:
            metrics.record_outcome("bypass")
            metrics.record_bypass("invalid_tenant")
            return _error_response(
                400,
                f"Invalid {settings.tenant_header} value",
                "invalid_request_error",
                headers=_cache_headers("bypass", reason="invalid_tenant"),
            )

        decision = evaluate_cache_policy(payload, max_temperature=settings.max_temperature)
        if not decision.cacheable or decision.query_text is None:
            return await _forward_bypass(payload, decision.reason)
        return await _handle_cacheable(payload, tenant, decision.query_text)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/stats")
    async def stats() -> JSONResponse:
        upstream_info: dict[str, Any]
        info_method = getattr(settings.upstream, "info", None)
        if callable(info_method):
            upstream_info = dict(info_method())
        else:
            upstream_info = {"name": settings.upstream.name}
        return JSONResponse(
            {
                "version": __version__,
                "config": settings.public_config(),
                "embedder": semantic_cache.embedder.info(),
                "upstream": upstream_info,
                "cache": semantic_cache.snapshot(),
                "traffic": metrics.snapshot(),
            }
        )

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        text = metrics.prometheus(
            cache=semantic_cache.snapshot(),
            version=__version__,
            embedder=semantic_cache.embedder.name,
            upstream=settings.upstream.name,
        )
        return Response(
            content=text,
            headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"},
        )

    return app


__all__ = ["create_app"]

