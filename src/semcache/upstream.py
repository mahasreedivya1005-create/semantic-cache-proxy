"""Upstream chat-completion transports.

``MockUpstream`` is a deterministic async stand-in for demos and tests.
``HTTPUpstream`` forwards to any OpenAI-compatible ``/chat/completions``
endpoint using httpx.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx

from .policy import canonical_json


@dataclass(frozen=True)
class UpstreamResponse:
    status_code: int
    content: bytes
    media_type: str = "application/json"


class UpstreamTransportError(RuntimeError):
    """The upstream could not be reached or the connection failed."""


class UpstreamStream:
    """Status metadata plus a closable async byte stream from an upstream."""

    def __init__(
        self,
        *,
        status_code: int,
        media_type: str,
        chunks: AsyncIterator[bytes],
        closer: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self.status_code = status_code
        self.media_type = media_type
        self._chunks = chunks.__aiter__()
        self._closer = closer
        self._closed = False

    def __aiter__(self) -> UpstreamStream:
        return self

    async def __anext__(self) -> bytes:
        return await self._chunks.__anext__()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._closer is not None:
            await self._closer()


@runtime_checkable
class Upstream(Protocol):
    @property
    def name(self) -> str: ...

    async def complete(self, request: Mapping[str, Any]) -> UpstreamResponse: ...

    async def open_stream(self, request: Mapping[str, Any]) -> UpstreamStream: ...

    async def aclose(self) -> None: ...


def _word_count(value: Any) -> int:
    return len(str(value).split())


def _mock_text(request: Mapping[str, Any]) -> str:
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return "(empty request)"
    last = messages[-1] if isinstance(messages[-1], Mapping) else {}
    content = last.get("content", "")
    if isinstance(content, list):
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, Mapping) and isinstance(part.get("text"), str)
        ]
        content = " ".join(parts)
    return str(content)


def _mock_error(message: str) -> UpstreamResponse:
    payload = {"error": {"message": message, "type": "invalid_request_error", "param": "messages"}}
    return UpstreamResponse(
        status_code=400,
        content=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        media_type="application/json",
    )


class MockUpstream:
    """Deterministic OpenAI-shaped async upstream with an optional latency."""

    def __init__(self, *, delay_seconds: float = 0.0) -> None:
        if delay_seconds < 0:
            raise ValueError("delay_seconds must be non-negative")
        self.delay_seconds = float(delay_seconds)
        self.complete_calls = 0
        self.stream_calls = 0

    @property
    def name(self) -> str:
        return "mock"

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "delay_seconds": self.delay_seconds}

    @staticmethod
    def _validate(request: Mapping[str, Any]) -> UpstreamResponse | None:
        if not isinstance(request.get("messages"), list) or not request.get("messages"):
            return _mock_error("messages must be a non-empty list")
        if not isinstance(request.get("model"), str) or not request["model"]:
            return _mock_error("model is required")
        return None

    @staticmethod
    def _completion(request: Mapping[str, Any]) -> dict[str, Any]:
        digest = hashlib.sha256(canonical_json(dict(request)).encode("utf-8")).hexdigest()
        model = request.get("model", "mock-model")
        prompt_text = _mock_text(request)
        text = f"Mock completion from {model} for: {prompt_text}"
        prompt_tokens = max(1, sum(_word_count(m.get("content", "")) for m in request["messages"] if isinstance(m, Mapping)))
        completion_tokens = max(1, _word_count(text))
        n = request.get("n", 1)
        count = n if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= 8 else 1
        return {
            "id": f"chatcmpl-mock-{digest[:24]}",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": index,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
                for index in range(count)
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def complete(self, request: Mapping[str, Any]) -> UpstreamResponse:
        self.complete_calls += 1
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        invalid = self._validate(request)
        if invalid is not None:
            return invalid
        body = json.dumps(self._completion(request), separators=(",", ":"), sort_keys=True).encode("utf-8")
        return UpstreamResponse(status_code=200, content=body, media_type="application/json")

    def _stream_chunks(self, request: Mapping[str, Any]) -> AsyncIterator[bytes]:
        async def generator() -> AsyncIterator[bytes]:
            if self.delay_seconds:
                await asyncio.sleep(self.delay_seconds)
            invalid = self._validate(request)
            if invalid is not None:
                yield invalid.content
                return
            completion = self._completion(request)
            base = {
                "id": completion["id"],
                "object": "chat.completion.chunk",
                "created": completion["created"],
                "model": completion["model"],
            }
            text = completion["choices"][0]["message"]["content"]
            words = text.split(" ")
            step = max(1, (len(words) + 4) // 5)
            pieces = [" ".join(words[i : i + step]) for i in range(0, len(words), step)]
            for index, piece in enumerate(pieces):
                delta: dict[str, Any] = {
                    "content": piece + (" " if index < len(pieces) - 1 else "")
                }
                if index == 0:
                    delta["role"] = "assistant"
                chunk = {
                    **base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk, separators=(',', ':'), sort_keys=True)}\n\n".encode("utf-8")
            final = {
                **base,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final, separators=(',', ':'), sort_keys=True)}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

        return generator()

    async def open_stream(self, request: Mapping[str, Any]) -> UpstreamStream:
        self.stream_calls += 1
        invalid = self._validate(request)
        if invalid is not None:
            async def one_chunk() -> AsyncIterator[bytes]:
                yield invalid.content

            return UpstreamStream(
                status_code=invalid.status_code,
                media_type=invalid.media_type,
                chunks=one_chunk(),
            )
        return UpstreamStream(
            status_code=200,
            media_type="text/event-stream",
            chunks=self._stream_chunks(request),
        )

    async def aclose(self) -> None:
        return None


class HTTPUpstream:
    """OpenAI-compatible HTTP upstream using a pooled ``httpx.AsyncClient``."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        headers: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.base_url = base_url.rstrip("/")
        self._endpoint = f"{self.base_url}/chat/completions"
        self._api_key = api_key
        self._extra_headers = dict(headers or {})
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))

    @property
    def name(self) -> str:
        return "http"

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "base_url": self.base_url, "endpoint": "/chat/completions"}

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    @staticmethod
    def _media_type(response: httpx.Response, default: str = "application/json") -> str:
        return response.headers.get("content-type", default).split(";", 1)[0].strip() or default

    async def complete(self, request: Mapping[str, Any]) -> UpstreamResponse:
        try:
            response = await self._client.post(
                self._endpoint,
                json=dict(request),
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            raise UpstreamTransportError(f"upstream request failed: {exc}") from exc
        return UpstreamResponse(
            status_code=response.status_code,
            content=response.content,
            media_type=self._media_type(response),
        )

    async def open_stream(self, request: Mapping[str, Any]) -> UpstreamStream:
        http_request = self._client.build_request(
            "POST",
            self._endpoint,
            json=dict(request),
            headers=self._headers(),
        )
        try:
            response = await self._client.send(http_request, stream=True)
        except httpx.HTTPError as exc:
            raise UpstreamTransportError(f"upstream stream request failed: {exc}") from exc

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in response.aiter_bytes():
                    if chunk:
                        yield chunk
            finally:
                await response.aclose()

        return UpstreamStream(
            status_code=response.status_code,
            media_type=self._media_type(response, default="text/event-stream"),
            chunks=chunks(),
            closer=response.aclose,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


__all__ = [
    "HTTPUpstream",
    "MockUpstream",
    "Upstream",
    "UpstreamResponse",
    "UpstreamStream",
    "UpstreamTransportError",
]
