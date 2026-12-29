from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from semcache.upstream import HTTPUpstream, MockUpstream, UpstreamTransportError
from tests.helpers import chat_request


def test_mock_upstream_is_deterministic_and_openai_shaped() -> None:
    async def scenario():
        upstream = MockUpstream()
        request = chat_request("How do I reset my password?")
        first = await upstream.complete(request)
        second = await upstream.complete(request)
        other = await upstream.complete(chat_request("Tell me a joke."))
        return upstream, request, first, second, other

    upstream, request, first, second, other = asyncio.run(scenario())

    assert upstream.complete_calls == 3
    assert first.status_code == 200
    assert first.media_type == "application/json"
    assert first.content == second.content
    assert first.content != other.content

    body = json.loads(first.content)
    assert body["object"] == "chat.completion"
    assert body["model"] == request["model"]
    assert body["id"].startswith("chatcmpl-mock-")
    assert body["created"] == 0
    assert "How do I reset my password?" in body["choices"][0]["message"]["content"]
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]


def test_mock_upstream_honors_configured_delay() -> None:
    async def scenario():
        upstream = MockUpstream(delay_seconds=0.05)
        started = time.perf_counter()
        response = await upstream.complete(chat_request("hello"))
        return response, time.perf_counter() - started

    response, elapsed = asyncio.run(scenario())
    assert response.status_code == 200
    assert elapsed >= 0.04


def test_mock_upstream_rejects_invalid_shape() -> None:
    async def scenario():
        upstream = MockUpstream()
        return await upstream.complete({"model": "m"})

    response = asyncio.run(scenario())
    assert response.status_code == 400
    assert json.loads(response.content)["error"]["type"] == "invalid_request_error"


def test_mock_upstream_streams_openai_sse_chunks() -> None:
    async def scenario():
        upstream = MockUpstream()
        request = chat_request("Stream this deterministic answer back to me.")
        complete = await upstream.complete(request)
        stream = await upstream.open_stream(request)
        chunks = [chunk async for chunk in stream]
        await stream.aclose()
        return upstream, complete, stream, chunks

    upstream, complete, stream, chunks = asyncio.run(scenario())

    assert upstream.stream_calls == 1
    assert stream.status_code == 200
    assert stream.media_type == "text/event-stream"
    text = b"".join(chunks).decode("utf-8")
    events = [line[len("data: ") :] for line in text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    data = [json.loads(event) for event in events[:-1]]
    assert all(item["object"] == "chat.completion.chunk" for item in data)
    assert data[0]["choices"][0]["delta"]["role"] == "assistant"
    assert sum("role" in item["choices"][0]["delta"] for item in data) == 1
    assert data[-1]["choices"][0]["finish_reason"] == "stop"
    content = "".join(item["choices"][0]["delta"].get("content", "") for item in data)
    assert content == json.loads(complete.content)["choices"][0]["message"]["content"]


def test_mock_stream_invalid_shape_returns_json_error() -> None:
    async def scenario():
        stream = await MockUpstream().open_stream({"model": "m", "messages": []})
        chunks = [chunk async for chunk in stream]
        return stream, chunks

    stream, chunks = asyncio.run(scenario())
    assert stream.status_code == 400
    assert stream.media_type == "application/json"
    assert json.loads(b"".join(chunks))["error"]["type"] == "invalid_request_error"


def test_http_upstream_posts_openai_payload_with_auth_and_maps_response() -> None:
    async def scenario():
        seen: dict[str, object] = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("authorization")
            seen["content_type"] = request.headers.get("content-type")
            seen["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                content=b'{"id":"from-upstream","choices":[]}',
                headers={"content-type": "application/json; charset=utf-8"},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            upstream = HTTPUpstream("https://upstream.test/v1/", api_key="secret-key", client=client)
            payload = chat_request("hello")
            response = await upstream.complete(payload)
            info = upstream.info()
            await upstream.aclose()
            return response, seen, info

    response, seen, info = asyncio.run(scenario())
    assert response.status_code == 200
    assert response.media_type == "application/json"
    assert json.loads(response.content)["id"] == "from-upstream"
    assert seen["url"] == "https://upstream.test/v1/chat/completions"
    assert seen["auth"] == "Bearer secret-key"
    assert seen["content_type"] == "application/json"
    assert seen["body"] == chat_request("hello")
    assert info["base_url"] == "https://upstream.test/v1"


def test_http_upstream_returns_non_2xx_without_raising() -> None:
    async def scenario():
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                content=b'{"error":{"message":"rate limited"}}',
                headers={"content-type": "application/json"},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            upstream = HTTPUpstream("https://upstream.test/v1", client=client)
            return await upstream.complete(chat_request("hello"))

    response = asyncio.run(scenario())
    assert response.status_code == 429
    assert response.media_type == "application/json"
    assert b"rate limited" in response.content


def test_http_upstream_wraps_transport_errors() -> None:
    async def scenario():
        async def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            upstream = HTTPUpstream("https://upstream.test/v1", client=client)
            with pytest.raises(UpstreamTransportError, match="upstream request failed"):
                await upstream.complete(chat_request("hello"))
            with pytest.raises(UpstreamTransportError, match="stream request failed"):
                await upstream.open_stream(chat_request("hello", stream=True))

    asyncio.run(scenario())


def test_http_upstream_streams_bytes_and_closes() -> None:
    async def scenario():
        stream_body = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=stream_body,
                headers={"content-type": "text/event-stream; charset=utf-8"},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            upstream = HTTPUpstream("https://upstream.test/v1", client=client)
            stream = await upstream.open_stream(chat_request("hello", stream=True))
            media_type = stream.media_type
            status_code = stream.status_code
            chunks = [chunk async for chunk in stream]
            await stream.aclose()
            await stream.aclose()  # idempotent
            return status_code, media_type, chunks, stream_body

    status_code, media_type, chunks, stream_body = asyncio.run(scenario())
    assert status_code == 200
    assert media_type == "text/event-stream"
    assert b"".join(chunks) == stream_body


def test_http_upstream_validates_construction() -> None:
    with pytest.raises(ValueError):
        HTTPUpstream("")
    with pytest.raises(ValueError):
        HTTPUpstream("https://upstream.test/v1", timeout_seconds=0)

