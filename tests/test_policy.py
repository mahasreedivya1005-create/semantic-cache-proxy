from __future__ import annotations

import pytest

from semcache.policy import (
    build_namespace,
    evaluate_cache_policy,
    extract_query_text,
    request_key,
    validate_tenant,
)
from tests.helpers import chat_request


@pytest.mark.parametrize("temperature", [None, 0, 0.0, 0.1, 0.2])
def test_policy_allows_deterministic_or_absent_temperature(temperature) -> None:
    payload = chat_request("How do I reset my password?")
    if temperature is not None:
        payload["temperature"] = temperature
    decision = evaluate_cache_policy(payload)
    assert decision.cacheable
    assert decision.reason == "ok"
    assert decision.query_text == "How do I reset my password?"


@pytest.mark.parametrize(
    ("temperature", "reason"),
    [
        (0.21, "non_deterministic_temperature"),
        (1.0, "non_deterministic_temperature"),
        (-0.1, "invalid_temperature"),
        ("0.0", "invalid_temperature"),
        (True, "invalid_temperature"),
        (float("nan"), "invalid_temperature"),
        (float("inf"), "invalid_temperature"),
    ],
)
def test_policy_rejects_unsafe_temperatures(temperature, reason) -> None:
    payload = chat_request("How do I reset my password?", temperature=temperature)
    decision = evaluate_cache_policy(payload)
    assert not decision.cacheable
    assert decision.bypass_reason == reason
    assert decision.query_text is None


def test_policy_top_p_is_conservative() -> None:
    deterministic = chat_request("How do I reset my password?", top_p=1.0)
    stochastic = chat_request("How do I reset my password?", top_p=0.9)
    invalid = chat_request("How do I reset my password?", top_p=0)

    assert evaluate_cache_policy(deterministic).cacheable
    assert evaluate_cache_policy(stochastic).bypass_reason == "non_deterministic_top_p"
    assert evaluate_cache_policy(invalid).bypass_reason == "invalid_top_p"


def test_policy_bypasses_stream_and_tools_and_tool_messages() -> None:
    assert evaluate_cache_policy(chat_request("hi", stream=True)).bypass_reason == "stream"
    assert evaluate_cache_policy(chat_request("hi", stream=False)).cacheable

    tools = [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}]
    assert evaluate_cache_policy(chat_request("hi", tools=tools)).bypass_reason == "tools"
    assert evaluate_cache_policy(chat_request("hi", functions=[{"name": "lookup_order"}])).bypass_reason == "tools"
    assert evaluate_cache_policy(chat_request("hi", tool_choice="auto")).bypass_reason == "tools"
    assert evaluate_cache_policy(chat_request("hi", tools=[])).cacheable

    tool_result = chat_request(
        "hi",
        context=[
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "42"},
        ],
    )
    assert evaluate_cache_policy(tool_result).bypass_reason == "tools"

    # An assistant tool_calls history without a tool message is still tool use.
    assistant_tool_call = chat_request(
        "continue",
        context=[{"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function"}]}],
    )
    assert evaluate_cache_policy(assistant_tool_call).bypass_reason == "tools"


def test_policy_bypasses_multiple_choices_and_non_text_modalities() -> None:
    assert evaluate_cache_policy(chat_request("hi", n=2)).bypass_reason == "multiple_choices"
    assert evaluate_cache_policy(chat_request("hi", n=0)).bypass_reason == "multiple_choices"
    assert evaluate_cache_policy(chat_request("hi", n=1)).cacheable
    assert evaluate_cache_policy(chat_request("hi", best_of=2)).bypass_reason == "multiple_choices"
    assert evaluate_cache_policy(chat_request("hi", modalities=["text"])).cacheable
    assert evaluate_cache_policy(chat_request("hi", modalities=["text", "audio"])).bypass_reason == "unsupported_modalities"
    assert evaluate_cache_policy(chat_request("hi", audio={"voice": "alloy", "format": "mp3"})).bypass_reason == "unsupported_modalities"

    image_prompt = [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "https://example.invalid/cat.png"}},
    ]
    assert evaluate_cache_policy(chat_request(image_prompt)).bypass_reason == "non_text_content"


def test_policy_message_shape_rules() -> None:
    assert evaluate_cache_policy({"model": "m"}).bypass_reason == "invalid_messages"
    assert evaluate_cache_policy({"model": "m", "messages": []}).bypass_reason == "invalid_messages"
    assert evaluate_cache_policy({"model": "m", "messages": [{"role": "wizard", "content": "hi"}]}).bypass_reason == "invalid_messages"
    assert evaluate_cache_policy(chat_request("hi", model="")).bypass_reason == "invalid_model"
    assert evaluate_cache_policy({"messages": [{"role": "user", "content": "hi"}]}).bypass_reason == "invalid_model"
    assert evaluate_cache_policy({"model": "m", "messages": [{"role": "assistant", "content": "hi"}]}).bypass_reason == "last_message_not_user"
    assert evaluate_cache_policy(chat_request("   ")).bypass_reason == "empty_query"
    assert evaluate_cache_policy(chat_request(None)).bypass_reason == "non_text_content"


def test_policy_extracts_text_content_parts() -> None:
    payload = chat_request(
        [{"type": "text", "text": "First line"}, {"type": "text", "text": "Second line"}]
    )
    decision = evaluate_cache_policy(payload)
    assert decision.cacheable
    assert decision.query_text == "First line\nSecond line"
    assert extract_query_text(payload) == "First line\nSecond line"
    assert extract_query_text({"messages": [{"role": "assistant", "content": "hi"}]}) is None


def test_namespace_isolates_tenant_model_prompt_context_and_options() -> None:
    base_request = chat_request("How do I reset my password?", system="You are a support agent.", temperature=0.0)
    base = build_namespace("tenant-a", base_request)

    assert build_namespace("tenant-a", chat_request("How do I reset my password?", system="You are a support agent.", temperature=0.0)) == base
    assert build_namespace("tenant-b", base_request) != base
    assert build_namespace("tenant-a", chat_request("How do I reset my password?", model="other-model", system="You are a support agent.", temperature=0.0)) != base
    assert build_namespace("tenant-a", chat_request("How do I reset my password?", system="You are a different agent.", temperature=0.0)) != base
    assert build_namespace("tenant-a", chat_request("How do I reset my password?", system=[{"role":"system","content":"You are a support agent."},{"role":"developer","content":"Be terse."}], temperature=0.0)) != base
    assert build_namespace("tenant-a", chat_request("A completely different question?", system="You are a support agent.", temperature=0.0)) == base
    assert build_namespace("tenant-a", chat_request("How do I reset my password?", system="You are a support agent.", temperature=0.1)) != base
    assert build_namespace("tenant-a", chat_request("How do I reset my password?", system="You are a support agent.", temperature=0.0, max_tokens=99)) != base
    assert build_namespace("tenant-a", chat_request("How do I reset my password?", system="You are a support agent.", temperature=0.0, unknown_provider_flag=True)) != base

    with_context = chat_request(
        "How do I reset my password?",
        system="You are a support agent.",
        temperature=0.0,
        context=[{"role": "user", "content": "My account is locked."}, {"role": "assistant", "content": "I can help."}],
    )
    assert build_namespace("tenant-a", with_context) != base

    # Non-answer metadata does not fragment the semantic namespace.
    with_metadata = chat_request("How do I reset my password?", system="You are a support agent.", temperature=0.0, user="end-user-42", metadata={"trace": "abc"})
    assert build_namespace("tenant-a", with_metadata) == base


def test_request_key_covers_full_request_and_tenant() -> None:
    first = chat_request("How do I reset my password?", system="sys", temperature=0.0)
    second = chat_request("How do I reset my password?", system="sys", temperature=0.0)
    assert request_key("tenant-a", first) == request_key("tenant-a", second)
    assert request_key("tenant-a", first) != request_key("tenant-b", first)
    assert request_key("tenant-a", first) != request_key("tenant-a", {**first, "temperature": 0.1})
    assert request_key("tenant-a", first) != request_key("tenant-a", {**first, "user": "someone"})


def test_namespace_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        build_namespace("bad tenant", chat_request("hi"))
    with pytest.raises(ValueError):
        build_namespace("tenant-a", {"model": "m", "messages": []})
    assert validate_tenant("tenant_1.prod:eu@team-2") == "tenant_1.prod:eu@team-2"

