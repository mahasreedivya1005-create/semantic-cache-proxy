"""Cache eligibility policy and deterministic request namespacing."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

_TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
_SUPPORTED_ROLES = frozenset({"system", "developer", "user", "assistant"})
_TOOL_REQUEST_FIELDS = ("tools", "functions", "tool_choice", "function_call", "web_search_options")
# These fields are either handled explicitly or are observability/routing hints
# that do not change the generated answer.  Everything else is fingerprinted so
# two requests with different generation controls never share semantic entries.
_NON_SEMANTIC_OPTION_FIELDS = frozenset(
    {"messages", "model", "stream", "stream_options", "user", "store", "metadata"}
)


@dataclass(frozen=True)
class CacheDecision:
    """Result of the local eligibility check.

    A bypassed request is still forwarded to the upstream; it simply never
    reads from or writes to the cache.
    """

    bypass_reason: str | None
    query_text: str | None = None

    @property
    def cacheable(self) -> bool:
        return self.bypass_reason is None

    @property
    def reason(self) -> str:
        return self.bypass_reason or "ok"


@dataclass(frozen=True)
class Namespace:
    """Isolation boundary for semantic neighbors.

    Entries only compete with other entries sharing all four components:
    tenant, model, prior-conversation hash, and generation-options hash.
    """

    tenant: str
    model: str
    prefix_hash: str
    options_hash: str


def canonical_json(value: Any) -> str:
    """Compact, key-sorted JSON used for every hash in the cache."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def validate_tenant(tenant: str) -> str:
    if not isinstance(tenant, str) or not _TENANT_RE.match(tenant):
        raise ValueError(
            "tenant must be 1-128 characters of letters, digits, '.', '_', ':', '@', or '-'"
        )
    return tenant


def _content_to_text(content: Any) -> str | None:
    """Extract text from an OpenAI message content field.

    Returns ``None`` for non-text content so multimodal requests bypass the
    cache instead of being embedded as a misleading text-only fragment.
    """

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if not isinstance(part, Mapping):
                return None
            if part.get("type") not in ("text", "input_text"):
                return None
            text = part.get("text")
            if not isinstance(text, str):
                return None
            parts.append(text)
        return "\n".join(parts)
    return None


def extract_query_text(request: Mapping[str, Any]) -> str | None:
    """Return the final user turn as plain text, or ``None`` if unsupported."""

    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    last = messages[-1]
    if not isinstance(last, Mapping) or last.get("role") != "user":
        return None
    return _content_to_text(last.get("content"))


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def evaluate_cache_policy(
    request: Mapping[str, Any],
    *,
    max_temperature: float = 0.2,
) -> CacheDecision:
    """Decide whether a chat-completion request is safe to cache.

    Allowed by default: non-streaming, tool-free text chat requests whose
    ``temperature`` is absent/null or in ``[0, max_temperature]`` (default
    0.2), with a single choice.  Requests with sampling controls that make the
    output non-repeatable, tool/function calling, streaming, or non-text user
    content bypass both cache read and cache write.
    """

    if not isinstance(request, Mapping):
        return CacheDecision("invalid_request")
    if bool(request.get("stream", False)):
        return CacheDecision("stream")

    for field in _TOOL_REQUEST_FIELDS:
        value = request.get(field)
        if value is not None and value is not False and value != [] and value != {}:
            return CacheDecision("tools")

    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return CacheDecision("invalid_messages")
    for message in messages:
        if not isinstance(message, Mapping):
            return CacheDecision("invalid_messages")
        role = message.get("role")
        if role in ("tool", "function"):
            return CacheDecision("tools")
        if role not in _SUPPORTED_ROLES:
            return CacheDecision("invalid_messages")
        if message.get("tool_calls") or message.get("function_call"):
            return CacheDecision("tools")

    n = request.get("n")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n != 1):
        return CacheDecision("multiple_choices")
    best_of = request.get("best_of")
    if best_of is not None and (
        isinstance(best_of, bool) or not isinstance(best_of, int) or best_of != 1
    ):
        return CacheDecision("multiple_choices")

    modalities = request.get("modalities")
    if modalities is not None and modalities != ["text"]:
        return CacheDecision("unsupported_modalities")
    if request.get("audio") is not None:
        return CacheDecision("unsupported_modalities")
    if request.get("prediction") is not None:
        return CacheDecision("unsupported_option")

    temperature = request.get("temperature")
    if temperature is not None:
        parsed_temperature = _number(temperature)
        if parsed_temperature is None or parsed_temperature < 0.0:
            return CacheDecision("invalid_temperature")
        if parsed_temperature > max_temperature:
            return CacheDecision("non_deterministic_temperature")

    # temperature <= 0.2 is only repeatable enough when nucleus sampling is not
    # narrowing the distribution.  top_p=1 or absent is accepted.
    top_p = request.get("top_p")
    if top_p is not None:
        parsed_top_p = _number(top_p)
        if parsed_top_p is None or not (0.0 < parsed_top_p <= 1.0):
            return CacheDecision("invalid_top_p")
        if parsed_top_p < 1.0 - 1e-9:
            return CacheDecision("non_deterministic_top_p")

    model = request.get("model")
    if not isinstance(model, str) or not model.strip():
        return CacheDecision("invalid_model")

    last = messages[-1]
    if not isinstance(last, Mapping) or last.get("role") != "user":
        return CacheDecision("last_message_not_user")
    query_text = _content_to_text(last.get("content"))
    if query_text is None:
        return CacheDecision("non_text_content")
    if not query_text.strip():
        return CacheDecision("empty_query")

    return CacheDecision(None, query_text)


def build_namespace(tenant: str, request: Mapping[str, Any]) -> Namespace:
    """Build the semantic isolation namespace for an already policy-checked request.

    ``prefix_hash`` hashes every message before the final user turn, including
    all system/developer instructions.  Single-turn requests therefore isolate
    by their system prompt; multi-turn requests additionally isolate by their
    prior user/assistant turns.  ``options_hash`` covers the remaining
    response-shaping fields (max_tokens, top_p, stop, response_format, seed,
    penalties, and any provider-specific fields) so unrelated generation
    settings never share an answer.
    """

    validate_tenant(tenant)
    messages = request["messages"]
    model = request["model"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("request must contain a non-empty messages list")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("request must contain a non-empty model string")

    prefix_payload = {"v": 1, "context": messages[:-1]}
    prefix_hash = hashlib.sha256(canonical_json(prefix_payload).encode("utf-8")).hexdigest()

    options = {
        key: value
        for key, value in request.items()
        if key not in _NON_SEMANTIC_OPTION_FIELDS
    }
    options_hash = hashlib.sha256(canonical_json(options).encode("utf-8")).hexdigest()
    return Namespace(
        tenant=tenant,
        model=model,
        prefix_hash=prefix_hash,
        options_hash=options_hash,
    )


def request_key(tenant: str, request: Mapping[str, Any]) -> str:
    """Exact-match key over the full canonical request and tenant."""

    validate_tenant(tenant)
    payload = {"v": 1, "tenant": tenant, "request": request}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


__all__ = [
    "CacheDecision",
    "Namespace",
    "build_namespace",
    "canonical_json",
    "evaluate_cache_policy",
    "extract_query_text",
    "request_key",
    "validate_tenant",
]

