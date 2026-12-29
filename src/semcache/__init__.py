"""Semantic cache and OpenAI-compatible proxy for deterministic chat completions."""

from .cache import CacheEntry, CachedResponse, LookupResult, Namespace, SemanticCache
from .embedders import Embedder, HashingEmbedder, OnnxMiniLMEmbedder
from .policy import CacheDecision, build_namespace, evaluate_cache_policy, request_key
from .settings import Settings
from .upstream import (
    HTTPUpstream,
    MockUpstream,
    Upstream,
    UpstreamResponse,
    UpstreamStream,
    UpstreamTransportError,
)

__all__ = [
    "CacheEntry",
    "CacheDecision",
    "CachedResponse",
    "Embedder",
    "HTTPUpstream",
    "HashingEmbedder",
    "LookupResult",
    "MockUpstream",
    "Namespace",
    "OnnxMiniLMEmbedder",
    "SemanticCache",
    "Settings",
    "Upstream",
    "UpstreamResponse",
    "UpstreamStream",
    "UpstreamTransportError",
    "build_namespace",
    "evaluate_cache_policy",
    "request_key",
]

__version__ = "0.1.0"
