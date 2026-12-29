"""Runtime configuration for the proxy and cache."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .cache import SemanticCache
from .embedders import Embedder
from .policy import validate_tenant
from .upstream import Upstream

DEFAULT_SIMILARITY_THRESHOLD = 0.80
DEFAULT_TTL_SECONDS = 3600.0
DEFAULT_MAX_ENTRIES_PER_NAMESPACE = 256
DEFAULT_MAX_RESPONSE_BYTES = 1_048_576
DEFAULT_MAX_TEMPERATURE = 0.2
DEFAULT_TENANT_HEADER = "X-Tenant-Id"
DEFAULT_TENANT = "default"


@dataclass
class Settings:
    embedder: Embedder
    upstream: Upstream
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    ttl_seconds: float = DEFAULT_TTL_SECONDS
    max_entries_per_namespace: int = DEFAULT_MAX_ENTRIES_PER_NAMESPACE
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES
    max_temperature: float = DEFAULT_MAX_TEMPERATURE
    tenant_header: str = DEFAULT_TENANT_HEADER
    default_tenant: str = DEFAULT_TENANT

    def __post_init__(self) -> None:
        if isinstance(self.similarity_threshold, bool) or not (0.0 <= float(self.similarity_threshold) <= 1.0):
            raise ValueError("similarity_threshold must be in [0, 1]")
        if not math.isfinite(float(self.ttl_seconds)) or float(self.ttl_seconds) <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        if int(self.max_entries_per_namespace) < 1:
            raise ValueError("max_entries_per_namespace must be at least 1")
        if int(self.max_response_bytes) < 1:
            raise ValueError("max_response_bytes must be positive")
        if (
            isinstance(self.max_temperature, bool)
            or not math.isfinite(float(self.max_temperature))
            or not (0.0 <= float(self.max_temperature) <= 2.0)
        ):
            raise ValueError("max_temperature must be in [0, 2]")
        if not isinstance(self.tenant_header, str) or not self.tenant_header.strip():
            raise ValueError("tenant_header must be a non-empty HTTP header name")
        validate_tenant(self.default_tenant)

    def build_cache(self, *, clock: Callable[[], float] | None = None) -> SemanticCache:
        kwargs: dict[str, Any] = {}
        if clock is not None:
            kwargs["clock"] = clock
        return SemanticCache(
            self.embedder,
            similarity_threshold=self.similarity_threshold,
            ttl_seconds=self.ttl_seconds,
            max_entries_per_namespace=self.max_entries_per_namespace,
            max_response_bytes=self.max_response_bytes,
            **kwargs,
        )

    def public_config(self) -> dict[str, Any]:
        return {
            "similarity_threshold": self.similarity_threshold,
            "ttl_seconds": self.ttl_seconds,
            "max_entries_per_namespace": self.max_entries_per_namespace,
            "max_response_bytes": self.max_response_bytes,
            "max_temperature": self.max_temperature,
            "tenant_header": self.tenant_header,
            "default_tenant": self.default_tenant,
        }


__all__ = [
    "DEFAULT_MAX_ENTRIES_PER_NAMESPACE",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_MAX_TEMPERATURE",
    "DEFAULT_SIMILARITY_THRESHOLD",
    "DEFAULT_TENANT",
    "DEFAULT_TENANT_HEADER",
    "DEFAULT_TTL_SECONDS",
    "Settings",
]

