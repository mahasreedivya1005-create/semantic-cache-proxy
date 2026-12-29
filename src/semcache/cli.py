"""Command-line interface: ``semcache serve`` and ``semcache download-models``."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from .embedders import HashingEmbedder
from .model_store import (
    MODEL_FILES,
    ModelDownloadError,
    ModelFilesMissing,
    ModelIntegrityError,
    download_models,
    verify_models,
)
from .settings import (
    DEFAULT_MAX_ENTRIES_PER_NAMESPACE,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_MAX_TEMPERATURE,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TENANT,
    DEFAULT_TENANT_HEADER,
    DEFAULT_TTL_SECONDS,
    Settings,
)
from .upstream import HTTPUpstream, MockUpstream, Upstream


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-dir", type=Path, default=Path("models"), help="directory holding the ONNX and tokenizer files")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="semcache",
        description="OpenAI-compatible semantic cache proxy for deterministic chat completions.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="run the HTTP proxy")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    _add_model_arguments(serve)
    serve.add_argument("--embedder", choices=("onnx", "hashing"), default="onnx", help="embedding backend (default: onnx)")
    serve.add_argument(
        "--upstream-base-url",
        default=None,
        help="OpenAI-compatible base URL including /v1 (falls back to OPENAI_BASE_URL, then a mock upstream)",
    )
    serve.add_argument("--upstream-api-key", default=None, help="upstream bearer token (default: OPENAI_API_KEY)")
    serve.add_argument("--upstream-timeout", type=float, default=60.0)
    serve.add_argument("--mock-delay-ms", type=float, default=350.0, help="latency of the built-in mock upstream")
    serve.add_argument("--threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD, help="cosine similarity threshold")
    serve.add_argument("--ttl-seconds", type=float, default=DEFAULT_TTL_SECONDS)
    serve.add_argument("--max-entries", type=int, default=DEFAULT_MAX_ENTRIES_PER_NAMESPACE)
    serve.add_argument("--max-response-bytes", type=int, default=DEFAULT_MAX_RESPONSE_BYTES)
    serve.add_argument("--max-temperature", type=float, default=DEFAULT_MAX_TEMPERATURE)
    serve.add_argument("--tenant-header", default=DEFAULT_TENANT_HEADER)
    serve.add_argument("--default-tenant", default=DEFAULT_TENANT)
    serve.add_argument(
        "--log-level",
        choices=("debug", "info", "warning", "error", "critical"),
        default="info",
    )

    download = subparsers.add_parser("download-models", help="download and verify the pinned ONNX model files")
    _add_model_arguments(download)
    download.add_argument("--force", action="store_true", help="re-download even if a valid file exists")
    download.add_argument("--verify-only", action="store_true", help="check hashes without downloading")
    download.add_argument("--timeout", type=float, default=120.0)
    return parser


def _build_upstream(args: argparse.Namespace) -> Upstream:
    base_url = args.upstream_base_url or os.environ.get("OPENAI_BASE_URL")
    if base_url:
        api_key = args.upstream_api_key or os.environ.get("OPENAI_API_KEY")
        return HTTPUpstream(
            base_url,
            api_key=api_key,
            timeout_seconds=args.upstream_timeout,
        )
    return MockUpstream(delay_seconds=args.mock_delay_ms / 1000.0)


def _serve(args: argparse.Namespace) -> int:
    try:
        if args.embedder == "onnx":
            from .embedders import OnnxMiniLMEmbedder

            embedder = OnnxMiniLMEmbedder(args.model_dir)
        else:
            embedder = HashingEmbedder()
        settings = Settings(
            embedder=embedder,
            upstream=_build_upstream(args),
            similarity_threshold=args.threshold,
            ttl_seconds=args.ttl_seconds,
            max_entries_per_namespace=args.max_entries,
            max_response_bytes=args.max_response_bytes,
            max_temperature=args.max_temperature,
            tenant_header=args.tenant_header,
            default_tenant=args.default_tenant,
        )
    except (ModelFilesMissing, ModelIntegrityError, ValueError, ImportError) as exc:
        print(f"semcache: {exc}", file=sys.stderr)
        return 2

    import uvicorn

    from .app import create_app

    app = create_app(settings)
    upstream_label = settings.upstream.info().get("base_url", settings.upstream.name) if hasattr(settings.upstream, "info") else settings.upstream.name
    print(
        f"semcache: embedder={embedder.name} threshold={settings.similarity_threshold:.2f} "
        f"upstream={upstream_label} -> http://{args.host}:{args.port}",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _download_models(args: argparse.Namespace) -> int:
    try:
        if args.verify_only:
            digests = verify_models(args.model_dir)
            for spec in MODEL_FILES:
                print(f"verified  {spec.filename}  {digests[spec.filename]}")
        else:
            download_models(args.model_dir, force=args.force, timeout=args.timeout, progress=print)
    except (ModelDownloadError, ModelIntegrityError, FileNotFoundError) as exc:
        print(f"semcache: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        if not (1 <= args.port <= 65535):
            parser.error("--port must be between 1 and 65535")
        return _serve(args)
    if args.command == "download-models":
        return _download_models(args)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

