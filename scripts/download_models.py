#!/usr/bin/env python3
"""Fetch the pinned MiniLM ONNX model and tokenizer into ``models/``.

Usage:
    uv run python scripts/download_models.py
    uv run python scripts/download_models.py --model-dir models --force
    uv run python scripts/download_models.py --verify-only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from semcache.model_store import (
    MODEL_FILES,
    ModelDownloadError,
    ModelIntegrityError,
    download_models,
    verify_models,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=Path("models"), help="destination directory (default: models)")
    parser.add_argument("--force", action="store_true", help="re-download even if a valid file already exists")
    parser.add_argument("--verify-only", action="store_true", help="only verify existing files")
    parser.add_argument("--timeout", type=float, default=120.0, help="network timeout in seconds per request")
    args = parser.parse_args()

    try:
        if args.verify_only:
            digests = verify_models(args.model_dir)
            for spec in MODEL_FILES:
                print(f"verified  {spec.filename}  {digests[spec.filename]}")
        else:
            download_models(args.model_dir, force=args.force, timeout=args.timeout, progress=print)
    except (ModelDownloadError, ModelIntegrityError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"\nModels are ready in {args.model_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

