"""Pinned model locations, integrity checks, and downloader for the ONNX embedder.

The repository deliberately does not ship model weights.  These are the
quantized ``Xenova/all-MiniLM-L6-v2`` ONNX export and its tokenizer from the
public Hugging Face model repository:

https://huggingface.co/Xenova/all-MiniLM-L6-v2
"""

from __future__ import annotations

import hashlib
import http.client
import os
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

USER_AGENT = "semantic-cache-proxy/0.1 (+https://github.com/mahasreedivya1005-create/semantic-cache-proxy)"
_BASE_URL = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main"
_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class ModelFile:
    filename: str
    url: str
    sha256: str


MODEL_FILES: tuple[ModelFile, ...] = (
    ModelFile(
        filename="model_quantized.onnx",
        url=f"{_BASE_URL}/onnx/model_quantized.onnx",
        sha256="afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
    ),
    ModelFile(
        filename="tokenizer.json",
        url=f"{_BASE_URL}/tokenizer.json",
        sha256="da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    ),
)


class ModelDownloadError(RuntimeError):
    """Raised when a model file cannot be fetched."""


class ModelFilesMissing(FileNotFoundError):
    """Raised when the model directory is incomplete."""


class ModelIntegrityError(RuntimeError):
    """Raised when a downloaded or cached file does not match its pinned hash."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_models(model_dir: Path) -> dict[str, str]:
    """Verify every required file against its pinned SHA-256.

    Returns a mapping of filename to verified digest.  Missing files raise
    :class:`ModelFilesMissing`; mismatches raise :class:`ModelIntegrityError`.
    """

    model_dir = Path(model_dir)
    missing = [spec.filename for spec in MODEL_FILES if not (model_dir / spec.filename).is_file()]
    if missing:
        raise ModelFilesMissing(
            f"Missing model files in {model_dir}: {', '.join(missing)}. "
            "Run `uv run python scripts/download_models.py` first."
        )

    verified: dict[str, str] = {}
    for spec in MODEL_FILES:
        digest = sha256_file(model_dir / spec.filename)
        if digest != spec.sha256:
            raise ModelIntegrityError(
                f"Checksum mismatch for {spec.filename}: expected {spec.sha256}, got {digest}. "
                "Delete the file and download it again with `--force`."
            )
        verified[spec.filename] = digest
    return verified


def _download_one(spec: ModelFile, model_dir: Path, timeout: float) -> str:
    request = urllib.request.Request(
        spec.url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/octet-stream",
            "Accept-Encoding": "identity",
        },
    )
    tmp_path: Path | None = None
    try:
        # urllib's default opener follows 301/302/307/308 redirects, which is
        # how Hugging Face hands large files off to its CDN.
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if getattr(response, "status", 200) != 200:
                raise ModelDownloadError(
                    f"Unexpected HTTP status {getattr(response, 'status', '?')} for {spec.url}"
                )
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=model_dir, prefix=f".{spec.filename}.", suffix=".part", delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                while True:
                    chunk = response.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    tmp.write(chunk)
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        OSError,
        http.client.HTTPException,
    ) as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise ModelDownloadError(f"Could not download {spec.filename} from {spec.url}: {exc}") from exc

    assert tmp_path is not None
    digest = sha256_file(tmp_path)
    if digest != spec.sha256:
        tmp_path.unlink(missing_ok=True)
        raise ModelIntegrityError(
            f"Downloaded {spec.filename} has SHA-256 {digest}, expected {spec.sha256}. "
            "The file was discarded."
        )

    final_path = model_dir / spec.filename
    os.replace(tmp_path, final_path)
    return digest


def download_models(
    model_dir: Path | str = "models",
    *,
    force: bool = False,
    timeout: float = 120.0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """Download and verify the pinned MiniLM files into ``model_dir``.

    Existing files with the correct digest are reused.  Downloads land in a
    temporary file in the same directory and are atomically renamed only after
    their SHA-256 matches the pin.
    """

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    log = progress or (lambda _message: None)
    digests: dict[str, str] = {}

    for spec in MODEL_FILES:
        target = model_dir / spec.filename
        if target.is_file() and not force:
            digest = sha256_file(target)
            if digest == spec.sha256:
                digests[spec.filename] = digest
                log(f"verified  {spec.filename}  {digest}")
                continue
            log(f"stale     {spec.filename}  checksum differs; downloading again")

        log(f"download  {spec.filename}  <- {spec.url}")
        digest = _download_one(spec, model_dir, timeout)
        digests[spec.filename] = digest
        size_mb = target.stat().st_size / (1024 * 1024)
        log(f"verified  {spec.filename}  {digest}  ({size_mb:.1f} MiB)")

    return digests
