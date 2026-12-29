"""Embedding backends.

``HashingEmbedder`` is dependency-free and deterministic, which keeps unit
tests fast.  ``OnnxMiniLMEmbedder`` runs the real quantized all-MiniLM-L6-v2
ONNX model on CPU with mean pooling and L2 normalization.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .model_store import (
    MODEL_FILES,
    ModelFilesMissing,
    sha256_file,
    verify_models,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    """Minimal interface required by the cache and proxy."""

    @property
    def name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a float32 array of shape ``(len(texts), dimension)``."""

    def info(self) -> dict[str, Any]: ...


class HashingEmbedder:
    """Deterministic signed feature hashing over word unigrams and bigrams.

    This is a real embedder (not a mock of the cache): similar wordings share
    hashed features and therefore have positive cosine similarity.  It is not
    a substitute for a trained sentence encoder, so it is intended for tests,
    offline development, and CI.
    """

    def __init__(self, dimension: int = 256) -> None:
        if dimension < 8:
            raise ValueError("dimension must be at least 8")
        self._dimension = dimension

    @property
    def name(self) -> str:
        return "hashing"

    @property
    def dimension(self) -> int:
        return self._dimension

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "dimension": self.dimension, "normalized": True}

    @staticmethod
    def _feature(token: str, dimension: int) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=9).digest()
        index = int.from_bytes(digest[:8], "big") % dimension
        sign = 1.0 if digest[8] & 1 else -1.0
        return index, sign

    def _embed_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self._dimension, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        features: list[tuple[str, float]] = [(token, 1.0) for token in tokens]
        features.extend((f"{left} {right}", 0.5) for left, right in zip(tokens, tokens[1:]))
        for feature, weight in features:
            index, sign = self._feature(feature, self._dimension)
            vector[index] += sign * weight
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector /= norm
        return vector

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)
        return np.stack([self._embed_one(str(text)) for text in texts]).astype(np.float32, copy=False)


class OnnxMiniLMEmbedder:
    """Quantized ``Xenova/all-MiniLM-L6-v2`` sentence encoder on ONNX Runtime.

    Pipeline: WordPiece tokenizer -> transformer last hidden state -> masked
    mean pooling -> L2 normalization.  Inputs longer than ``max_length`` tokens
    are truncated, matching the model's 256-token sentence-transformers config.
    """

    def __init__(
        self,
        model_dir: Path | str = "models",
        *,
        max_length: int = 256,
        batch_size: int = 32,
        verify_hashes: bool = True,
        intra_op_num_threads: int | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - exercised only without extras
            raise ImportError(
                "ONNX embedder requires the optional dependencies. "
                "Install with `uv sync --extra onnx` or `pip install 'semantic-cache-proxy[onnx]'`."
            ) from exc

        self._model_dir = Path(model_dir)
        model_path = self._model_dir / "model_quantized.onnx"
        tokenizer_path = self._model_dir / "tokenizer.json"
        missing = [path.name for path in (model_path, tokenizer_path) if not path.is_file()]
        if missing:
            raise ModelFilesMissing(
                f"Missing model files in {self._model_dir}: {', '.join(missing)}. "
                "Run `uv run python scripts/download_models.py` first."
            )

        if verify_hashes:
            self._hashes = verify_models(self._model_dir)
        else:
            self._hashes = {
                path.name: sha256_file(path) for path in (model_path, tokenizer_path)
            }

        if max_length < 8:
            raise ValueError("max_length must be at least 8")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._max_length = max_length
        self._batch_size = batch_size

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.enable_truncation(max_length=max_length)
        tokenizer.no_padding()
        self._tokenizer = tokenizer

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads is not None:
            options.intra_op_num_threads = max(1, int(intra_op_num_threads))
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [item.name for item in self._session.get_inputs()]
        self._output_name = self._pick_output_name()
        self._dimension = self._infer_dimension()

    def _pick_output_name(self) -> str:
        outputs = self._session.get_outputs()
        for output in outputs:
            if output.name == "last_hidden_state":
                return output.name
        for output in outputs:
            if len(output.shape) == 3:
                return output.name
        # A sentence_embedding-only export is not mean-pooled here; fail loudly
        # rather than silently changing the embedding definition.
        raise RuntimeError(
            "The ONNX model does not expose a token-level hidden-state output; "
            "expected `last_hidden_state` from Xenova/all-MiniLM-L6-v2."
        )

    def _infer_dimension(self) -> int:
        for output in self._session.get_outputs():
            if output.name == self._output_name:
                last = output.shape[-1] if output.shape else None
                if isinstance(last, int):
                    return last
        return 384

    @property
    def name(self) -> str:
        return "onnx-minilm-l6-v2-quantized"

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_hashes(self) -> dict[str, str]:
        return dict(self._hashes)

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dimension": self.dimension,
            "normalized": True,
            "pooling": "mean_attention_mask",
            "max_length": self._max_length,
            "batch_size": self._batch_size,
            "model_files": self.model_hashes,
        }

    def _run_batch(self, texts: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        max_len = max((len(encoding.ids) for encoding in encodings), default=1)
        max_len = max(max_len, 1)
        batch = len(encodings)

        input_ids = np.zeros((batch, max_len), dtype=np.int64)
        attention_mask = np.zeros((batch, max_len), dtype=np.int64)
        token_type_ids = np.zeros((batch, max_len), dtype=np.int64)
        for row, encoding in enumerate(encodings):
            length = len(encoding.ids)
            input_ids[row, :length] = encoding.ids
            attention_mask[row, :length] = encoding.attention_mask
            token_type_ids[row, :length] = encoding.type_ids

        available = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }
        feeds = {name: available[name] for name in self._input_names if name in available}
        missing_inputs = [name for name in self._input_names if name not in available]
        if missing_inputs:
            raise RuntimeError(f"Unsupported ONNX model inputs: {missing_inputs}")

        outputs = self._session.run([self._output_name], feeds)
        hidden = np.asarray(outputs[0], dtype=np.float32)
        if hidden.ndim != 3:
            raise RuntimeError(f"Expected a 3-D token hidden state, got shape {hidden.shape}")

        mask = attention_mask.astype(np.float32)[..., None]
        summed = (hidden * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), 1e-9, None)
        pooled = summed / counts
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, 1e-12, None)
        return normalized.astype(np.float32, copy=False)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)
        text_list = [str(text) for text in texts]
        chunks: list[np.ndarray] = []
        for start in range(0, len(text_list), self._batch_size):
            chunks.append(self._run_batch(text_list[start : start + self._batch_size]))
        result = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        return np.ascontiguousarray(result, dtype=np.float32)


def embedder_fingerprint(embedder: Embedder) -> dict[str, Any]:
    """JSON-friendly metadata for stats/benchmark reports."""

    return embedder.info()


__all__ = [
    "Embedder",
    "HashingEmbedder",
    "MODEL_FILES",
    "OnnxMiniLMEmbedder",
    "embedder_fingerprint",
]

