from __future__ import annotations

import numpy as np
import pytest

from semcache.embedders import HashingEmbedder, OnnxMiniLMEmbedder
from semcache.model_store import MODEL_FILES, ModelFilesMissing
from tests.helpers import MODEL_DIR


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    first = HashingEmbedder(dimension=128)
    second = HashingEmbedder(dimension=128)

    left = first.embed(["Reset my password", "How do I reset my password?"])
    right = second.embed(["Reset my password", "How do I reset my password?"])

    assert left.shape == (2, 128)
    assert left.dtype == np.float32
    assert np.array_equal(left, right)
    assert np.allclose(np.linalg.norm(left, axis=1), 1.0, atol=1e-5)
    assert first.info()["name"] == "hashing"
    assert first.info()["dimension"] == 128


def test_hashing_embedder_similarity_orders_paraphrase_above_unrelated() -> None:
    embedder = HashingEmbedder()
    vectors = embedder.embed(
        [
            "How do I reset my password?",
            "How can I reset my password?",
            "What is the weather in Paris?",
        ]
    )
    paraphrase = float(vectors[0] @ vectors[1])
    unrelated = float(vectors[0] @ vectors[2])

    assert paraphrase > 0.65
    assert unrelated < 0.1
    assert paraphrase > unrelated + 0.5


def test_hashing_embedder_empty_inputs_are_zero_vectors() -> None:
    embedder = HashingEmbedder(dimension=32)
    vectors = embedder.embed(["", "!!!"])
    assert np.all(vectors == 0.0)
    assert embedder.embed([]).shape == (0, 32)


def test_hashing_embedder_rejects_tiny_dimension() -> None:
    with pytest.raises(ValueError):
        HashingEmbedder(dimension=4)


def test_onnx_embedder_runs_real_model() -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    if not all((MODEL_DIR / spec.filename).is_file() for spec in MODEL_FILES):
        pytest.skip("pinned ONNX model not downloaded; run scripts/download_models.py")

    # batch_size=2 forces the multi-batch concatenation path as well.
    embedder = OnnxMiniLMEmbedder(MODEL_DIR, batch_size=2)
    texts = [
        "How do I reset my password for the customer portal?",
        "I forgot my password to the customer portal, what should I do?",
        "What is the process to change my customer portal password?",
        "How do I configure a static IP for my database cluster?",
        "How do I bake sourdough bread with a crispy crust?",
    ]
    vectors = embedder.embed(texts)

    assert vectors.shape == (5, 384)
    assert vectors.dtype == np.float32
    assert np.all(np.isfinite(vectors))
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

    paraphrase = float(vectors[0] @ vectors[1])
    different_topic = float(vectors[0] @ vectors[3])
    assert paraphrase > 0.8
    assert different_topic < 0.4
    assert paraphrase > different_topic + 0.4

    info = embedder.info()
    assert info["dimension"] == 384
    assert info["pooling"] == "mean_attention_mask"
    assert info["model_files"]["model_quantized.onnx"] == MODEL_FILES[0].sha256
    assert embedder.embed([]).shape == (0, 384)


def test_onnx_embedder_missing_files_has_actionable_error(tmp_path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    with pytest.raises(ModelFilesMissing, match="download_models.py"):
        OnnxMiniLMEmbedder(tmp_path)

