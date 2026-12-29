from __future__ import annotations

import shutil

import pytest

from semcache.model_store import (
    MODEL_FILES,
    ModelFilesMissing,
    ModelIntegrityError,
    download_models,
    sha256_file,
    verify_models,
)
from tests.helpers import MODEL_DIR

MODEL_FILES_PRESENT = all((MODEL_DIR / spec.filename).is_file() for spec in MODEL_FILES)


def test_sha256_file_matches_known_digest(tmp_path) -> None:
    path = tmp_path / "sample.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_verify_models_reports_missing_files(tmp_path) -> None:
    with pytest.raises(ModelFilesMissing, match="download_models.py"):
        verify_models(tmp_path)


def test_verify_models_rejects_wrong_content(tmp_path) -> None:
    for spec in MODEL_FILES:
        (tmp_path / spec.filename).write_bytes(b"not the pinned model")
    with pytest.raises(ModelIntegrityError, match="Checksum mismatch"):
        verify_models(tmp_path)


@pytest.mark.skipif(not MODEL_FILES_PRESENT, reason="pinned model files not downloaded")
def test_verify_models_accepts_real_downloaded_files() -> None:
    digests = verify_models(MODEL_DIR)
    assert digests == {spec.filename: spec.sha256 for spec in MODEL_FILES}


@pytest.mark.skipif(not MODEL_FILES_PRESENT, reason="pinned model files not downloaded")
def test_download_models_reuses_already_verified_files_without_network(tmp_path) -> None:
    for spec in MODEL_FILES:
        shutil.copyfile(MODEL_DIR / spec.filename, tmp_path / spec.filename)
    messages: list[str] = []

    digests = download_models(tmp_path, progress=messages.append)

    assert digests == {spec.filename: spec.sha256 for spec in MODEL_FILES}
    assert len(messages) == len(MODEL_FILES)
    assert all(message.startswith("verified") for message in messages)

