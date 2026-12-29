from __future__ import annotations

import pytest

from semcache.cli import build_parser, main
from semcache.model_store import MODEL_FILES
from tests.helpers import MODEL_DIR


def test_parser_defaults_and_overrides() -> None:
    parser = build_parser()
    defaults = parser.parse_args(["serve"])
    assert defaults.command == "serve"
    assert defaults.embedder == "onnx"
    assert defaults.port == 8000
    assert defaults.threshold == 0.8
    assert defaults.ttl_seconds == 3600.0

    overridden = parser.parse_args(
        [
            "serve",
            "--embedder",
            "hashing",
            "--port",
            "9100",
            "--threshold",
            "0.72",
            "--ttl-seconds",
            "30",
            "--max-entries",
            "12",
        ]
    )
    assert overridden.embedder == "hashing"
    assert overridden.port == 9100
    assert overridden.threshold == 0.72
    assert overridden.ttl_seconds == 30.0
    assert overridden.max_entries == 12

    download = parser.parse_args(["download-models", "--verify-only"])
    assert download.command == "download-models"
    assert download.verify_only is True


@pytest.mark.parametrize("argv", [["serve", "--port", "0"], ["serve", "--port", "70000"]])
def test_serve_rejects_out_of_range_port(argv) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(argv)
    assert exc_info.value.code == 2


def test_cli_download_models_verify_only_on_real_files(capsys) -> None:
    if not all((MODEL_DIR / spec.filename).is_file() for spec in MODEL_FILES):
        pytest.skip("pinned model files not downloaded")

    code = main(["download-models", "--verify-only", "--model-dir", str(MODEL_DIR)])

    assert code == 0
    output = capsys.readouterr().out
    assert MODEL_FILES[0].sha256 in output
    assert MODEL_FILES[1].sha256 in output


def test_cli_download_models_missing_directory_returns_error(tmp_path, capsys) -> None:
    code = main(["download-models", "--verify-only", "--model-dir", str(tmp_path / "absent")])
    assert code == 1
    assert "Missing model files" in capsys.readouterr().err

