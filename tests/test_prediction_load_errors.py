"""Failures reading an existing model must stop prediction with a useful hint."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("contents", [b"", b"invalid model"])
def test_unreadable_model_stops_demo(tmp_path, contents):
    for name in ("logistic_regression_model.pkl", "tfidf_vectorizer.pkl"):
        (tmp_path / name).write_bytes(contents)
    script = Path(__file__).resolve().parents[1] / "scripts" / "predict.py"
    result = subprocess.run(
        [sys.executable, script, "--models-dir", tmp_path, "--demo"],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert result.returncode == 1
    assert "python scripts/run_analysis.py" in result.stderr
    assert "Traceback" not in result.stderr
    assert "Model loaded successfully" not in result.stdout
