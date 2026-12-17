"""Run the documented example scripts against a fresh checkout and a trained model."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ["example_1_basic.py", "example_2_batch.py"]


def run_example(cwd, name):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run(
        [sys.executable, str(ROOT / "examples" / name)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )


@pytest.mark.parametrize("name", EXAMPLES)
def test_example_explains_missing_model_on_fresh_checkout(tmp_path, name):
    result = run_example(tmp_path, name)

    assert result.returncode == 1
    assert "python cli.py train --train-dir ./train" in result.stdout
    assert "Traceback" not in result.stderr
    assert "ModuleNotFoundError" not in result.stderr


@pytest.mark.parametrize("name", EXAMPLES)
def test_example_runs_after_training(tmp_path, name):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    (train_dir / "review-5-positive.txt").write_text("excellent excellent wonderful", encoding="utf-8")
    (train_dir / "review-1-negative.txt").write_text("awful awful terrible", encoding="utf-8")
    trained = subprocess.run(
        [sys.executable, str(ROOT / "cli.py"), "train", "--train-dir", "./train"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert trained.returncode == 0, trained.stderr
    assert (tmp_path / "data" / "pickles").is_dir()

    result = run_example(tmp_path, name)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Complete!" in result.stdout or "SUMMARY" in result.stdout
