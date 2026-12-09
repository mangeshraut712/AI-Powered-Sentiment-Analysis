"""Exercise binary classification through the documented CLI."""
from pathlib import Path
import subprocess
import sys


CLI = Path(__file__).resolve().parents[1] / "cli.py"


def run_cli(cwd, *args):
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_classify_explains_how_to_train_on_fresh_checkout(tmp_path):
    result = run_cli(tmp_path, "classify", "--text", "This product is awful.")

    assert result.returncode == 1
    assert "python cli.py train --train-dir ./train" in result.stderr
    assert "Traceback" not in result.stderr


def test_classify_loads_model_trained_by_cli(tmp_path):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    (train_dir / "review-5-positive.txt").write_text("excellent excellent", encoding="utf-8")
    (train_dir / "review-1-negative.txt").write_text("awful awful", encoding="utf-8")

    trained = run_cli(tmp_path, "train", "--train-dir", "./train")
    assert trained.returncode == 0, trained.stderr
    classified = run_cli(tmp_path, "classify", "--text", "excellent")
    assert classified.returncode == 0, classified.stderr
    assert "Sentiment:  POSITIVE" in classified.stdout
