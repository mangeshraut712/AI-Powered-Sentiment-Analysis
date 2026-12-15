"""Exercise repeated training through the offline CLI with two synthetic documents."""

import os
from pathlib import Path
import subprocess
import sys

CLI = Path(__file__).resolve().parents[1] / "cli.py"


def run_cli(tmp_path, *args):
    return subprocess.run(
        [sys.executable, str(CLI), "--model-name", "synthetic", *args],
        cwd=tmp_path,
        env={"PATH": os.defpath, "HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def setup_synthetic_reviews(tmp_path):
    train_dir = tmp_path / "training"
    train_dir.mkdir()
    (train_dir / "sample-5-positive.txt").write_text("wonderful delightful", encoding="utf-8")
    (train_dir / "sample-1-negative.txt").write_text("terrible disappointing", encoding="utf-8")
    return train_dir


def test_retraining_replaces_counts_instead_of_counting_documents_twice(tmp_path):
    train_dir = setup_synthetic_reviews(tmp_path)
    first = run_cli(tmp_path, "train", "--train-dir", str(train_dir))
    assert first.returncode == 0, first.stderr
    initial_stats = run_cli(tmp_path, "stats").stdout
    assert "Positive Documents: 1\n" in initial_stats
    assert "Negative Documents: 1\n" in initial_stats

    second = run_cli(tmp_path, "train", "--train-dir", str(train_dir))
    assert second.returncode == 0, second.stderr
    assert run_cli(tmp_path, "stats").stdout == initial_stats


def test_incomplete_retraining_leaves_the_last_working_model_intact(tmp_path):
    train_dir = setup_synthetic_reviews(tmp_path)
    first = run_cli(tmp_path, "train", "--train-dir", str(train_dir))
    assert first.returncode == 0, first.stderr
    initial_stats = run_cli(tmp_path, "stats").stdout

    (train_dir / "sample-1-negative.txt").unlink()
    result = run_cli(tmp_path, "train", "--train-dir", str(train_dir))
    assert result.returncode != 0
    assert "both positive and negative reviews" in result.stderr
    assert run_cli(tmp_path, "stats").stdout == initial_stats
