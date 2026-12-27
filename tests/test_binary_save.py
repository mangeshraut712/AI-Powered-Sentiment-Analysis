"""Failure paths for the two binary classifier files."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src.models import BinaryClassifier
from src.models import binary


def training_data(root):
    folder = root / "train"
    folder.mkdir()
    (folder / "review-5-good.txt").write_text("excellent", encoding="utf-8")
    (folder / "review-1-bad.txt").write_text("awful", encoding="utf-8")
    return folder


def test_cli_does_not_publish_half_a_model(tmp_path):
    training_data(tmp_path)
    output = tmp_path / "data/pickles"
    blocked = output / "negative_enhanced.pkl"
    blocked.mkdir(parents=True)
    cli = Path(__file__).resolve().parents[1] / "cli.py"
    result = subprocess.run(
        [sys.executable, str(cli), "train"], cwd=tmp_path,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 1
    assert "Training failed" in result.stderr
    assert "negative_enhanced.pkl" in result.stderr
    assert "Training complete" not in result.stderr
    assert "Traceback" not in result.stderr
    assert list(output.iterdir()) == [blocked]
    assert blocked.is_dir()


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_second_failure_preserves_saved_counts(tmp_path, monkeypatch, failure):
    monkeypatch.chdir(tmp_path)
    folder = training_data(tmp_path)
    model = BinaryClassifier(load_existing=False)
    model.train(folder)
    output = tmp_path / "data/pickles"
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    assert len(before) == 2
    original = binary.pickle.dump if failure == "write" else os.replace
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("second output failed")
        return original(*args, **kwargs)

    if failure == "write":
        monkeypatch.setattr(binary.pickle, "dump", fail_second)
    else:
        monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(OSError, match="second output failed"):
        model.train(folder)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    restored = BinaryClassifier()
    assert restored.num_positive_docs == restored.num_negative_docs == 1
    assert restored.classify("excellent")[0] == "positive"
    assert model.num_positive_docs == model.num_negative_docs == 1
    assert model.positive_words == restored.positive_words
    assert model.negative_words == restored.negative_words
    model.train(folder)
    assert model.num_positive_docs == model.num_negative_docs == 2
    assert BinaryClassifier().num_positive_docs == 2
