"""A failed training export must not replace the previous analysis piecemeal."""

import os
import pickle
import sys
from pathlib import Path

import pytest

from scripts import run_analysis
from src.emotion_artifacts import load_emotion_pair


def train(tmp_path, monkeypatch, negative):
    source = tmp_path / "input.csv"
    source.write_text("sentiment,content\n" + f"happiness,bright joy\nsadness,{negative}\n" * 10)
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["run_analysis.py", "--data-path", str(source),
                                     "--output-dir", str(output)])
    assert run_analysis.main() == 0
    return output


def files(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize("failure", ["serialize", "publish"])
def test_retrain_failure_preserves_previous_analysis(tmp_path, monkeypatch, failure):
    output = train(tmp_path, monkeypatch, "lonely rain")
    before = files(output)
    assert len(before) == 6
    original = pickle.dump if failure == "serialize" else os.replace

    def fail_at_vectorizer(value, target, *args, **kwargs):
        path = target.name if failure == "serialize" else target
        if Path(path).name == "tfidf_vectorizer.pkl":
            raise OSError("simulated save failure")
        return original(value, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        if failure == "serialize":
            patch.setattr(pickle, "dump", fail_at_vectorizer)
        else:
            patch.setattr(os, "replace", fail_at_vectorizer)
        with pytest.raises(OSError, match="simulated save failure"):
            train(tmp_path, patch, "angry blue")
    assert files(output) == before
    _, vectorizer = load_emotion_pair(output / "results/models")
    assert "lonely" in vectorizer.vocabulary_
    train(tmp_path, monkeypatch, "angry blue")
    _, vectorizer = load_emotion_pair(output / "results/models")
    assert "angry" in vectorizer.vocabulary_


@pytest.mark.parametrize("existing", [False, True])
def test_late_failure_removes_partial_first_run_or_retains_failed_backup(tmp_path, monkeypatch, existing):
    first, second = tmp_path / "first", tmp_path / "second"
    if existing:
        first.write_text("old")
    original = os.replace

    def fail_second_and_restore(source, destination):
        if destination == second or "previous" in Path(source).parts:
            raise OSError("write failed")
        return original(source, destination)

    monkeypatch.setattr(os, "replace", fail_second_and_restore)
    with pytest.raises(OSError, match="Rollback failed" if existing else "write failed") as error:
        run_analysis.save_outputs(tmp_path, {
            first: lambda path: path.write_text("new"),
            second: lambda path: path.write_text("new"),
        })
    assert not second.exists()
    if existing:
        backup, = tmp_path.glob(".analysis-*/previous/first")
        assert backup.read_text() == "old"
        assert str(backup.parents[1]) in str(error.value)
    else:
        assert files(tmp_path) == {}


@pytest.mark.parametrize("relative", ["data/processed/processed_tweets.csv",
                                      "results/metrics/model_comparison.csv"])
def test_input_cannot_be_overwritten_by_an_export(tmp_path, monkeypatch, relative):
    source = tmp_path / relative
    source.parent.mkdir(parents=True)
    source.write_text("sentiment,content\n" + "happiness,bright joy\nsadness,lonely rain\n" * 10)
    before = files(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_analysis.py", "--data-path", str(source),
                                     "--output-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="--output-dir"):
        run_analysis.main()
    assert files(tmp_path) == before
