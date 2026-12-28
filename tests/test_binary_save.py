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


def test_failed_rollback_keeps_previous_counts_for_recovery(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = training_data(tmp_path)
    model = BinaryClassifier(load_existing=False)
    model.train(folder)
    positive = Path(model._get_model_path("positive"))
    negative = Path(model._get_model_path("negative"))
    previous = positive.read_bytes(), negative.read_bytes()
    replace = os.replace

    def fail_install_and_restore(source, destination):
        if destination == negative:
            raise OSError("negative write failed")
        if Path(source).name == "previous":
            raise OSError("restore failed")
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_install_and_restore)
    with pytest.raises(OSError) as failure:
        model.train(folder)
    backups = list(positive.parent.glob("*/previous"))
    assert len(backups) == 1
    assert str(backups[0]) in str(failure.value)
    assert (backups[0].read_bytes(), negative.read_bytes()) == previous
    assert model.num_positive_docs == model.num_negative_docs == 1
    assert BinaryClassifier().total_words == 0
    assert not model._load_model()
    assert model.num_positive_docs == model.num_negative_docs == 1
    replace(backups[0], positive)
    restored = BinaryClassifier()
    assert restored.num_positive_docs == restored.num_negative_docs == 1


def test_tokenizer_roundtrip_and_legacy_counts(tmp_path, monkeypatch):
    import pickle

    monkeypatch.chdir(tmp_path)
    model = BinaryClassifier(use_bigrams=False, remove_stop_words=False,
                             min_word_length=1, load_existing=False)
    model.train(training_data(tmp_path))
    restored = BinaryClassifier()
    assert restored.tokenize("A grade") == ["a", "grade"]
    assert restored.classify("excellent") == model.classify("excellent")

    for path in (tmp_path / "data/pickles").glob("*.pkl"):
        counts = pickle.loads(path.read_bytes())
        counts.pop("tokenizer", None)
        counts.pop("snapshot_id")
        counts.pop("sentiment")
        path.write_bytes(pickle.dumps(counts))
    legacy = BinaryClassifier(min_word_length=3, remove_stop_words=False)
    assert legacy.tokenize("A big win") == ["big", "win", "big_win"]
    assert legacy.positive_words == model.positive_words


def test_mixed_tokenizers_do_not_load_partial_counts(tmp_path, monkeypatch):
    import pickle

    monkeypatch.chdir(tmp_path)
    BinaryClassifier(load_existing=False).train(training_data(tmp_path))
    path = tmp_path / "data/pickles/negative_enhanced.pkl"
    counts = pickle.loads(path.read_bytes())
    counts["tokenizer"] = dict(use_bigrams=False, remove_stop_words=False, min_word_length=1)
    path.write_bytes(pickle.dumps(counts))
    restored = BinaryClassifier()
    assert not restored.positive_words and not restored.negative_words
    assert restored.num_positive_docs == restored.num_negative_docs == 0


def test_cli_trained_grades_reach_default_inference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "train"
    folder.mkdir()
    (folder / "review-5-one.txt").write_text("A grade", encoding="utf-8")
    (folder / "review-1-two.txt").write_text("F grade", encoding="utf-8")
    cli = Path(__file__).resolve().parents[1] / "cli.py"
    subprocess.run([sys.executable, str(cli), "--min-length", "1", "--no-stopwords", "train"],
                   check=True, timeout=30)
    restored = BinaryClassifier()
    assert restored.tokenize("A grade") == ["a", "grade", "a_grade"]
    assert restored.classify("A grade")[0] == "positive"
    assert restored.classify("F grade")[0] == "negative"


@pytest.mark.parametrize("damage", ["missing", "invalid"])
def test_failed_reload_preserves_existing_model(tmp_path, monkeypatch, damage):
    import pickle

    monkeypatch.chdir(tmp_path)
    model = BinaryClassifier(load_existing=False)
    model.train(training_data(tmp_path))
    before = vars(model).copy()
    for label in ("positive", "negative"):
        path = tmp_path / f"data/pickles/{label}_enhanced.pkl"
        data = pickle.loads(path.read_bytes())
        data["tokenizer"] = dict(use_bigrams=False, remove_stop_words=False, min_word_length=1)
        data["words"] = {"replacement": 7}
        if label == "negative":
            if damage == "missing":
                del data["num_docs"]
            else:
                data["words"]["replacement"] = None
        path.write_bytes(pickle.dumps(data))

    assert model._load_model() is False
    assert vars(model) == before


@pytest.mark.parametrize("mix", ["older", "swapped", "duplicate", "legacy"])
def test_wrong_class_files_cannot_replace_a_working_model(tmp_path, monkeypatch, mix):
    import pickle

    monkeypatch.chdir(tmp_path)
    folder = training_data(tmp_path)
    model = BinaryClassifier(load_existing=False)
    model.train(folder)
    positive = Path(model._get_model_path("positive"))
    negative = Path(model._get_model_path("negative"))
    old = negative.read_bytes()
    (folder / "review-1-bad.txt").write_text("terrible", encoding="utf-8")
    model = BinaryClassifier(load_existing=False)
    model.train(folder)
    before = vars(model).copy()
    if mix == "older":
        negative.write_bytes(old)
    elif mix == "swapped":
        first = positive.read_bytes()
        positive.write_bytes(negative.read_bytes())
        negative.write_bytes(first)
    elif mix == "duplicate":
        negative.write_bytes(positive.read_bytes())
    else:
        data = pickle.loads(old)
        negative.write_bytes(pickle.dumps({
            key: data[key] for key in ("words", "num_docs", "tokenizer")
        }))

    assert model._load_model() is False
    assert vars(model) == before
    assert BinaryClassifier().total_words == 0
