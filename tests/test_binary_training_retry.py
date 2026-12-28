"""Rejected review batches must not affect a later training attempt."""

import pytest

from src.models import BinaryClassifier


def reviews(root, name, *samples):
    directory = root / name
    directory.mkdir()
    for rating, text in samples:
        (directory / f"review-{rating}-sample.txt").write_text(text, encoding="utf-8")
    return directory


def test_rejected_single_class_batches_cannot_combine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = BinaryClassifier(load_existing=False)
    for rating, word in [(5, "stale"), (1, "awful")]:
        with pytest.raises(ValueError, match="both positive and negative"):
            model.train(reviews(tmp_path, word, (rating, word)))

    assert not (tmp_path / "data" / "pickles").exists()


def test_corrected_retry_matches_fresh_training_after_reload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = BinaryClassifier(load_existing=False)
    with pytest.raises(ValueError, match="both positive and negative"):
        model.train(reviews(tmp_path, "rejected", (5, "stale")))

    valid = reviews(tmp_path, "valid", (5, "great"), (1, "awful"))
    model.train(valid)
    fresh = BinaryClassifier(load_existing=False, model_name="fresh")
    fresh.train(valid)
    for actual in (model, BinaryClassifier()):
        assert actual.num_positive_docs == actual.num_negative_docs == 1
        assert actual.positive_words == fresh.positive_words
        assert actual.negative_words == fresh.negative_words
        assert actual.total_words == fresh.total_words
        assert actual.classify("stale") == fresh.classify("stale")


def test_successful_training_still_extends_loaded_counts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    BinaryClassifier(load_existing=False).train(
        reviews(tmp_path, "initial", (5, "great"), (1, "awful"))
    )
    BinaryClassifier().train(reviews(tmp_path, "extra", (5, "lovely")))
    saved = BinaryClassifier()
    assert (saved.num_positive_docs, saved.num_negative_docs) == (2, 1)
    assert saved.positive_words == {"great": 1, "lovely": 1}
    assert saved.negative_words == {"awful": 1}


def test_empty_vocabulary_is_rejected_before_updating_counts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = BinaryClassifier(load_existing=False)
    empty = reviews(tmp_path, "empty", (5, "the and"), (1, "and the"))
    with pytest.raises(ValueError, match="no usable words"):
        model.train(empty)

    assert model.num_positive_docs == model.num_negative_docs == 0
    assert not (tmp_path / "data" / "pickles").exists()
    model.train(reviews(tmp_path, "valid", (5, "great"), (1, "awful")))
    assert model.num_positive_docs == model.num_negative_docs == 1
