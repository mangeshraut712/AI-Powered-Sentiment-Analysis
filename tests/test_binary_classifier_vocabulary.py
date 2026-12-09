"""Offline frequency-model regressions using invented training reviews."""

import pytest

from src.models import BinaryClassifier


@pytest.fixture
def classifier(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    (reviews / "review-5-positive.txt").write_text("great " * 8, encoding="utf-8")
    (reviews / "review-1-negative.txt").write_text("bad", encoding="utf-8")
    model = BinaryClassifier(use_bigrams=False)
    model.train(reviews)
    return model


def test_an_unseen_token_does_not_change_a_known_prediction(classifier):
    baseline = classifier.classify("great")
    assert baseline[0] == "positive"
    assert classifier.classify("great quasar") == baseline
    assert classifier.classify("bad")[0] == "negative"


def test_all_unseen_tokens_leave_only_the_prior(classifier):
    assert classifier.classify("quasar nebula") == classifier.classify("")
    assert classifier.classify("quasar nebula")[1] == pytest.approx(0.5)
