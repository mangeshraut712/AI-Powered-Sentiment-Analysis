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


@pytest.mark.parametrize("negative", ["I can't recommend this", "I can’t recommend this"])
def test_apostrophe_style_preserves_negation_in_training_and_prediction(
    negative, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    affirmative = "I can recommend this"
    (tmp_path / "review-5-a.txt").write_text(affirmative, encoding="utf-8")
    (tmp_path / "review-1-b.txt").write_text(negative, encoding="utf-8")
    model = BinaryClassifier(load_existing=False)
    model.train(tmp_path)
    straight = "I can't recommend this"
    curly = "I can’t recommend this"
    assert model.tokenize(curly) == model.tokenize(straight)
    assert "can't_recommend" in model.tokenize(curly)
    assert model.classify(curly) == model.classify(straight)
    assert model.classify(curly)[0] == "negative"
    assert model.classify(affirmative)[0] == "positive"
