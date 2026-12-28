"""Tests for label consolidation and input guards in src/preprocessing.py."""

import pandas as pd

from src.preprocessing import clean_text, consolidate_sentiments


def make_frame(sentiments):
    return pd.DataFrame(
        {
            "content": [f"message {i}" for i in range(len(sentiments))],
            "sentiment": list(sentiments),
        }
    )


def test_consolidate_sentiments_applies_the_default_thirteen_to_seven_mapping():
    df = make_frame(["hate", "fun", "boredom", "worry", "happiness", "neutral"])

    result = consolidate_sentiments(df)

    # "hate" folds into anger, "fun" into happiness, "boredom" into neutral;
    # already-canonical labels must pass through unchanged.
    assert result["sentiment"].tolist() == [
        "anger",
        "happiness",
        "neutral",
        "worry",
        "happiness",
        "neutral",
    ]
    assert set(result["sentiment"].unique()) <= {
        "anger",
        "happiness",
        "love",
        "neutral",
        "sadness",
        "surprise",
        "worry",
    }


def test_consolidate_sentiments_drops_unmapped_labels_without_mutating_input():
    df = make_frame(["worry", "admiration", "sadness"])

    result = consolidate_sentiments(df)

    # Unknown labels become NaN via Series.map() and must be dropped, not kept.
    assert result["sentiment"].tolist() == ["worry", "sadness"]
    # The caller's frame must be left untouched (df.copy() on entry).
    assert df["sentiment"].tolist() == ["worry", "admiration", "sadness"]


def test_clean_text_returns_empty_string_for_non_string_values():
    # CSV columns can contain NaN/floats; the isinstance guard keeps the
    # row-level pipeline from raising on them.
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_sentence_separators_keep_adjacent_emotion_features():
    from src.feature_engineering import create_tfidf_features

    frame = pd.DataFrame({"cleaned_text": ["happy joyful"] * 4 + ["lonely sad"] * 6})
    _, vectorizer, _ = create_tfidf_features(frame)
    expected = vectorizer.transform(["happy joyful"])
    assert expected.nnz > 0
    for separator in ["!", "?", ".", "?!", "...", ";", ",", ":", "。", "！"]:
        text = f"happy{separator}joyful"
        assert clean_text(text, remove_punctuation=False) == text
        cleaned = clean_text(text)
        assert cleaned == "happy joyful"
        assert (vectorizer.transform([cleaned]) != expected).nnz == 0


def test_word_internal_punctuation_retains_existing_normalization():
    assert clean_text("can't well-known 12.34 1,234") == "cant wellknown 1234 1234"


def test_multiple_punctuation_runs_keep_word_and_number_boundaries():
    assert clean_text("...bright?!calm,kind...quiet!!") == "bright calm kind quiet"
    assert clean_text("price:12.50 happy!joyful 1,234") == clean_text("price:12.50 happy joyful 1,234")


def test_non_decimal_numeric_edges_keep_word_boundaries():
    for left, right in [("joy²", "sad"), ("joy", "Ⅲsad"), ("happyⅣ", "²lonely")]:
        assert clean_text(f"{left}?!{right}") == clean_text(f"{left} {right}")
