"""Keyword ranking uses the requested measure within each sentiment."""
import pandas as pd
import pytest

from src.feature_engineering import extract_keywords


@pytest.mark.parametrize("repeats", [1, 20])
def test_tfidf_ranks_documents_before_limiting_the_vocabulary(repeats):
    frame = pd.DataFrame({
        "sentiment": ["fun"] * 10 + ["sad"] * 3,
        "cleaned_text": ["zebra"] * 9 + ["apple " * repeats, "rain", "rain", "cloud"],
    })
    assert extract_keywords(frame, top_n=1, method="tfidf") == {
        "fun": ["zebra"], "sad": ["rain"],
    }
    assert extract_keywords(frame, top_n=2, method="tfidf") == {
        "fun": ["zebra", "apple"], "sad": ["rain", "cloud"],
    }
    expected = "apple" if repeats == 20 else "zebra"
    assert extract_keywords(frame, top_n=1, method="frequency")["fun"] == [expected]


def test_empty_and_tied_groups_are_deterministic():
    frame = pd.DataFrame({
        "sentiment": ["empty", "tie", "tie"],
        "cleaned_text": ["...", "zebra", "apple"],
    })
    assert extract_keywords(frame, method="tfidf") == {"empty": [], "tie": ["apple", "zebra"]}
    assert extract_keywords(frame, top_n=0, method="tfidf") == {"empty": [], "tie": []}


def test_inverse_document_frequency_changes_the_top_term():
    # With normalized term counts alone, apple leads 0.474 to 0.447.
    # The lower document frequency of cherry reverses that order with IDF.
    frame = pd.DataFrame({
        "sentiment": ["neutral"] * 4,
        "cleaned_text": ["apple", "berry", "cherry cherry apple", "cherry cherry apple"],
    })
    assert extract_keywords(frame, method="tfidf")["neutral"] == ["cherry", "apple", "berry"]
