"""The emotion feature builders must retain negation across keyboard styles."""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import create_count_features, create_tfidf_features
from src.preprocessing import clean_dataframe, clean_text


@pytest.mark.parametrize("build", [create_count_features, create_tfidf_features])
@pytest.mark.parametrize("negative", ["can't", "don't", "won't", "cannot", "not", "never", "no"])
def test_negation_survives_training_and_transform(build, negative):
    plain = "I can recommend the movie"
    negated = f"I {negative} recommend the movie"
    curly = negated.replace("'", "’")
    frame = clean_dataframe(pd.DataFrame({"content": [plain, plain, negated, curly]}))
    matrix, vectorizer, names = build(frame, ngram_range=(1, 2), min_df=2)
    assert "the" not in names and "can" not in names
    assert (matrix[0] != matrix[2]).nnz
    assert (matrix[2] != matrix[3]).nnz == 0
    transformed = vectorizer.transform([clean_text(curly)])
    np.testing.assert_allclose(transformed.toarray(), matrix[2].toarray(), rtol=1e-12)


def test_optional_punctuation_preservation_keeps_original_apostrophes():
    assert clean_text("don’t", remove_punctuation=False) == "don’t"
