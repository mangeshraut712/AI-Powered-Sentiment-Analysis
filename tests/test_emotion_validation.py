"""Cross-validation must report complete scores or surface the failed fold."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.models import EmotionClassifier


def test_failed_training_fold_does_not_print_nan_accuracy(capsys):
    model = EmotionClassifier()
    # Only one training split contains both labels.
    with pytest.raises(ValueError, match="at least 2 classes"):
        model.cross_validate([[0], [1], [2], [3], [4]], ["joy"] * 4 + ["anger"], cv=2)
    assert "Mean Accuracy" not in capsys.readouterr().out


def test_invalid_held_out_features_surface_scoring_error():
    model = EmotionClassifier()
    # The bad value occurs only in the held-out set of the first split.
    with pytest.raises(ValueError, match="NaN"):
        model.cross_validate([[np.nan], [1], [2], [3]], ["a", "b", "a", "b"],
                             cv=[([2, 3], [0, 1]), ([2, 3], [1])], verbose=False)


@pytest.mark.parametrize("kind", ["logistic_regression", "naive_bayes"])
def test_complete_sparse_folds_keep_the_fitted_classifier(kind):
    X = csr_matrix([[4, 0], [3, 0], [0, 3], [0, 4]])
    y = ["joy", "joy", "anger", "anger"]
    model = EmotionClassifier(kind)
    model.train(X, y, verbose=False)
    before = model.predict_proba(X)
    result = model.cross_validate(X, y, cv=2, verbose=False)
    np.testing.assert_array_equal(result["scores"], [1, 1])
    assert result["mean"] == 1
    assert result["std"] == 0
    np.testing.assert_array_equal(model.predict_proba(X), before)
