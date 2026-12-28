import numpy as np
import pytest

from scipy.sparse import csr_matrix

from src.models import EmotionClassifier, compare_models, train_test_split_data


@pytest.mark.parametrize(
    "kind, params",
    [
        ("logistic_regression", {"C": 0.4, "warm_start": True}),
        ("naive_bayes", {"alpha": 0.3}),
    ],
)
def test_failed_refit_preserves_predictions_and_probability_columns(kind, params):
    X = np.array([[4, 0], [3, 0], [0, 4], [0, 3]])
    model = EmotionClassifier(kind, **params)
    model.train(X, ["love", "love", "anger", "anger"], verbose=False)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    labels = model.model.classes_.copy()

    # Logistic regression rejects a single class. MultinomialNB rejects
    # negative counts after it has already recorded the new class labels.
    invalid = X if kind == "logistic_regression" else -X
    with pytest.raises(ValueError):
        model.train(invalid, ["worry"] * len(X), verbose=False)

    np.testing.assert_array_equal(model.model.classes_, labels)
    np.testing.assert_array_equal(model.predict(X), predictions)
    np.testing.assert_allclose(model.predict_proba(X), probabilities)

    model.train(X, ["joy", "joy", "sadness", "sadness"], verbose=False)
    np.testing.assert_array_equal(model.model.classes_, ["joy", "sadness"])
    assert model.predict(X).tolist() == ["joy", "joy", "sadness", "sadness"]
    for key, value in params.items():
        assert model.model.get_params()[key] == value


def test_failed_first_fit_does_not_enable_prediction():
    model = EmotionClassifier()
    with pytest.raises(ValueError):
        model.train([[1], [2]], ["worry", "worry"], verbose=False)
    for predict in (model.predict, model.predict_proba):
        with pytest.raises(ValueError, match="trained"):
            predict([[1]])


@pytest.mark.parametrize("features", [list, np.asarray, csr_matrix])
def test_compare_models_accepts_split_features(features, capsys):
    rows = [[4, 0], [3, 0], [2, 0], [1, 0], [0, 4], [0, 3], [0, 2], [0, 1]]
    labels = ["joy"] * 4 + ["sad"] * 4
    split = train_test_split_data(features(rows), labels, test_size=0.5)
    results = compare_models(*split)
    assert set(results) == {"logistic_regression", "naive_bayes"}
    assert capsys.readouterr().out.count("Training set size: (4, 2)") == 2
    for result in results.values():
        assert result["metrics"]["accuracy"] == 1.0
