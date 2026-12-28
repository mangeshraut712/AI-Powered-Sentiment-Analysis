import numpy as np
import pytest

from src.models import EmotionClassifier


@pytest.mark.parametrize("saved", ["naive_bayes", "logistic_regression"])
@pytest.mark.parametrize("initial", ["naive_bayes", "logistic_regression"])
def test_evaluation_reports_the_loaded_estimator(saved, initial, tmp_path, capsys):
    X = np.array([[4, 0], [3, 1], [0, 4], [1, 3]])
    y = [0, 0, 1, 1]
    original = EmotionClassifier(saved)
    original.train(X, y, verbose=False)
    path = tmp_path / "classifier.pkl"
    original.save_model(path)

    restored = EmotionClassifier(initial)
    restored.load_model(path)
    np.testing.assert_array_equal(restored.predict(X), original.predict(X))
    np.testing.assert_allclose(restored.predict_proba(X), original.predict_proba(X))
    restored.evaluate(X, y)
    assert f"{saved.upper()} Evaluation Metrics:" in capsys.readouterr().out
    assert restored.model_type == saved


def test_unsupported_estimator_leaves_fitted_classifier_intact(tmp_path):
    import pickle
    from sklearn.svm import SVC

    X = np.array([[4, 0], [3, 1], [0, 4], [1, 3]])
    y = [0, 0, 1, 1]
    classifier = EmotionClassifier("naive_bayes")
    classifier.train(X, y, verbose=False)
    before = classifier.model
    predictions = classifier.predict(X)
    path = tmp_path / "other.pkl"
    path.write_bytes(pickle.dumps(SVC().fit(X, y)))

    with pytest.raises(ValueError, match="Unsupported model type: SVC"):
        classifier.load_model(path)

    assert classifier.model is before
    assert classifier.model_type == "naive_bayes"
    np.testing.assert_array_equal(classifier.predict(X), predictions)
