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


@pytest.mark.parametrize("kind", ["logistic_regression", "naive_bayes"])
@pytest.mark.parametrize("trained", [False, True])
def test_unfitted_reload_keeps_the_current_state(kind, trained, tmp_path):
    import pickle

    X = np.array([[4, 0], [3, 1], [0, 4], [1, 3]])
    classifier = EmotionClassifier()
    if trained:
        classifier.train(X, [0, 0, 1, 1], verbose=False)
    previous = classifier.model
    path = tmp_path / "unfitted.pkl"
    path.write_bytes(pickle.dumps(EmotionClassifier(kind).model))
    with pytest.raises(ValueError, match="not fitted"):
        classifier.load_model(path)
    assert classifier.model is previous
    assert classifier.is_fitted is trained
    assert classifier.model_type == "logistic_regression"
    if trained:
        np.testing.assert_array_equal(classifier.predict(X), [0, 0, 1, 1])


@pytest.mark.parametrize("kind", ["logistic_regression", "naive_bayes"])
def test_refitting_a_loaded_model_invalidates_only_the_old_pairing(kind, tmp_path):
    import pickle
    from sklearn.feature_extraction.text import TfidfVectorizer
    from src.emotion_artifacts import load_emotion_pair

    words = ["bright joy", "bright joy", "lonely rain", "lonely rain"]
    labels = ["happiness", "happiness", "sadness", "sadness"]
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(words)
    classifier = EmotionClassifier(kind)
    classifier.train(X, labels, verbose=False)
    classifier.model.emotion_run_id_ = vectorizer.emotion_run_id_ = "original"
    path = tmp_path / "logistic_regression_model.pkl"
    classifier.save_model(path)
    (tmp_path / "tfidf_vectorizer.pkl").write_bytes(pickle.dumps(vectorizer))
    restored = EmotionClassifier()
    restored.load_model(path)
    with pytest.raises(ValueError):
        restored.train(X, labels[:-1], verbose=False)
    assert restored.model.emotion_run_id_ == "original"
    restored.train(X[:, ::-1], labels, verbose=False)
    restored.save_model(path)
    with pytest.raises(ValueError, match="different training runs"):
        load_emotion_pair(tmp_path)
