"""Load a trusted emotion classifier and its matching TF-IDF vocabulary."""

import pickle
from pathlib import Path


def load_emotion_pair(directory):
    directory = Path(directory)
    with (directory / "logistic_regression_model.pkl").open("rb") as stream:
        model = pickle.load(stream)
    with (directory / "tfidf_vectorizer.pkl").open("rb") as stream:
        vectorizer = pickle.load(stream)

    # Older exports lack run IDs. They can still be checked for dimensional fit.
    if getattr(model, "emotion_run_id_", None) != getattr(vectorizer, "emotion_run_id_", None):
        raise ValueError("Model and vectorizer are from different training runs. Restore both together.")
    if model.n_features_in_ != len(vectorizer.vocabulary_):
        raise ValueError("Model and vectorizer have different feature counts.")
    return model, vectorizer
