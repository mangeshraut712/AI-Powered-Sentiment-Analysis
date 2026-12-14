"""Regression tests for scripts/predict.py.

The script used to print "run the full analysis to see prediction" and never
classify anything, ignored its own interactive mode (always ran the demo),
and looked for ``../results/models`` relative to the working directory, so the
documented ``python scripts/predict.py`` from the repo root could not find the
models written by ``scripts/run_analysis.py``.
"""

import importlib.util
import pickle
from pathlib import Path

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "predict.py"


@pytest.fixture()
def predict():
    spec = importlib.util.spec_from_file_location("predict_script", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def models_dir(tmp_path):
    texts = ["i love this", "so happy today", "i hate this", "so angry today"]
    labels = ["happiness", "happiness", "anger", "anger"]
    vectorizer = TfidfVectorizer().fit(texts)
    model = LogisticRegression().fit(vectorizer.transform(texts), labels)
    out = tmp_path / "models"
    out.mkdir()
    with open(out / "logistic_regression_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(out / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    return out


def test_models_dir_does_not_depend_on_the_working_directory(predict):
    assert predict.MODELS_DIR == REPO_ROOT / "results" / "models"


def test_predict_sentiment_returns_a_label_and_confidence(predict, models_dir):
    model, vectorizer = predict.load_model_and_vectorizer(models_dir)

    emotion, confidence = predict.predict_sentiment("I love this!", model, vectorizer)

    assert emotion == "happiness"
    assert 0.5 < confidence <= 1.0


def test_missing_models_exit_with_a_hint(predict, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        predict.load_model_and_vectorizer(tmp_path)

    assert exc.value.code == 1
    output = capsys.readouterr().out
    assert "From the repository root" in output
    assert "scripts/run_analysis.py" in output


def test_default_run_is_interactive_not_the_demo(predict, models_dir, monkeypatch, capsys):
    monkeypatch.setattr(predict, "load_model_and_vectorizer", lambda: _load(predict, models_dir))
    answers = iter(["I hate this", "", "quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    predict.main([])

    out = capsys.readouterr().out
    assert "ANGER" in out
    assert "Please enter some text" in out
    assert "Demo Predictions" not in out


def test_demo_flag_predicts_every_sample(predict, models_dir, monkeypatch, capsys):
    monkeypatch.setattr(predict, "load_model_and_vectorizer", lambda: _load(predict, models_dir))

    predict.main(["--demo"])

    out = capsys.readouterr().out
    assert out.count("Emotion:") == len(predict.SAMPLE_TEXTS)
    assert "Run full analysis" not in out


def _load(predict, models_dir):
    with open(models_dir / "logistic_regression_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(models_dir / "tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def test_ctrl_c_ends_interactive_mode_without_a_traceback(predict, models_dir, capsys):
    model, vectorizer = predict.load_model_and_vectorizer(models_dir)

    def interrupted(prompt=""):
        raise KeyboardInterrupt

    predict.interactive_mode(model, vectorizer, input_fn=interrupted)

    assert "Goodbye" in capsys.readouterr().out
