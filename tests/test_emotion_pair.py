"""Exercise independent training runs with equally wide but different vocabularies."""

import importlib.util
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    outputs = []
    for negative in ("lonely rain", "angry blue"):
        directory = tmp_path_factory.mktemp("training")
        source = directory / "sample.csv"
        source.write_text("sentiment,content\n" + f"happiness,bright joy\nsadness,{negative}\n" * 10)
        subprocess.run(
            [sys.executable, ROOT / "scripts/run_analysis.py", "--data-path", source],
            cwd=directory, capture_output=True, text=True, check=True,
        )
        outputs.append(directory / "results/models")
    return outputs


def test_prediction_commands_reject_crossed_runs(runs, tmp_path):
    first, second = runs
    pair = shutil.copytree(first, tmp_path / "mixed")
    shutil.copy(second / "tfidf_vectorizer.pkl", pair)
    for command in ([ROOT / "cli.py", "emotion", "--text", "bright joy"],
                    [ROOT / "scripts/predict.py"]):
        result = subprocess.run(
            [sys.executable, *command, "--models-dir", pair], cwd=tmp_path,
            input="bright joy\nquit\n", capture_output=True, text=True,
        )
        assert result.returncode == 1, result.stdout
        assert "different training runs" in result.stdout + result.stderr
        assert "Emotion:" not in result.stdout


def test_api_keeps_last_working_pair_after_failed_reload(runs, tmp_path, monkeypatch):
    first, second = runs
    pair = shutil.copytree(first, tmp_path / "results/models")
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location("pair_api", ROOT / "src/app.py")
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    client = api.app.test_client()

    def emotion():
        return client.post("/api/analyze", json={"text": "bright joy"}).get_json()["emotion"]

    assert emotion() == "happiness"
    shutil.copy(second / "tfidf_vectorizer.pkl", pair)
    api.load_models()
    assert emotion() == "happiness"

    cold = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cold)
    assert cold.app.test_client().get("/health").get_json()["emotion_loaded"] is False


def test_legacy_pairs_check_width_and_reject_one_sided_run_ids(runs, tmp_path):
    from src.emotion_artifacts import load_emotion_pair

    pair = shutil.copytree(runs[0], tmp_path / "legacy")
    model, vectorizer = load_emotion_pair(pair)
    del model.emotion_run_id_
    (pair / "logistic_regression_model.pkl").write_bytes(pickle.dumps(model))
    with pytest.raises(ValueError, match="different training runs"):
        load_emotion_pair(pair)
    del vectorizer.emotion_run_id_
    path = pair / "tfidf_vectorizer.pkl"
    path.write_bytes(pickle.dumps(vectorizer))
    load_emotion_pair(pair)
    vectorizer.fit(["smaller vocabulary"] * 2)
    path.write_bytes(pickle.dumps(vectorizer))
    with pytest.raises(ValueError, match="feature counts"):
        load_emotion_pair(pair)
