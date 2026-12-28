import importlib
import json
import sys

import pytest


REQUEST_BODY_LIMIT_BYTES = 128 * 1024


class StubBinaryClassifier:
    """Avoid loading a trained model while exercising the Flask route."""

    def __init__(self):
        self.total_words = 2
        self.classify_calls = []

    def classify(self, text):
        self.classify_calls.append(text)
        return "positive", 0.9


@pytest.fixture
def api_module(monkeypatch):
    import src.models

    monkeypatch.setattr(src.models, "BinaryClassifier", StubBinaryClassifier)
    sys.modules.pop("src.app", None)
    module = importlib.import_module("src.app")
    module.app.config.update(TESTING=True)
    yield module
    sys.modules.pop("src.app", None)


@pytest.fixture
def client(api_module):
    return api_module.app.test_client()


def json_body_with_size(size):
    payload = {"text": "ok", "ignored": ""}
    encoded = json.dumps(payload).encode("utf-8")
    payload["ignored"] = "x" * (size - len(encoded))
    encoded = json.dumps(payload).encode("utf-8")
    assert len(encoded) == size
    return encoded


@pytest.mark.parametrize("body", ["null", "[]", '"sentiment"'])
def test_analyze_rejects_json_values_other_than_an_object(client, body):
    response = client.post("/api/analyze", data=body, content_type="application/json")

    assert response.status_code == 400
    assert response.is_json
    assert response.get_json() == {"error": "JSON body must be an object"}


def test_analyze_rejects_a_non_json_content_type(client):
    response = client.post(
        "/api/analyze",
        data='{"text": "A good day"}',
        content_type="text/plain",
    )

    assert response.status_code == 415
    assert response.is_json
    assert response.get_json() == {"error": "Content-Type must be application/json"}


def test_analyze_returns_json_for_malformed_json(client):
    response = client.post("/api/analyze", data="{", content_type="application/json")

    assert response.status_code == 400
    assert response.is_json
    assert response.get_json() == {"error": "JSON body must be an object"}


def test_analyze_returns_json_for_an_empty_json_body(client):
    response = client.post("/api/analyze", data="", content_type="application/json")

    assert response.status_code == 400
    assert response.is_json
    assert response.get_json() == {"error": "JSON body must be an object"}


@pytest.mark.parametrize("payload", [{}, {"text": ""}])
def test_analyze_rejects_missing_or_empty_text(client, payload):
    response = client.post("/api/analyze", json=payload)

    assert response.status_code == 400
    assert response.is_json
    assert response.get_json() == {"error": "No text provided"}


@pytest.mark.parametrize("text", [None, 123, False, ["not", "text"]])
def test_analyze_rejects_non_string_text(client, text):
    response = client.post("/api/analyze", json={"text": text})

    assert response.status_code == 400
    assert response.is_json
    assert response.get_json() == {"error": "Text must be a string"}


def test_analyze_rejects_whitespace_only_text(client):
    response = client.post("/api/analyze", json={"text": " \t\n "})

    assert response.status_code == 400
    assert response.is_json
    assert response.get_json() == {"error": "No text provided"}


def test_analyze_rejects_text_longer_than_ten_thousand_characters(client):
    response = client.post("/api/analyze", json={"text": "a" * 10_001})

    assert response.status_code == 413
    assert response.is_json
    assert response.get_json() == {
        "error": "Text exceeds maximum length of 10000 characters"
    }


def test_analyze_accepts_text_at_the_maximum_length(client):
    response = client.post("/api/analyze", json={"text": "a" * 10_000})

    assert response.status_code == 200


def test_analyze_accepts_request_body_at_the_size_limit(api_module, client):
    response = client.post(
        "/api/analyze",
        data=json_body_with_size(REQUEST_BODY_LIMIT_BYTES),
        content_type="application/json",
    )

    assert response.status_code == 200
    assert api_module.binary_clf.classify_calls == ["ok"]


def test_analyze_rejects_an_oversized_ignored_field_before_classifying(api_module, client):
    response = client.post(
        "/api/analyze",
        data=json_body_with_size(REQUEST_BODY_LIMIT_BYTES + 1),
        content_type="application/json",
    )

    assert response.status_code == 413
    assert response.is_json
    assert response.get_json() == {"error": "Request body exceeds maximum size of 128 KiB"}
    assert response.headers["Access-Control-Allow-Origin"] == "*"
    assert api_module.binary_clf.classify_calls == []


def test_analyze_accepts_valid_unicode_text(api_module, client):
    text = "Café très bien 😀"

    response = client.post("/api/analyze", json={"text": text})

    assert response.status_code == 200
    assert api_module.binary_clf.classify_calls == [text]


def test_analyze_accepts_maximum_length_unicode_text_under_request_limit(api_module, client):
    text = "😀" * 10_000
    body = json.dumps({"text": text}).encode("utf-8")

    assert len(body) < REQUEST_BODY_LIMIT_BYTES

    response = client.post("/api/analyze", data=body, content_type="application/json")

    assert response.status_code == 200
    assert api_module.binary_clf.classify_calls == [text]


def test_analyze_returns_results_for_valid_text(client):
    response = client.post("/api/analyze", json={"text": "A good day"})

    assert response.status_code == 200
    assert response.get_json() == {
        "sentiment": "Positive",
        "sentiment_confidence": 0.9,
        "emotion": "System Not Ready",
        "emotion_confidence": 0.0,
    }


def test_health_and_analysis_preserve_unavailable_model_fallback(api_module, client):
    api_module.binary_clf = None
    api_module.emotion_model = None
    api_module.emotion_vectorizer = None

    health = client.get("/health")
    analysis = client.post("/api/analyze", json={"text": "A good day"})

    assert health.get_json() == {
        "status": "healthy",
        "binary_loaded": False,
        "emotion_loaded": False,
    }
    assert analysis.status_code == 200
    assert analysis.get_json() == {
        "sentiment": "Error",
        "sentiment_confidence": 0.0,
        "emotion": "System Not Ready",
        "emotion_confidence": 0.0,
    }


def test_binary_readiness_before_and_after_training(api_module, client, tmp_path, monkeypatch):
    from src.models.binary import SentimentClassifier

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(api_module, "BinaryClassifier", SentimentClassifier)
    api_module.load_models()
    assert client.get("/health").get_json()["binary_loaded"] is False
    assert "binary" not in client.get("/api/stats").get_json()
    missing = client.post("/api/analyze", json={"text": "wonderful"}).get_json()
    assert missing["sentiment"] == "Error"
    assert missing["sentiment_confidence"] == 0.0

    train = tmp_path / "train"
    train.mkdir()
    (train / "r-5-good.txt").write_text("wonderful", encoding="utf-8")
    (train / "r-1-bad.txt").write_text("terrible", encoding="utf-8")
    SentimentClassifier(load_existing=False).train(train)
    api_module.load_models()
    assert client.get("/health").get_json()["binary_loaded"] is True
    assert client.get("/api/stats").get_json()["binary"]["positive_docs"] == 1
    ready = client.post("/api/analyze", json={"text": "wonderful"}).get_json()
    assert ready["sentiment"] == "Positive"
    assert ready["sentiment_confidence"] == pytest.approx(2 / 3)


def test_binary_prediction_error_keeps_emotion_result(api_module, client):
    from unittest.mock import Mock

    api_module.binary_clf.classify = Mock(side_effect=ValueError("prediction failed"))
    api_module.emotion_vectorizer = Mock()
    api_module.emotion_model = Mock()
    api_module.emotion_model.predict.return_value = ["joy"]
    api_module.emotion_model.predict_proba.return_value = [[0.8, 0.2]]
    response = client.post("/api/analyze", json={"text": "wonderful"})
    assert response.get_json() == {
        "sentiment": "Error", "sentiment_confidence": 0.0,
        "emotion": "joy", "emotion_confidence": 0.8,
    }
