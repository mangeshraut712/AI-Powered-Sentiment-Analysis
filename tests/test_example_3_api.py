"""Exercise the API demo with local Flask and simulated responses."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "example_3_api.py"


def port_in_use(port=5001):
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def run_example(cwd):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run(
        [sys.executable, str(EXAMPLE)],
        cwd=cwd, capture_output=True, text=True, timeout=60, env=env,
    )


def test_example_reports_unreachable_api(tmp_path):
    if port_in_use():
        pytest.skip("port 5001 is already in use")
    result = run_example(tmp_path)

    assert result.returncode == 1
    assert "python src/app.py" in result.stdout
    assert "Traceback" not in result.stderr


def test_example_reads_real_api_responses(tmp_path):
    if port_in_use():
        pytest.skip("port 5001 is already in use")
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    (train_dir / "review-5-positive.txt").write_text("excellent wonderful amazing", encoding="utf-8")
    (train_dir / "review-1-negative.txt").write_text("awful terrible boring", encoding="utf-8")
    trained = subprocess.run(
        [sys.executable, str(ROOT / "cli.py"), "train", "--train-dir", "./train"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert trained.returncode == 0, trained.stderr

    server = subprocess.Popen(
        [sys.executable, str(ROOT / "src" / "app.py")],
        cwd=tmp_path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            if port_in_use():
                break
            time.sleep(0.25)
        result = run_example(tmp_path)
    finally:
        server.terminate()
        server.wait(timeout=10)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "Sentiment: 😊 POSITIVE" in result.stdout
    assert "😞 NEGATIVE" in result.stdout
    assert "Positive Documents: 1" in result.stdout
    assert "API Demo Complete!" in result.stdout


@pytest.mark.parametrize(
    "failed_call,status,body",
    [(None, 200, b"")] + [
        (call, status, body)
        for call in (0, 2, 4)
        for status, body in ((503, b'{"error":"unavailable"}'), (200, b"not JSON"))
    ],
)
def test_demo_reports_partial_failure_after_remaining_requests(
    monkeypatch, capsys, failed_call, status, body
):
    from examples import example_3_api as demo

    calls = []

    def respond(url, **kwargs):
        response = demo.requests.Response()
        response.status_code = 200
        if len(calls) == failed_call:
            response.status_code = status
            response._content = body
        elif url.endswith("/stats"):
            response._content = b'{"emotion_source":"project_snapshot"}'
        else:
            response._content = (
                b'{"sentiment":"Positive","sentiment_confidence":0.9,'
                b'"emotion":"Joy","emotion_confidence":0.8}'
            )
        calls.append(url)
        return response

    monkeypatch.setattr(demo.requests, "post", respond)
    monkeypatch.setattr(demo.requests, "get", respond)
    result = demo.main()
    output = capsys.readouterr().out

    assert calls == [f"{demo.BASE_URL}/api/analyze"] * 4 + [f"{demo.BASE_URL}/api/stats"]
    assert result == (0 if failed_call is None else 1)
    assert ("API Demo Complete!" in output) == (failed_call is None)
