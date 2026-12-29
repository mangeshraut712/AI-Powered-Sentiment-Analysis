"""Exercise binary classification through the documented CLI."""
from pathlib import Path
import shlex
import subprocess
import sys


CLI = Path(__file__).resolve().parents[1] / "cli.py"


def run_cli(cwd, *args):
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_classify_explains_how_to_train_on_fresh_checkout(tmp_path):
    result = run_cli(tmp_path, "classify", "--text", "This product is awful.")

    assert result.returncode == 1
    assert "python cli.py train --train-dir ./train" in result.stderr
    assert "Traceback" not in result.stderr


def test_classify_loads_model_trained_by_cli(tmp_path):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    (train_dir / "review-5-positive.txt").write_text("excellent excellent", encoding="utf-8")
    (train_dir / "review-1-negative.txt").write_text("awful awful", encoding="utf-8")

    trained = run_cli(tmp_path, "train", "--train-dir", "./train")
    assert trained.returncode == 0, trained.stderr
    classified = run_cli(tmp_path, "classify", "--text", "excellent")
    assert classified.returncode == 0, classified.stderr
    assert "Sentiment:  POSITIVE" in classified.stdout


def test_missing_inputs_fail_instead_of_reporting_success(tmp_path):
    for args in (
        ("classify",), ("classify", "--file", "missing.txt"),
        ("train", "--train-dir", "missing"), ("evaluate", "--test-dir", "missing"),
        ("emotion", "--text", "hello"),
    ):
        result = run_cli(tmp_path, *args)
        assert result.returncode == 1, args
        assert "Traceback" not in result.stderr


def test_blank_records_fail_before_prediction(tmp_path):
    (tmp_path / "blank.txt").write_text("\n\t\n", encoding="utf-8")
    for args in (
        ("classify", "--text", " \t "),
        ("classify", "--file", "blank.txt"),
        ("emotion", "--text", "\u2003\n"),
    ):
        result = run_cli(tmp_path, *args)
        assert result.returncode == 1, args
        assert "No text provided" in result.stderr
        assert "Confidence:" not in result.stdout


def test_evaluate_requires_the_selected_model_before_scoring(tmp_path):
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    (reviews / "sample-5-good.txt").write_text("wonderful delightful", encoding="utf-8")
    (reviews / "sample-1-bad.txt").write_text("terrible disappointing", encoding="utf-8")
    model = ("--model-name", "sample")

    missing = run_cli(tmp_path, *model, "evaluate", "--test-dir", "reviews")
    assert missing.returncode == 1
    assert "--model-name=sample train" in missing.stderr
    assert "EVALUATION RESULTS" not in missing.stdout
    assert "Error evaluating" not in missing.stderr

    trained = run_cli(tmp_path, *model, "train", "--train-dir", "reviews")
    assert trained.returncode == 0, trained.stderr
    scored = run_cli(tmp_path, *model, "evaluate", "--test-dir", "reviews")
    assert scored.returncode == 0, scored.stderr
    assert "Total Samples: 2" in scored.stdout
    assert "Accuracy:  100.00%" in scored.stdout

    # A measured zero is a valid result when reviews were actually scored.
    (reviews / "sample-5-good.txt").write_text("terrible disappointing", encoding="utf-8")
    (reviews / "sample-1-bad.txt").write_text("wonderful delightful", encoding="utf-8")
    inverted = run_cli(tmp_path, *model, "evaluate", "--test-dir", "reviews")
    assert inverted.returncode == 0, inverted.stderr
    assert "Accuracy:  0.00%" in inverted.stdout
    assert "Total Samples: 2" in inverted.stdout


def test_evaluate_rejects_empty_test_set_after_training(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    (train / "a-5-good.txt").write_text("excellent", encoding="utf-8")
    (train / "b-1-bad.txt").write_text("awful", encoding="utf-8")
    trained = run_cli(tmp_path, "train")
    assert trained.returncode == 0, trained.stderr
    (tmp_path / "test").mkdir()
    result = run_cli(tmp_path, "evaluate")
    assert result.returncode == 1
    assert "No labeled reviews" in result.stderr
    assert "EVALUATION RESULTS" not in result.stdout


def test_evaluate_requires_a_directory(tmp_path):
    (tmp_path / "reviews.txt").write_text("excellent", encoding="utf-8")
    for path in ("reviews.txt", "missing"):
        result = run_cli(tmp_path, "evaluate", "--test-dir", path)
        assert result.returncode == 1
        assert "Test directory not found" in result.stderr
        assert "Traceback" not in result.stderr
        assert "EVALUATION RESULTS" not in result.stdout


def test_evaluation_training_hint_works_for_option_like_names(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    (train / "a-5-good.txt").write_text("excellent", encoding="utf-8")
    (train / "b-1-bad.txt").write_text("awful", encoding="utf-8")
    for name in ("-sample", "-sample with spaces"):
        args = (f"--model-name={name}", "evaluate", "--test-dir", "train")
        missing = run_cli(tmp_path, *args)
        assert missing.returncode == 1
        hint = missing.stderr.split("Run '", 1)[1].split("' first.", 1)[0]
        command = shlex.split(hint)
        assert command[:2] == ["python", "cli.py"]
        trained = run_cli(tmp_path, *command[2:])
        assert trained.returncode == 0, trained.stderr
        assert run_cli(tmp_path, *args).returncode == 0


def test_blank_review_cannot_supply_a_missing_class(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    (train / "a-5-good.txt").write_text("excellent", encoding="utf-8")
    bad = train / "b-1-bad.txt"
    bad.write_text(" \t\n", encoding="utf-8")
    rejected = run_cli(tmp_path, "train")
    assert rejected.returncode == 1, rejected.stdout
    assert "both positive and negative" in rejected.stderr


def test_blank_reviews_cannot_inflate_accuracy(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    (train / "a-5-good.txt").write_text("excellent", encoding="utf-8")
    (train / "b-1-bad.txt").write_text("awful", encoding="utf-8")
    trained = run_cli(tmp_path, "train")
    assert trained.returncode == 0, trained.stderr
    test = tmp_path / "test"
    test.mkdir()
    (test / "a-1-empty.txt").write_bytes(b"")
    (test / "b-1-space.txt").write_text("\t\n", encoding="utf-8")
    empty = run_cli(tmp_path, "evaluate")
    assert empty.returncode == 1, empty.stdout
    assert "EVALUATION RESULTS" not in empty.stdout

    (test / "c-5-new.txt").write_text("unseen", encoding="utf-8")
    mixed = run_cli(tmp_path, "evaluate")
    assert mixed.returncode == 0, mixed.stderr
    assert "Total Samples: 1" in mixed.stdout
    assert "Accuracy:  0.00%" in mixed.stdout
    assert "Skipping blank review" in mixed.stderr


def test_stats_requires_the_selected_model_and_reports_trained_counts(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    (train / "a-5-good.txt").write_text("excellent excellent", encoding="utf-8")
    (train / "b-1-bad.txt").write_text("awful", encoding="utf-8")
    trained = run_cli(tmp_path, "train")
    assert trained.returncode == 0, trained.stderr

    name = "--model-name=-test run"
    missing = run_cli(tmp_path, name, "stats")
    assert missing.returncode == 1
    assert "MODEL STATISTICS" not in missing.stdout
    assert "No trained binary model" in missing.stderr
    assert shlex.quote(name) in missing.stderr

    stats = run_cli(tmp_path, "stats", "--top-n", "1")
    assert stats.returncode == 0, stats.stderr
    assert "Positive Documents: 1" in stats.stdout
    assert "Negative Documents: 1" in stats.stdout
    assert "excellent" in stats.stdout and "awful" in stats.stdout
