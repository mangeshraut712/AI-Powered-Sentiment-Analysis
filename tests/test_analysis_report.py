"""Exercise the complete analysis report with small synthetic CSVs."""

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def analyze(directory, pairs, *, filtered=False):
    rows = [("happiness", "Bright JOY!!?"), ("sadness", "lonely rain")] * pairs
    if filtered:
        rows.insert(0, ("unmapped", "unrelated row"))
    source = directory / "sample.csv"
    pd.DataFrame(rows, columns=["sentiment", "content"]).to_csv(source, index=False)
    output = directory / "custom output"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_analysis.py"),
         "--data-path", str(source), "--output-dir", str(output)],
        cwd=directory, capture_output=True, text=True, check=True,
    )
    return result.stdout, output


@pytest.fixture(scope="module")
def filtered_run(tmp_path_factory):
    return analyze(tmp_path_factory.mktemp("analysis"), 20, filtered=True)


def test_preview_shows_both_versions_of_the_same_retained_row(filtered_run):
    report, _ = filtered_run
    examples = re.findall(r"Original: (.*?)\.\.\.\s+Cleaned:  (.*?)\.\.\.", report)
    assert len(examples) == 3
    for original, cleaned in examples:
        assert original.lower().rstrip("!?") == cleaned


def test_export_preserves_original_signals_and_normalized_lengths(filtered_run):
    _, output = filtered_run
    rows = pd.read_csv(output / "data/processed/processed_tweets.csv")
    assert len(rows) == 40
    for row in rows.itertuples():
        assert row.exclamation_count == row.content.count("!")
        assert row.question_count == row.content.count("?")
        assert row.uppercase_ratio == pytest.approx(
            sum(ch.isupper() for ch in row.content) / len(row.content)
        )
        assert row.char_count == len(row.cleaned_text)


def test_summary_uses_observed_counts_and_actual_output_directories(filtered_run):
    report, output = filtered_run
    assert "Original emotions: 3" in report
    assert "40 tweets analyzed" in report
    summary = report.split("Outputs saved to:")[-1]
    assert "--visualize" not in summary
    for folder in ("data/processed", "results/models", "results/metrics"):
        assert str(output / folder) in summary


def test_four_holdout_rows_still_reach_the_save_step(tmp_path):
    report, output = analyze(tmp_path, 10)
    assert "Original emotions: 2" in report
    assert report.count("Example ") == 4
    assert len(list((output / "results/models").glob("*.pkl"))) == 3


def test_original_signals_are_opt_in_and_missing_content_is_neutral():
    from src.feature_engineering import add_text_statistics

    frame = pd.DataFrame({"raw": ["WHY?", None], "cleaned_text": ["why", ""]})
    default = add_text_statistics(frame)
    observed = add_text_statistics(frame, original_column="raw")
    assert default["question_count"].tolist() == [0, 0]
    assert observed["question_count"].tolist() == [1, 0]
    assert observed["uppercase_ratio"].tolist() == [0.75, 0.0]
    assert observed["char_count"].tolist() == [3, 0]


def test_numeric_looking_tweets_reach_the_training_vocabulary(tmp_path):
    source = tmp_path / "codes.csv"
    source.write_text("sentiment,content\n" + "happiness,00123\nsadness,00456\n" * 10)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_analysis.py"),
         "--data-path", str(source), "--output-dir", str(tmp_path)],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    rows = pd.read_csv(tmp_path / "data/processed/processed_tweets.csv", dtype=str)
    assert rows["content"].tolist() == ["00123", "00456"] * 10
    assert rows["cleaned_text"].tolist() == rows["content"].tolist()


@pytest.mark.parametrize("tool", ["cli", "interactive", "demo"])
def test_predict_from_custom_analysis_directory(filtered_run, tmp_path, tool):
    _, output = filtered_run
    args = {
        "cli": [ROOT / "cli.py", "emotion", "--text", "bright joy"],
        "interactive": [ROOT / "scripts/predict.py"],
        "demo": [ROOT / "scripts/predict.py", "--demo"],
    }[tool]
    result = subprocess.run(
        [sys.executable, *args, "--models-dir", output / "results/models"],
        cwd=tmp_path, input="bright joy\nquit\n", capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if tool == "demo":
        assert result.stdout.count("Emotion:") == 7
    else:
        assert re.search(r"Emotion:\s+HAPPINESS", result.stdout)
    if tool == "cli":
        assert "2-Class" in result.stdout


def test_explicit_missing_directory_does_not_fall_back_to_working_directory(filtered_run):
    _, output = filtered_run
    result = subprocess.run(
        [sys.executable, ROOT / "cli.py", "emotion", "--text", "bright joy",
         "--models-dir", "missing"],
        cwd=output, capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert "missing" in result.stderr
    assert "Confidence:" not in result.stdout


def test_equal_holdout_scores_show_both_models_and_matching_examples(filtered_run):
    report, output = filtered_run
    scores = pd.read_csv(output / "results/metrics/model_comparison.csv", index_col=0)
    assert scores.loc["accuracy"].tolist() == [1.0, 1.0]
    assert report.count("Tie: Logistic Regression and Naive Bayes") == 2
    assert "Best model: Naive Bayes" not in report
    examples = report.split("Sample Predictions")[-1].split("STEP 9")[0].split("Example ")[1:]
    assert len(examples) == 5
    for example in examples:
        actual = re.search(r"Actual:\s+(\w+)", example).group(1)
        for model in scores.columns:
            assert f"{model}: {actual} ✅" in example


@pytest.mark.parametrize("winner", ["Logistic Regression", "Naive Bayes"])
def test_report_names_the_only_holdout_leader(tmp_path, monkeypatch, capsys, winner):
    from scripts import run_analysis

    source = tmp_path / "sample.csv"
    source.write_text("sentiment,content\n" + "happiness,bright joy\nsadness,lonely rain\n" * 10)
    monkeypatch.setattr(sys, "argv", ["run_analysis.py", "--data-path", str(source),
                                     "--output-dir", str(tmp_path)])

    def controlled_predictions(self, features):
        if self.model_type == winner.lower().replace(" ", "_"):
            return original(self, features)
        return ["sadness"] * features.shape[0]

    original = run_analysis.SentimentClassifier.predict
    monkeypatch.setattr(run_analysis.SentimentClassifier, "predict", controlled_predictions)
    assert run_analysis.main() == 0
    report = capsys.readouterr().out
    assert report.count(f"Highest holdout accuracy: 100.00% ({winner})") == 2
    assert report.count("❌") == 2
    assert report.count("✅", report.index("Sample Predictions"), report.index("STEP 9")) == 6


def run_custom_labels(tmp_path, labels):
    source = tmp_path / "imbalanced.csv"
    rows = [(label, "bright joy" if label == "happiness" else "lonely rain") for label in labels]
    pd.DataFrame(rows, columns=["sentiment", "content"]).to_csv(source, index=False)
    return subprocess.run(
        [sys.executable, ROOT / "scripts/run_analysis.py", "--data-path", source],
        cwd=tmp_path, capture_output=True, text=True,
    )


def test_report_discloses_emotions_missing_from_holdout(tmp_path):
    run = run_custom_labels(tmp_path, ["happiness"] * 18 + ["sadness"] * 2)
    assert run.returncode == 0, run.stderr
    assert "sadness: 2 training, 0 holdout" in run.stdout
    assert "Holdout coverage: 1 of 2 emotions" in run.stdout.split("Summary:")[-1]
    assert "No holdout examples for: sadness" in run.stderr


@pytest.mark.parametrize("labels, message", [
    (["happiness", "fun"] * 10, "at least two emotions after consolidation"),
    (["unknown"] * 10, "at least two emotions after consolidation"),
    (["happiness"] * 19 + ["sadness"], "at least two rows per emotion"),
    (["happiness", "sadness", "worry"] * 2, "holdout has 2 rows for 3 emotions"),
])
def test_invalid_consolidated_split_explains_how_to_fix_it(tmp_path, labels, message):
    run = run_custom_labels(tmp_path, labels)
    assert run.returncode == 1
    assert message in run.stderr
    assert "Traceback" not in run.stderr
    assert "STEP 6" not in run.stdout
    assert not (tmp_path / "results").exists()


def test_holdout_coverage_distinguishes_rows_without_known_terms(tmp_path):
    from sklearn.model_selection import train_test_split

    labels = ["happiness", "sadness"] * 10
    _, holdout = train_test_split(range(20), test_size=0.2, random_state=42, stratify=labels)
    source = tmp_path / "novel.csv"
    rows = [(label, "unseen vocabulary" if i in holdout else "common words")
            for i, label in enumerate(labels)]
    pd.DataFrame(rows, columns=["sentiment", "content"]).to_csv(source, index=False)
    run = subprocess.run(
        [sys.executable, ROOT / "scripts/run_analysis.py", "--data-path", source],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert run.returncode == 0, run.stderr
    assert "Holdout coverage: 2 of 2 emotions" in run.stdout
    assert "Holdout rows with known terms: 0 of 4" in run.stdout
    assert "4 holdout rows have no matching TF-IDF features" in run.stderr
    assert len(pd.read_csv(tmp_path / "data/processed/processed_tweets.csv")) == 20


@pytest.mark.parametrize("kind", ["empty", "stopwords", "unique"])
def test_empty_training_vocabulary_explains_the_required_input(tmp_path, kind):
    source = tmp_path / "input.csv"
    texts = {
        "empty": [""] * 20,
        "stopwords": ["the and"] * 20,
        "unique": [f"unique{i}" for i in range(20)],
    }[kind]
    pd.DataFrame({"sentiment": ["happiness", "sadness"] * 10, "content": texts}).to_csv(
        source, index=False
    )
    run = subprocess.run(
        [sys.executable, ROOT / "scripts/run_analysis.py", "--data-path", source],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert run.returncode == 1
    assert "at least two training documents" in run.stderr
    assert "Traceback" not in run.stderr
    assert "STEP 6" not in run.stdout
    assert not (tmp_path / "results").exists()


def test_repeated_cleaned_text_has_no_independent_score(filtered_run):
    report, _ = filtered_run
    assert "Holdout rows matching training text: 8 of 8" in report
    assert "No unseen cleaned text to score" in report


def test_overlap_diagnostic_separates_unseen_errors_from_full_metrics(tmp_path):
    from sklearn.model_selection import train_test_split

    labels = ["happiness", "sadness"] * 10
    _, holdout = train_test_split(range(20), test_size=0.2, random_state=42, stratify=labels)
    texts = ["bright joy", "lonely rain"] * 10
    for i in holdout[:2]:
        texts[i] = texts[i].upper() + "!"
    for i in holdout[2:]:
        texts[i] = "lonely rain novel" if i % 2 == 0 else "bright joy novel"
    source = tmp_path / "mixed.csv"
    pd.DataFrame({"sentiment": labels, "content": texts}).to_csv(source, index=False)
    run = subprocess.run(
        [sys.executable, ROOT / "scripts/run_analysis.py", "--data-path", source],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    scores = pd.read_csv(tmp_path / "results/metrics/model_comparison.csv", index_col=0)
    assert scores.loc["accuracy"].tolist() == [0.5, 0.5]
    assert "Holdout rows matching training text: 2 of 4" in run.stdout
    assert "Unseen cleaned text accuracy (2 rows): Logistic Regression 0.00%, Naive Bayes 0.00%" in run.stdout
    assert "overlap" in run.stderr.lower()
