"""The CLI must fit its saved TF-IDF vectorizer only on training documents."""

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]


def test_analysis_vectorizer_does_not_learn_held_out_vocabulary(tmp_path):
    labels = ["happiness"] * 20 + ["sadness"] * 20
    train_indices, test_indices = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=42, stratify=labels
    )
    test_indices = set(test_indices)
    rows = [
        {
            "tweet_id": i,
            "sentiment": label,
            "content": f"commonword {'joyful' if label == 'happiness' else 'sorrowful'} "
            + ("heldoutword" if i in test_indices else "trainingword"),
        }
        for i, label in enumerate(labels)
    ]
    dataset = tmp_path / "fixture.csv"
    pd.DataFrame(rows).to_csv(dataset, index=False)
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_analysis.py"),
         "--data-path", str(dataset), "--output-dir", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stderr
    processed = pd.read_csv(tmp_path / "data" / "processed" / "processed_tweets.csv")
    assert len(processed) == len(labels)
    assert set(processed.index[processed.cleaned_text.str.contains("heldoutword")]) == test_indices
    with (tmp_path / "results" / "models" / "tfidf_vectorizer.pkl").open("rb") as f:
        vectorizer = pickle.load(f)

    # Independent oracle: vocabulary and IDF must be computed exclusively from
    # training rows with the pipeline's documented settings.
    expected = TfidfVectorizer(max_features=500, ngram_range=(1, 2), min_df=2,
                               stop_words="english")
    expected.fit(processed.loc[train_indices, "cleaned_text"])
    assert "heldoutword" not in vectorizer.vocabulary_
    assert "commonword" in vectorizer.vocabulary_
    np.testing.assert_array_equal(vectorizer.get_feature_names_out(), expected.get_feature_names_out())
    np.testing.assert_allclose(vectorizer.idf_, expected.idf_)
    held_out_matrix = vectorizer.transform(processed.loc[sorted(test_indices), "cleaned_text"])
    assert held_out_matrix.shape == (len(test_indices), len(expected.vocabulary_))
