import numpy as np
import pandas as pd

from src import data_loader
from src.feature_engineering import create_tfidf_features
from src.preprocessing import preprocess_pipeline


def test_first_save_creates_processed_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, "__file__", str(tmp_path / "src" / "data_loader.py"))
    data_loader.save_processed_data(pd.DataFrame({"cleaned_text": ["bright"]}))
    assert (tmp_path / "data/processed/processed_tweets.csv").is_file()


def test_empty_tweet_keeps_its_position_and_features(tmp_path):
    frame = preprocess_pipeline(
        pd.DataFrame({
            "content": ["bright stars", "@user", "bright clouds"],
            "sentiment": ["love", "neutral", "sadness"],
        }),
        add_textblob=False,
        verbose=False,
    )
    path = tmp_path / "processed.csv"
    data_loader.save_processed_data(frame, filename=path)
    restored = data_loader.load_dataset(path, verbose=False)
    assert restored["cleaned_text"].tolist() == ["bright stars", "", "bright clouds"]
    assert restored["sentiment"].tolist() == frame["sentiment"].tolist()
    before, _, names = create_tfidf_features(frame)
    after, _, reloaded_names = create_tfidf_features(restored)
    np.testing.assert_array_equal(names, reloaded_names)
    np.testing.assert_array_equal(before.toarray(), after.toarray())
    assert after[1].nnz == 0


def test_cleaned_text_preserves_literal_tokens_without_changing_missing_metadata(tmp_path):
    path = tmp_path / "tokens.csv"
    path.write_text("cleaned_text,metadata\nNA,NA\n001,\nnull,ok\n", encoding="utf-8")
    restored = data_loader.load_dataset(path, verbose=False)
    assert restored["cleaned_text"].tolist() == ["NA", "001", "null"]
    assert restored["metadata"].isna().tolist() == [True, True, False]


def test_cleaned_text_tracks_inferred_index_rows_in_file_order(tmp_path):
    path = tmp_path / "indexed.csv"
    path.write_text(
        "cleaned_text,sentiment\n2,NA,love\n0,001,sadness\n2,,neutral\n",
        encoding="utf-8",
    )
    restored = data_loader.load_dataset(path, verbose=False)
    assert restored.index.tolist() == [2, 0, 2]
    assert restored["cleaned_text"].tolist() == ["NA", "001", ""]
    assert restored["sentiment"].tolist() == ["love", "sadness", "neutral"]


def test_raw_and_cleaned_tweet_text_survive_csv_inference_together(tmp_path):
    path = tmp_path / "text.csv"
    path.write_text(
        "content,cleaned_text,sentiment,metadata\nNA,na,love,NA\n001,001,sadness,2\nnull,null,neutral,\n",
        encoding="utf-8",
    )
    frame = data_loader.load_dataset(path, verbose=False)
    assert frame["content"].tolist() == ["NA", "001", "null"]
    assert frame["cleaned_text"].tolist() == ["na", "001", "null"]
    assert frame["metadata"].isna().tolist() == [True, False, True]
