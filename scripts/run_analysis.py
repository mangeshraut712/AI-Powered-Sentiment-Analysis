#!/usr/bin/env python3
"""
Complete Sentiment Analysis Demo
=================================

This script runs a complete sentiment analysis pipeline demonstrating all
features of the DSCI-521 project.
"""

import sys
import argparse
from math import ceil
import os
import shutil
from tempfile import mkdtemp
from uuid import uuid4
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import pickle

# Import our modules
from src.data_loader import load_dataset, get_dataset_info, save_processed_data
from src.preprocessing import preprocess_pipeline, clean_text
from src.feature_engineering import (
    create_tfidf_features, 
    extract_keywords,
    add_text_statistics
)
from src.models import (
    EmotionClassifier as SentimentClassifier, 
    train_test_split_data,
    compare_models
)
from src.visualization import (
    plot_sentiment_distribution,
    plot_word_cloud,
    plot_confusion_matrix,
    plot_model_comparison
)

def print_section(title):
    """Print a formatted section header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)

HOLDOUT_FRACTION = 0.2
OUTPUT_DIRS = ("data/processed", "results/models", "results/metrics")


def ensure_output_dirs(base=Path(".")):
    """Create the save-step directories, which a fresh checkout does not track."""
    for rel in OUTPUT_DIRS:
        (Path(base) / rel).mkdir(parents=True, exist_ok=True)


def save_outputs(output_dir, writers):
    """Finish all writes before publishing, and roll back failed replacements."""
    staged = Path(mkdtemp(prefix=".analysis-", dir=output_dir))
    keep_backup = False
    published = []
    try:
        for target, write in writers.items():
            relative = target.relative_to(output_dir)
            pending = staged / relative
            pending.parent.mkdir(parents=True, exist_ok=True)
            write(pending)
            if target.exists():
                backup = staged / "previous" / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup)

        try:
            for target in writers:
                os.replace(staged / target.relative_to(output_dir), target)
                published.append(target)
        except BaseException:
            keep_backup = True
            failed = []
            for target in reversed(published):
                relative = target.relative_to(output_dir)
                backup = staged / "previous" / relative
                try:
                    if backup.exists():
                        os.replace(backup, target)
                    else:
                        os.replace(target, staged / relative)
                except OSError:
                    failed.append(str(relative))
            if failed:
                raise OSError(f"Rollback failed for {failed}. Recovery files retained in {staged}")
            keep_backup = False
            raise
    finally:
        if not keep_backup:
            shutil.rmtree(staged)


def main():
    """Run the complete analysis pipeline."""
    
    print("\n" + "🚀 DSCI-521 Sentiment Analysis - Complete Demo".center(70))
    print("="*70)
    
    # ========================================================================
    # STEP 1: Load Data
    # ========================================================================
    print_section("STEP 1: Loading Dataset")
    
    parser = argparse.ArgumentParser(description='Train and evaluate emotion models')
    parser.add_argument('--data-path', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path.cwd())
    args = parser.parse_args()
    data_path = args.data_path.resolve() if args.data_path else None
    output_dir = args.output_dir.resolve()
    output_path = output_dir / "data/processed/processed_tweets.csv"
    lr_model_path = output_dir / "results/models/logistic_regression_model.pkl"
    nb_model_path = output_dir / "results/models/naive_bayes_model.pkl"
    vectorizer_path = output_dir / "results/models/tfidf_vectorizer.pkl"
    metrics_path = output_dir / Path('results/metrics/model_comparison.csv')
    keywords_path = output_dir / Path('results/metrics/keywords_by_emotion.csv')
    destinations = (output_path, lr_model_path, nb_model_path, vectorizer_path,
                    metrics_path, keywords_path)
    if data_path and any(data_path == path.resolve() for path in destinations):
        raise ValueError("An export would overwrite the input CSV. Choose another --output-dir.")

    df = load_dataset(filepath=data_path, verbose=False)
    print(f"✅ Dataset loaded: {df.shape[0]} tweets, {df.shape[1]} columns")
    
    missing_columns = {"sentiment", "content"}.difference(df.columns)
    if missing_columns:
        print("Missing CSV columns: " + ", ".join(sorted(missing_columns)), file=sys.stderr)
        return 1

    # Show basic info
    info = get_dataset_info(df)
    print(f"\n📊 Dataset Statistics:")
    print(f"   - Total tweets: {info['shape'][0]:,}")
    print(f"   - Columns: {', '.join(info['columns'])}")
    print(f"   - Unique emotions: {len(info['sentiment_counts'])}")
    print(f"   - Memory usage: {info['memory_usage']:.2f} MB")
    
    print(f"\n🎭 Emotion Distribution:")
    for emotion, count in sorted(info['sentiment_counts'].items(), 
                                 key=lambda x: x[1], reverse=True):
        print(f"   - {str(emotion):15s}: {count:5,} tweets")
    
    # ========================================================================
    # STEP 2: Preprocess Data
    # ========================================================================
    print_section("STEP 2: Preprocessing Text Data")
    
    print("🧹 Cleaning text and consolidating emotions...")
    df_clean = preprocess_pipeline(
        df, 
        text_column='content',
        sentiment_column='sentiment',
        consolidate=True,
        add_textblob=True,
        verbose=False
    )
    
    print(f"✅ Preprocessing complete!")
    print(f"   - Original emotions: {len(info['sentiment_counts'])}")
    print(f"   - Consolidated emotions: {df_clean['sentiment'].nunique()}")
    print(f"   - Tweets after filtering: {len(df_clean):,}")
    
    counts = df_clean["sentiment"].value_counts().sort_index()
    if len(counts) < 2:
        print("Provide at least two emotions after consolidation. Check the sentiment labels.", file=sys.stderr)
        return 1
    rare = counts[counts < 2].index
    if len(rare):
        print("Provide at least two rows per emotion. Add examples for: " + ", ".join(rare), file=sys.stderr)
        return 1
    holdout_size = ceil(len(df_clean) * HOLDOUT_FRACTION)
    if holdout_size < len(counts):
        print(f"The holdout has {holdout_size} rows for {len(counts)} emotions. "
              "Add more labeled rows before training.", file=sys.stderr)
        return 1

    # Show sample cleaned text
    print(f"\n📝 Sample Cleaned Text:")
    sample_idx = df_clean.sample(min(3, len(df_clean)), random_state=42).index
    for idx in sample_idx:
        original = str(df_clean.loc[idx, 'content'])[:60]
        cleaned = df_clean.loc[idx, 'cleaned_text'][:60]
        emotion = df_clean.loc[idx, 'sentiment']
        print(f"\n   Emotion: {emotion}")
        print(f"   Original: {original}...")
        print(f"   Cleaned:  {cleaned}...")
    
    # ========================================================================
    # STEP 3: Exploratory Data Analysis
    # ========================================================================
    print_section("STEP 3: Exploratory Data Analysis")
    
    # Add text statistics
    print("📊 Computing text statistics...")
    df_clean = add_text_statistics(df_clean, original_column='content')
    
    # Show statistics
    print(f"\n📈 Text Statistics Summary:")
    stats_cols = ['char_count', 'word_count', 'avg_word_length']
    for col in stats_cols:
        if col in df_clean.columns:
            print(f"   - {col:20s}: mean={df_clean[col].mean():.2f}, "
                  f"median={df_clean[col].median():.2f}")
    
    # Extract keywords
    print(f"\n🔑 Extracting top keywords per emotion...")
    keywords = extract_keywords(df_clean, top_n=5, method='frequency')
    
    print(f"\n💬 Top Keywords by Emotion:")
    for emotion, words in sorted(keywords.items()):
        print(f"   - {emotion:15s}: {', '.join(words[:5])}")
    
    # ========================================================================
    # STEP 4: Train-Test Split
    # ========================================================================
    print_section("STEP 4: Splitting Data")

    # Split documents before fitting vocabulary or inverse document frequencies.
    train_df, test_df, y_train, y_test = train_test_split_data(
        df_clean, df_clean['sentiment'], test_size=HOLDOUT_FRACTION, random_state=42
    )
    print(f"✅ Data split complete!")
    print(f"   - Training set: {len(train_df):,} samples ({len(train_df)/len(df_clean)*100:.1f}%)")
    print(f"   - Test set:     {len(test_df):,} samples ({len(test_df)/len(df_clean)*100:.1f}%)")

    # Stratification is approximate. Rare emotions can round down to zero.
    held_out = y_test.value_counts().reindex(counts.index, fill_value=0)
    for label, total in counts.items():
        print(f"   - {label}: {total - held_out[label]} training, {held_out[label]} holdout")
    missing = held_out[held_out == 0].index
    if len(missing):
        print("No holdout examples for: " + ", ".join(missing), file=sys.stderr)

    # ========================================================================
    # STEP 5: Feature Engineering
    # ========================================================================
    print_section("STEP 5: Feature Engineering")

    print("🔧 Creating TF-IDF features from training documents...")
    try:
        X_train, vectorizer, feature_names = create_tfidf_features(
            train_df,
            max_features=500,
            ngram_range=(1, 2),
            min_df=2
        )
    except ValueError as exc:
        if not str(exc).lower().startswith(("empty vocabulary", "after pruning, no terms remain")):
            raise
        print("No usable TF-IDF vocabulary. Provide a non-stopword term that survives "
              "cleaning in at least two training documents.", file=sys.stderr)
        return 1
    X_test = vectorizer.transform(test_df['cleaned_text'])
    # Keep the full holdout in the metrics, including all-zero feature rows.
    recognized = np.count_nonzero(np.diff(X_test.tocsr().indptr))
    unmatched = len(test_df) - recognized
    if unmatched:
        subject = "row has" if unmatched == 1 else "rows have"
        print(f"{unmatched} holdout {subject} no matching TF-IDF features. "
              "All rows remain in the evaluation.", file=sys.stderr)

    print(f"✅ Features created!")
    print(f"   - Training feature matrix shape: {X_train.shape}")
    print(f"   - Test feature matrix shape: {X_test.shape}")
    print(f"   - Number of features: {len(feature_names)}")
    print(f"   - Feature type: TF-IDF (unigrams + bigrams)")
    print(f"   - Sample features: {', '.join(feature_names[:5])}")

    # ========================================================================
    # STEP 6: Model Training
    # ========================================================================
    print_section("STEP 6: Training Machine Learning Models")
    
    print("\n🤖 Training Logistic Regression...")
    lr_classifier = SentimentClassifier(model_type='logistic_regression')
    lr_classifier.train(X_train, y_train, verbose=False)
    print("✅ Logistic Regression trained!")
    
    print("\n🤖 Training Naive Bayes...")
    nb_classifier = SentimentClassifier(model_type='naive_bayes')
    nb_classifier.train(X_train, y_train, verbose=False)
    print("✅ Naive Bayes trained!")
    
    # ========================================================================
    # STEP 7: Model Evaluation
    # ========================================================================
    print_section("STEP 7: Evaluating Models")
    
    print("\n📊 Logistic Regression Performance:")
    lr_metrics = lr_classifier.evaluate(X_test, y_test, verbose=False)
    for metric, value in lr_metrics.items():
        print(f"   - {metric.capitalize():15s}: {value:.4f} ({value*100:.2f}%)")
    
    print("\n📊 Naive Bayes Performance:")
    nb_metrics = nb_classifier.evaluate(X_test, y_test, verbose=False)
    for metric, value in nb_metrics.items():
        print(f"   - {metric.capitalize():15s}: {value:.4f} ({value*100:.2f}%)")
    
    # Compare models
    print("\n🏆 Model Comparison:")
    comparison = pd.DataFrame({
        'Logistic Regression': lr_metrics,
        'Naive Bayes': nb_metrics
    }).T
    print(comparison.to_string())
    
    best_accuracy = comparison["accuracy"].max()
    leaders = comparison.index[comparison["accuracy"] == best_accuracy].tolist()
    outcome = leaders[0] if len(leaders) == 1 else "Tie: " + " and ".join(leaders)
    print(f"\nHighest holdout accuracy: {best_accuracy:.2%} ({outcome})")

    predictions = {
        'Logistic Regression': lr_classifier.predict(X_test),
        'Naive Bayes': nb_classifier.predict(X_test),
    }
    # Compare cleaned strings before vocabulary pruning, regardless of label.
    seen = test_df["cleaned_text"].isin(train_df["cleaned_text"]).to_numpy()
    unseen_count = int((~seen).sum())
    overlap_report = f"Holdout rows matching training text: {seen.sum()} of {len(test_df)}"
    if seen.any():
        print("Training and holdout texts overlap after cleaning. "
              "Full metrics include repeated rows.", file=sys.stderr)
    if not unseen_count:
        overlap_report += "\n   - No unseen cleaned text to score"
    elif seen.any():
        expected = y_test.to_numpy()[~seen]
        scores = [
            f"{name} {np.mean(np.asarray(labels)[~seen] == expected):.2%}"
            for name, labels in predictions.items()
        ]
        unit = "row" if unseen_count == 1 else "rows"
        overlap_report += (f"\n   - Unseen cleaned text accuracy ({unseen_count} {unit}): "
                           + ", ".join(scores))

    # Compare predictions for the same reproducible sample of held-out rows.
    print_section("STEP 8: Making Predictions")
    print("\n🔮 Sample Predictions:")
    sample_indices = np.random.default_rng(42).choice(len(y_test), min(5, len(y_test)), replace=False)
    for i, idx in enumerate(sample_indices):
        actual = y_test.iloc[idx]
        text = test_df.iloc[idx]['cleaned_text'][:50]
        print(f"\n   Example {i + 1}:")
        print(f"   Text:      {text}...")
        print(f"   Actual:    {actual}")
        for name, labels in predictions.items():
            match = "✅" if actual == labels[idx] else "❌"
            print(f"   {name}: {labels[idx]} {match}")

    # ========================================================================
    # STEP 9: Save Results
    # ========================================================================
    print_section("STEP 9: Saving Results")
    ensure_output_dirs(output_dir)
    
    # Equal feature counts do not imply the same word-to-column mapping.
    run_id = uuid4().hex
    vectorizer.emotion_run_id_ = run_id
    lr_classifier.model.emotion_run_id_ = run_id
    nb_classifier.model.emotion_run_id_ = run_id

    def save_pickle(obj, path):
        with path.open("wb") as stream:
            pickle.dump(obj, stream)

    # Save metrics
    metrics_df = pd.DataFrame({
        'Logistic Regression': lr_metrics,
        'Naive Bayes': nb_metrics
    })

    # Save keywords
    keywords_df = pd.DataFrame([
        {'emotion': emotion, 'keywords': ', '.join(words)}
        for emotion, words in keywords.items()
    ])
    save_outputs(output_dir, {
        output_path: lambda path: df_clean.to_csv(path, index=False),
        lr_model_path: lambda path: save_pickle(lr_classifier.model, path),
        nb_model_path: lambda path: save_pickle(nb_classifier.model, path),
        vectorizer_path: lambda path: save_pickle(vectorizer, path),
        metrics_path: metrics_df.to_csv,
        keywords_path: lambda path: keywords_df.to_csv(path, index=False),
    })
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print_section("✨ Analysis Complete!")
    
    print(f"""
📊 Summary:
   - Dataset: {len(df_clean):,} tweets analyzed out of {len(df):,} loaded
   - Emotions: {df_clean['sentiment'].nunique()} categories
   - Features: {X_train.shape[1]:,} TF-IDF features
   - Models trained: 2 (Logistic Regression, Naive Bayes)
   - Holdout coverage: {len(counts) - len(missing)} of {len(counts)} emotions
   - {overlap_report}
   - Holdout rows with known terms: {recognized} of {len(test_df)}
   - Highest holdout accuracy: {best_accuracy:.2%} ({outcome})
   
📁 Outputs saved to:
   - Processed data: {output_path.parent}
   - Models: {lr_model_path.parent}
   - Metrics: {metrics_path.parent}
   
🎯 Next Steps:
   1. Review saved results in the directories above
   2. Explore notebooks for detailed analysis
   3. Try predictions on new text
   
✅ Project successfully executed!
""")
    
    return 0

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
