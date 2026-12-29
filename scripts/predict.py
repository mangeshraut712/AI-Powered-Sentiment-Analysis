#!/usr/bin/env python3
"""
Interactive Sentiment Predictor
================================

Classify custom text with the models written by ``scripts/run_analysis.py``.

    python scripts/predict.py          # interactive prompt
    python scripts/predict.py --demo   # run the built-in sample sentences
"""

import argparse
import pickle
import os
import sys
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import clean_text
from src.emotion_artifacts import load_emotion_pair

# Resolve from this file, not the working directory, so the script works from
# the repo root (as the docs show) as well as from scripts/.
MODELS_DIR = Path(__file__).resolve().parent.parent / 'results' / 'models'

SAMPLE_TEXTS = [
    "I love this amazing day! Everything is perfect!",
    "I'm so sad and depressed. Nothing is going right.",
    "This is the worst thing ever. I hate it!",
    "Wow! I can't believe this happened!",
    "I'm worried about the exam tomorrow.",
    "Just another boring day at work.",
    "You are the best! I appreciate you so much!",
]


def load_model_and_vectorizer(models_dir=MODELS_DIR):
    """Load the trained model and TF-IDF vectorizer, or exit with a hint."""
    models_dir = Path(models_dir)
    model_path = models_dir / 'logistic_regression_model.pkl'
    vectorizer_path = models_dir / 'tfidf_vectorizer.pkl'

    missing = [p for p in (model_path, vectorizer_path) if not p.exists()]
    if missing:
        names = ", ".join(p.name for p in missing)
        print(f"❌ Missing {names} in {models_dir}! From the repository root, run 'python scripts/run_analysis.py' first.")
        sys.exit(1)

    try:
        model, vectorizer = load_emotion_pair(models_dir)
    except ValueError as exc:
        sys.exit(str(exc))
    except (OSError, EOFError, pickle.UnpicklingError, ImportError, AttributeError) as exc:
        sys.exit(
            f"Could not load the emotion model and vectorizer from {models_dir} "
            f"({type(exc).__name__}). Restore both files or run 'python scripts/run_analysis.py'."
        )

    print("✅ Model loaded successfully!")
    return model, vectorizer


def predict_sentiment(text, model, vectorizer):
    """Return ``(emotion, confidence)`` for ``text``."""
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    emotion = model.predict(features)[0]
    confidence = float(model.predict_proba(features)[0].max())
    return str(emotion), confidence


def interactive_mode(model, vectorizer, input_fn=None):
    """Run interactive prediction mode."""
    input_fn = input_fn or input
    print("\n" + "=" * 70)
    print("  🤖 Interactive Sentiment Predictor")
    print("=" * 70)
    print("\nEnter text to analyze (or 'quit' to exit)")
    print("-" * 70)

    while True:
        try:
            text = input_fn("\n📝 Enter text: ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl-D / Ctrl-C end the session cleanly instead of printing a traceback.
            print("\n👋 Goodbye!")
            break

        if text.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break

        if not text:
            print("⚠️  Please enter some text!")
            continue

        emotion, confidence = predict_sentiment(text, model, vectorizer)
        print(f"   Emotion:  {emotion.upper()} ({confidence:.1%})")


def demo_predictions(model, vectorizer):
    """Show predictions for the sample sentences."""
    print("\n" + "=" * 70)
    print("  🎯 Demo Predictions")
    print("=" * 70)
    print("\n📊 Analyzing sample texts...\n")

    for i, text in enumerate(SAMPLE_TEXTS, 1):
        emotion, confidence = predict_sentiment(text, model, vectorizer)
        print(f"{i}. {text}")
        print(f"   Emotion:  {emotion.upper()} ({confidence:.1%})")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict emotions using a trained model")
    parser.add_argument("--demo", action="store_true", help="Classify the sample sentences")
    parser.add_argument("--models-dir", type=Path,
                        help="Directory containing the trained emotion model and vectorizer")
    args = parser.parse_args(argv)
    print("\n🚀 DSCI-521 Sentiment Analysis - Interactive Demo")

    if args.models_dir is None:
        model, vectorizer = load_model_and_vectorizer()
    else:
        model, vectorizer = load_model_and_vectorizer(args.models_dir)
    if args.demo:
        demo_predictions(model, vectorizer)
    else:
        interactive_mode(model, vectorizer)


if __name__ == "__main__":
    main()
