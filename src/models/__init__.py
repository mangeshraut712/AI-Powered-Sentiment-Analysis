from .binary import SentimentClassifier as BinaryClassifier


def __getattr__(name):
    """Load scikit-learn only for callers requesting emotion tools."""
    if name in ("EmotionClassifier", "train_test_split_data", "compare_models"):
        from . import emotion
        return getattr(emotion, "SentimentClassifier" if name == "EmotionClassifier" else name)
    raise AttributeError(name)


__all__ = [
    'EmotionClassifier',
    'BinaryClassifier',
    'train_test_split_data',
    'compare_models'
]
