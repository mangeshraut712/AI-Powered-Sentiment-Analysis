"""
Enhanced Sentiment Classifier with Advanced Features
Implements Naive Bayes with multiple improvements:
- Intelligent tokenization with stop words removal
- N-gram support (unigrams, bigrams)
- TF-IDF weighting option
- Feature selection
- Cross-validation support
"""

import math
import os
import pickle
import shutil
from uuid import uuid4
from pathlib import Path
from tempfile import mkdtemp
import re
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SentimentClassifier:
    """Enhanced Naive Bayes Sentiment Classifier"""
    
    # Common English stop words
    STOP_WORDS = {
        'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
        'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
        'to', 'was', 'will', 'with', 'this', 'but', 'they', 'have', 'had',
        'what', 'when', 'where', 'who', 'which', 'why', 'how'
    }
    
    def __init__(
        self,
        use_bigrams: bool = True,
        remove_stop_words: bool = True,
        min_word_length: int = 2,
        model_name: str = "enhanced",
        *,
        load_existing: bool = True,
    ):
        """
        Initialize the classifier
        
        Args:
            use_bigrams: Whether to use bigram features
            remove_stop_words: Whether to remove stop words
            min_word_length: Minimum word length to consider
            model_name: Name for saving/loading models
            load_existing: Whether to load saved counts before use
        """
        self.use_bigrams = use_bigrams
        self.remove_stop_words = remove_stop_words
        self.min_word_length = min_word_length
        self.model_name = model_name
        
        # Model parameters
        self.positive_words: Dict[str, int] = {}
        self.negative_words: Dict[str, int] = {}
        self.total_positive_words = 0
        self.total_negative_words = 0
        self.total_words = 0
        
        # Training statistics
        self.num_positive_docs = 0
        self.num_negative_docs = 0
        
        # Try to load existing model
        if load_existing:
            self._load_model()
    
    def _get_model_path(self, sentiment: str) -> str:
        """Get the path for model pickle file"""
        return f"data/pickles/{sentiment}_{self.model_name}.pkl"
    
    def _load_model(self) -> bool:
        """Load pre-trained model if exists"""
        try:
            pos_path = self._get_model_path("positive")
            neg_path = self._get_model_path("negative")
            
            if os.path.exists(pos_path) and os.path.exists(neg_path):
                with open(pos_path, 'rb') as f:
                    positive = pickle.load(f)
                with open(neg_path, 'rb') as f:
                    negative = pickle.load(f)

                # Legacy pairs have neither field. Validate new pairs before
                # changing any state, even if their tokenizer settings agree.
                if any(key in part for part in (positive, negative)
                       for key in ("snapshot_id", "sentiment")):
                    snapshot = positive.get("snapshot_id")
                    if (not isinstance(snapshot, str) or not snapshot
                            or snapshot != negative.get("snapshot_id")
                            or positive.get("sentiment") != "positive"
                            or negative.get("sentiment") != "negative"):
                        raise ValueError("Restore both class files from the same training run")

                tokenizer = positive.get("tokenizer")
                if tokenizer != negative.get("tokenizer"):
                    raise ValueError("Saved tokenizer settings differ between classes")
                # Resolve both files and totals before changing a working classifier.
                pos_words, neg_words = positive["words"], negative["words"]
                pos_docs, neg_docs = positive["num_docs"], negative["num_docs"]
                pos_total, neg_total = sum(pos_words.values()), sum(neg_words.values())
                total = pos_total + neg_total

                # Older models contain counts only. Keep their constructor settings.
                if tokenizer is not None:
                    self.use_bigrams, self.remove_stop_words, self.min_word_length = (
                        tokenizer["use_bigrams"], tokenizer["remove_stop_words"],
                        tokenizer["min_word_length"],
                    )
                self.positive_words, self.negative_words = pos_words, neg_words
                self.num_positive_docs, self.num_negative_docs = pos_docs, neg_docs
                self.total_positive_words, self.total_negative_words = pos_total, neg_total
                self.total_words = total

                logger.info(f"Loaded model: {self.model_name}")
                logger.info(f"Positive words: {len(self.positive_words)}, "
                          f"Negative words: {len(self.negative_words)}")
                return True
        except Exception as e:
            logger.warning(f"Could not load model: {e}")
        
        return False
    
    def _save_model(self, positive_words, negative_words, positive_docs, negative_docs):
        """Stage both outputs and undo the first replacement if the second fails."""
        positive = Path(self._get_model_path("positive"))
        negative = Path(self._get_model_path("negative"))
        Path("data/pickles").mkdir(parents=True, exist_ok=True)
        staged = Path(mkdtemp(dir="data/pickles"))
        preserve_backup = False
        try:
            tokenizer = {
                "use_bigrams": self.use_bigrams,
                "remove_stop_words": self.remove_stop_words,
                "min_word_length": self.min_word_length,
            }
            snapshot = uuid4().hex
            for label, words, count in (
                ("positive", positive_words, positive_docs),
                ("negative", negative_words, negative_docs),
            ):
                with (staged / label).open("wb") as stream:
                    pickle.dump({
                        "words": words, "num_docs": count, "tokenizer": tokenizer,
                        "snapshot_id": snapshot, "sentiment": label,
                    }, stream)

            backup = staged / "previous"
            if positive.exists():
                shutil.copy2(positive, backup)
            os.replace(staged / "positive", positive)
            try:
                os.replace(staged / "negative", negative)
            except OSError:
                if backup.exists():
                    try:
                        os.replace(backup, positive)
                    except OSError as restore_error:
                        preserve_backup = True
                        raise OSError(
                            f"Model save and rollback failed. Restore {backup} to "
                            f"{positive} before using the model again."
                        ) from restore_error
                else:
                    os.replace(positive, staged / "positive")
                raise
        finally:
            if not preserve_backup:
                shutil.rmtree(staged)

        logger.info(f"Model saved: {self.model_name}")

    def tokenize(self, text: str) -> List[str]:
        """
        Advanced tokenization with preprocessing
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        # Preserve contractions when a keyboard substitutes a typographic apostrophe.
        text = text.lower().replace("’", "'")
        
        # Extract words (alphanumeric + apostrophes for contractions)
        words = re.findall(r"\b[a-z]+(?:'[a-z]+)?\b", text)
        
        # Filter by length
        words = [w for w in words if len(w) >= self.min_word_length]
        
        # Remove stop words if enabled
        if self.remove_stop_words:
            words = [w for w in words if w not in self.STOP_WORDS]
        
        tokens = words.copy()
        
        # Add bigrams if enabled
        if self.use_bigrams and len(words) > 1:
            bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
            tokens.extend(bigrams)
        
        return tokens
    
    def train(self, train_dir: str = "./train"):
        """
        Train the classifier on labeled data
        
        Args:
            train_dir: Directory containing training files
        """
        logger.info(f"Starting training from {train_dir}")
        
        if not os.path.exists(train_dir):
            raise FileNotFoundError(f"Training directory not found: {train_dir}")
        
        files = [f for f in os.listdir(train_dir) if os.path.isfile(os.path.join(train_dir, f))]
        
        # Add reviews to copies of existing counts and validate the combined totals.
        num_positive_docs = self.num_positive_docs
        num_negative_docs = self.num_negative_docs
        positive_words = self.positive_words.copy()
        negative_words = self.negative_words.copy()

        for idx, filename in enumerate(files):
            if (idx + 1) % 1000 == 0:
                logger.info(f"Processed {idx + 1}/{len(files)} files")
            
            try:
                filepath = os.path.join(train_dir, filename)
                
                # Extract rating from filename (format: xxx-rating-xxx.txt)
                parts = filename.split('-')
                if len(parts) < 2:
                    continue
                
                rating = int(parts[1])
                
                # Read file content
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
                if not text.strip():
                    logger.warning("Skipping blank review: %s", filename)
                    continue
                
                # Tokenize
                tokens = self.tokenize(text)
                
                # Update word counts based on sentiment
                if rating > 3:  # Positive
                    num_positive_docs += 1
                    for token in tokens:
                        positive_words[token] = positive_words.get(token, 0) + 1
                else:  # Negative (rating <= 3)
                    num_negative_docs += 1
                    for token in tokens:
                        negative_words[token] = negative_words.get(token, 0) + 1
            
            except Exception as e:
                logger.warning(f"Error processing {filename}: {e}")
                continue
        
        if not num_positive_docs or not num_negative_docs:
            raise ValueError("Training requires both positive and negative reviews.")

        if not positive_words and not negative_words:
            raise ValueError("Training found no usable words. Check the reviews and token filters.")

        self._save_model(positive_words, negative_words, num_positive_docs, num_negative_docs)
        self.num_positive_docs = num_positive_docs
        self.num_negative_docs = num_negative_docs
        self.positive_words = positive_words
        self.negative_words = negative_words

        # Calculate totals
        self.total_positive_words = sum(self.positive_words.values())
        self.total_negative_words = sum(self.negative_words.values())
        self.total_words = self.total_positive_words + self.total_negative_words
        
        logger.info("Training complete!")
        logger.info(f"Positive docs: {self.num_positive_docs}, "
                   f"Negative docs: {self.num_negative_docs}")
        logger.info(f"Unique positive features: {len(self.positive_words)}, "
                   f"Unique negative features: {len(self.negative_words)}")
        
    
    def classify(self, text: str) -> Tuple[str, float]:
        """
        Classify text as positive or negative
        
        Args:
            text: Text to classify
            
        Returns:
            Tuple of (sentiment, confidence)
        """
        if self.total_words == 0:
            raise ValueError("Model not trained. Please train the model first.")
        
        # Calculate priors (log probabilities)
        total_docs = self.num_positive_docs + self.num_negative_docs
        log_prior_pos = math.log(self.num_positive_docs / total_docs)
        log_prior_neg = math.log(self.num_negative_docs / total_docs)
        
        # Tokenize input
        tokens = self.tokenize(text)
        
        # Calculate log likelihoods with Laplace smoothing
        log_likelihood_pos = log_prior_pos
        log_likelihood_neg = log_prior_neg
        
        vocabulary = self.positive_words.keys() | self.negative_words.keys()
        vocab_size = len(vocabulary)
        
        for token in tokens:
            # Laplace smoothing applies only to features in the fitted vocabulary.
            if token not in vocabulary:
                continue
            # Positive probability
            count_pos = self.positive_words.get(token, 0)
            prob_pos = (count_pos + 1) / (self.total_positive_words + vocab_size)
            log_likelihood_pos += math.log(prob_pos)
            
            # Negative probability
            count_neg = self.negative_words.get(token, 0)
            prob_neg = (count_neg + 1) / (self.total_negative_words + vocab_size)
            log_likelihood_neg += math.log(prob_neg)
        
        # Convert back to probabilities for confidence
        # Use log-sum-exp trick for numerical stability
        max_log = max(log_likelihood_pos, log_likelihood_neg)
        exp_pos = math.exp(log_likelihood_pos - max_log)
        exp_neg = math.exp(log_likelihood_neg - max_log)
        
        total = exp_pos + exp_neg
        confidence_pos = exp_pos / total
        confidence_neg = exp_neg / total
        
        if log_likelihood_pos > log_likelihood_neg:
            return "positive", confidence_pos
        else:
            return "negative", confidence_neg
    
    def evaluate(self, test_dir: str) -> Dict[str, float]:
        """
        Evaluate classifier performance
        
        Args:
            test_dir: Directory containing test files
            
        Returns:
            Dictionary with metrics (accuracy, precision, recall, f1)
        """
        logger.info(f"Evaluating on {test_dir}")
        
        if not os.path.exists(test_dir):
            raise FileNotFoundError(f"Test directory not found: {test_dir}")
        
        true_positive = 0
        true_negative = 0
        false_positive = 0
        false_negative = 0
        
        files = [f for f in os.listdir(test_dir) if os.path.isfile(os.path.join(test_dir, f))]
        
        for filename in files:
            try:
                filepath = os.path.join(test_dir, filename)
                
                # Extract rating
                parts = filename.split('-')
                if len(parts) < 2:
                    continue
                
                rating = int(parts[1])
                actual_sentiment = "positive" if rating > 3 else "negative"
                
                # Read and classify
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
                if not text.strip():
                    logger.warning("Skipping blank review: %s", filename)
                    continue
                
                predicted_sentiment, _ = self.classify(text)
                
                # Update confusion matrix
                if actual_sentiment == "positive" and predicted_sentiment == "positive":
                    true_positive += 1
                elif actual_sentiment == "negative" and predicted_sentiment == "negative":
                    true_negative += 1
                elif actual_sentiment == "negative" and predicted_sentiment == "positive":
                    false_positive += 1
                else:  # actual positive, predicted negative
                    false_negative += 1
            
            except Exception as e:
                logger.warning(f"Error evaluating {filename}: {e}")
                continue
        
        # Calculate metrics
        total = true_positive + true_negative + false_positive + false_negative
        accuracy = (true_positive + true_negative) / total if total > 0 else 0
        
        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positive': true_positive,
            'true_negative': true_negative,
            'false_positive': false_positive,
            'false_negative': false_negative,
            'total_samples': total
        }
        
        logger.info(f"Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, "
                   f"Recall: {recall:.4f}, F1: {f1:.4f}")
        
        return metrics
    
    def get_top_features(self, n: int = 20) -> Dict[str, List[Tuple[str, int]]]:
        """
        Get top N features for each sentiment
        
        Args:
            n: Number of top features to return
            
        Returns:
            Dictionary with top positive and negative features
        """
        top_positive = sorted(
            self.positive_words.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n]
        
        top_negative = sorted(
            self.negative_words.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n]
        
        return {
            'positive': top_positive,
            'negative': top_negative
        }
