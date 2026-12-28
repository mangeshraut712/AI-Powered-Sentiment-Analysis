"""
Feature Engineering Utilities
==============================

This module provides functions for extracting features from text data.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer, CountVectorizer
from collections import Counter
import re


# Removing these cues can make opposite reviews identical after cleaning.
_NEGATIONS = {"cant", "cannot", "no", "not", "nor", "never", "neither", "without"}


def extract_keywords(df, text_column='cleaned_text', sentiment_column='sentiment', 
                    top_n=10, method='frequency'):
    """
    Extract top keywords for each sentiment.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    text_column : str
        Name of the text column
    sentiment_column : str
        Name of the sentiment column
    top_n : int
        Number of top keywords to extract
    method : str
        Use 'frequency' for raw counts or 'tfidf' for mean normalized TF-IDF
        across documents within each sentiment, breaking ties alphabetically.
    
    Returns:
    --------
    dict
        Dictionary mapping sentiments to their top keywords
    """
    keywords = {}
    
    for sentiment in df[sentiment_column].unique():
        # Get all text for this sentiment
        sentiment_texts = df[df[sentiment_column] == sentiment][text_column]
        
        if method == 'frequency':
            # Simple word frequency
            all_words = ' '.join(sentiment_texts).split()
            word_counts = Counter(all_words)
            keywords[sentiment] = [word for word, count in word_counts.most_common(top_n)]
        
        elif method == 'tfidf':
            vectorizer = TfidfVectorizer()
            try:
                matrix = vectorizer.fit_transform(sentiment_texts)
            except ValueError:
                # A group may contain no tokens after vectorization.
                keywords[sentiment] = []
                continue

            weights = np.asarray(matrix.mean(axis=0)).ravel()
            order = np.argsort(-weights, kind="stable")[:max(0, top_n)]
            keywords[sentiment] = vectorizer.get_feature_names_out()[order].tolist()

    return keywords


def create_tfidf_features(df, text_column='cleaned_text', max_features=1000, 
                         ngram_range=(1, 2), min_df=2):
    """
    Create TF-IDF features from text.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    text_column : str
        Name of the text column
    max_features : int
        Maximum number of features
    ngram_range : tuple
        Range of n-grams to consider
    min_df : int
        Minimum document frequency
    
    Returns:
    --------
    tuple
        (feature_matrix, vectorizer, feature_names)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        stop_words=sorted(ENGLISH_STOP_WORDS - _NEGATIONS)
    )
    
    feature_matrix = vectorizer.fit_transform(df[text_column])
    feature_names = vectorizer.get_feature_names_out()
    
    return feature_matrix, vectorizer, feature_names


def create_count_features(df, text_column='cleaned_text', max_features=1000,
                         ngram_range=(1, 1), min_df=2):
    """
    Create count-based features from text.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    text_column : str
        Name of the text column
    max_features : int
        Maximum number of features
    ngram_range : tuple
        Range of n-grams to consider
    min_df : int
        Minimum document frequency
    
    Returns:
    --------
    tuple
        (feature_matrix, vectorizer, feature_names)
    """
    vectorizer = CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        stop_words=sorted(ENGLISH_STOP_WORDS - _NEGATIONS)
    )
    
    feature_matrix = vectorizer.fit_transform(df[text_column])
    feature_names = vectorizer.get_feature_names_out()
    
    return feature_matrix, vectorizer, feature_names


def add_text_statistics(df, text_column='cleaned_text', *, original_column=None):
    """
    Add statistical features about the text.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    text_column : str
        Name of the text column
    original_column : str, optional
        Source for punctuation and uppercase features. Defaults to text_column.

    Returns:
    --------
    pd.DataFrame
        DataFrame with added statistical features
    """
    df = df.copy()
    
    # Character count
    df['char_count'] = df[text_column].apply(len)
    
    # Word count
    df['word_count'] = df[text_column].apply(lambda x: len(str(x).split()))
    
    # Average word length
    df['avg_word_length'] = df[text_column].apply(
        lambda x: np.mean([len(word) for word in str(x).split()]) if len(str(x).split()) > 0 else 0
    )
    
    # Cleaning strips punctuation and case. Retain normalized length features
    # but measure these signals on the original row when supplied.
    source = df[original_column if original_column is not None else text_column]
    text = source.fillna('').astype(str)
    df['exclamation_count'] = text.str.count('!')
    df['question_count'] = text.str.count(r'\?')
    df['uppercase_ratio'] = text.apply(
        lambda value: sum(c.isupper() for c in value) / len(value) if value else 0
    )

    return df


def get_word_frequency_by_sentiment(df, text_column='cleaned_text', 
                                   sentiment_column='sentiment'):
    """
    Get word frequency distribution for each sentiment.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    text_column : str
        Name of the text column
    sentiment_column : str
        Name of the sentiment column
    
    Returns:
    --------
    dict
        Dictionary mapping sentiments to word frequency counters
    """
    word_freq = {}
    
    for sentiment in df[sentiment_column].unique():
        sentiment_texts = df[df[sentiment_column] == sentiment][text_column]
        all_words = ' '.join(sentiment_texts).split()
        word_freq[sentiment] = Counter(all_words)
    
    return word_freq


def create_feature_dataframe(feature_matrix, feature_names, index=None):
    """
    Convert feature matrix to DataFrame.
    
    Parameters:
    -----------
    feature_matrix : sparse matrix
        Feature matrix from vectorizer
    feature_names : array
        Feature names
    index : array-like, optional
        Index for the DataFrame
    
    Returns:
    --------
    pd.DataFrame
        Feature DataFrame
    """
    df_features = pd.DataFrame(
        feature_matrix.toarray(),
        columns=feature_names,
        index=index
    )
    return df_features


if __name__ == "__main__":
    # Test feature engineering functions
    print("Feature engineering module loaded successfully!")
    print("Available functions:")
    print("- extract_keywords()")
    print("- create_tfidf_features()")
    print("- create_count_features()")
    print("- add_text_statistics()")
    print("- get_word_frequency_by_sentiment()")
