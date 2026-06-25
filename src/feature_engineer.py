import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import pandas as pd


def build_bow(corpus, max_features=3000, ngram_range=(1, 2)):
    vectorizer = CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words="english"
    )
    X = vectorizer.fit_transform(corpus)
    print(f"BoW matrix: {X.shape}")
    return X, vectorizer


def build_tfidf(corpus, max_features=3000, ngram_range=(1, 2)):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words="english",
        sublinear_tf=True
    )
    X = vectorizer.fit_transform(corpus)
    print(f"TF-IDF matrix: {X.shape}")
    return X, vectorizer


def get_top_features(vectorizer, X=None, n=20):
    if isinstance(X, int):
        n = X
        X = None
        
    if hasattr(vectorizer, "get_feature_names_out"):
        feature_names = vectorizer.get_feature_names_out()
    else:
        feature_names = vectorizer.get_feature_names()
        
    if hasattr(vectorizer, "idf_"):
        scores = vectorizer.idf_
        title = "Top features by IDF weight (lowest IDF = most common)"
        indices = scores.argsort()[:n]
    else:
        if X is not None:
            # X is the sparse matrix of word counts
            scores = np.asarray(X.sum(axis=0)).flatten()
        else:
            scores = np.ones(len(feature_names))
        title = "Top features by frequency"
        indices = scores.argsort()[-n:][::-1]
        
    top_features = pd.DataFrame({
        "feature": feature_names[indices],
        "score": scores[indices]
    }).reset_index(drop=True)
    return top_features, title


def compare_vectorizers(corpus, max_features=3000):
    bow_vec = CountVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english"
    )
    tfidf_vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True
    )
    bow_vec.fit(corpus)
    tfidf_vec.fit(corpus)
    bow_features = bow_vec.get_feature_names_out()
    tfidf_features = tfidf_vec.get_feature_names_out()
    overlap = len(set(bow_features) & set(tfidf_features))
    print(f"BoW vocabulary size: {len(bow_features)}")
    print(f"TF-IDF vocabulary size: {len(tfidf_features)}")
    print(f"Vocabulary overlap: {overlap}")
    return bow_vec, tfidf_vec
