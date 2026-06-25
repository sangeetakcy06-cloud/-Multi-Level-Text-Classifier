#!/usr/bin/env python3
"""
Multi-Label Text Classifier using Logistic Regression
Pipeline Runner
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_generator import generate_dataset
from src.data_loader import load_raw_data, get_label_matrix, summarize_data, save_processed_data
from src.preprocessor import preprocess_dataframe
from src.feature_engineer import build_tfidf, build_bow, compare_vectorizers
from src.classifier import prepare_labels, split_data, build_model, train_model, grid_search_cv
from src.evaluator import evaluate, print_results, compute_confusion_matrices
from src.visualizer import generate_all_plots


def run_pipeline(use_grid_search=True):
    t0 = time.time()

    print("\n" + "=" * 60)
    print("MULTI-LABEL TEXT CLASSIFIER PIPELINE")
    print("=" * 60 + "\n")

    # Step 1: Generate dataset
    print("[1/8] Generating synthetic dataset...")
    generate_dataset(1000)

    # Step 2: Load data
    print("\n[2/8] Loading data...")
    df = load_raw_data()
    label_matrix, all_labels = get_label_matrix(df)
    freq, cardinality, density, cooccurrence = summarize_data(df, label_matrix, all_labels)

    # Step 3: Preprocess text
    print("\n[3/8] Preprocessing text...")
    df_clean = preprocess_dataframe(df)
    df_clean = df_clean.join(label_matrix)
    save_processed_data(df_clean)
    corpus = df_clean["cleaned_abstract"].tolist()

    # Step 4: Feature engineering
    print("\n[4/8] Feature engineering...")
    compare_vectorizers(corpus)
    X, tfidf_vec = build_tfidf(corpus)
    X_bow, bow_vectorizer = build_bow(corpus)

    # Step 5: Prepare labels and split
    print("\n[5/8] Preparing labels and train-test split...")
    y = prepare_labels(df_clean)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Step 6: Train classifier
    print("\n[6/8] Training classifier...")
    if use_grid_search:
        model, grid = grid_search_cv(X_train, y_train)
    else:
        model = build_model(C=1.0, penalty="l2")
        model = train_model(X_train, y_train, model=model)
        grid = None

    # Step 7: Evaluate
    print("\n[7/8] Evaluating...")
    y_pred = model.predict(X_test)
    results = evaluate(y_test, y_pred, label_names=all_labels)
    print_results(results)
    conf_mats = compute_confusion_matrices(y_test, y_pred)

    # Step 8: Visualize
    print("\n[8/8] Generating visualizations...")
    plot_paths = generate_all_plots(
        freq, cooccurrence, bow_vectorizer, tfidf_vec,
        grid, conf_mats, all_labels, results,
        X_train, y_train, model, cardinality,
        X_bow=X_bow
    )
    # Save trained model, vectorizer, and label names for inference
    print("\nSaving model assets for web server...")
    import pickle
    import json
    from src.utils import DATA_PROCESSED, ensure_dir
    ensure_dir(DATA_PROCESSED)
    with open(os.path.join(DATA_PROCESSED, "model.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(DATA_PROCESSED, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(tfidf_vec, f)
    with open(os.path.join(DATA_PROCESSED, "label_names.json"), "w") as f:
        json.dump(all_labels, f, indent=2)
    print("Assets saved successfully!")

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"PIPELINE COMPLETE in {elapsed:.2f}s")
    print(f"Plots saved to plots/ directory ({len(plot_paths)} files)")
    print("=" * 60)

    return model, results, plot_paths


if __name__ == "__main__":
    run_pipeline()
