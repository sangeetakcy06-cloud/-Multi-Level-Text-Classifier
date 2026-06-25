import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    hamming_loss, jaccard_score, confusion_matrix, classification_report,
    multilabel_confusion_matrix
)


def evaluate(y_true, y_pred, label_names=None):
    results = {}
    results["hamming_loss"] = hamming_loss(y_true, y_pred)
    results["jaccard_micro"] = jaccard_score(y_true, y_pred, average="micro")
    results["jaccard_macro"] = jaccard_score(y_true, y_pred, average="macro")

    exact_match = accuracy_score(y_true, y_pred)
    results["subset_accuracy"] = exact_match

    for avg in ["micro", "macro", "weighted"]:
        results[f"precision_{avg}"] = precision_score(y_true, y_pred, average=avg, zero_division=0)
        results[f"recall_{avg}"] = recall_score(y_true, y_pred, average=avg, zero_division=0)
        results[f"f1_{avg}"] = f1_score(y_true, y_pred, average=avg, zero_division=0)

    results["per_label_f1"] = f1_score(y_true, y_pred, average=None, zero_division=0)
    results["per_label_precision"] = precision_score(y_true, y_pred, average=None, zero_division=0)
    results["per_label_recall"] = recall_score(y_true, y_pred, average=None, zero_division=0)

    if label_names is not None:
        results["label_names"] = label_names

    return results


def print_results(results):
    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Hamming Loss:           {results['hamming_loss']:.4f}")
    print(f"Jaccard Similarity:")
    print(f"  Micro:                {results['jaccard_micro']:.4f}")
    print(f"  Macro:                {results['jaccard_macro']:.4f}")
    print(f"Subset Accuracy (Exact Match): {results['subset_accuracy']:.4f}")
    print()
    print("Precision / Recall / F1-Score:")
    for avg in ["micro", "macro", "weighted"]:
        print(f"  {avg.capitalize():8s}: P={results[f'precision_{avg}']:.4f}  "
              f"R={results[f'recall_{avg}']:.4f}  F1={results[f'f1_{avg}']:.4f}")
    print()
    if "label_names" in results:
        print("Per-Label Performance:")
        print(f"  {'Label':35s} {'Precision':>9s} {'Recall':>9s} {'F1':>9s}")
        print("  " + "-" * 65)
        for i, name in enumerate(results["label_names"]):
            p = results["per_label_precision"][i]
            r = results["per_label_recall"][i]
            f = results["per_label_f1"][i]
            print(f"  {name:35s} {p:>9.4f} {r:>9.4f} {f:>9.4f}")


def compute_confusion_matrices(y_true, y_pred):
    return multilabel_confusion_matrix(y_true, y_pred)


def get_per_label_f1_data(results, label_names):
    data = pd.DataFrame({
        "Label": label_names,
        "Precision": results["per_label_precision"],
        "Recall": results["per_label_recall"],
        "F1-Score": results["per_label_f1"]
    })
    return data
