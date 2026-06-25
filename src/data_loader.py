import pandas as pd
import numpy as np
from src.utils import get_data_raw_path, get_data_processed_path


def load_raw_data(filepath=None):
    if filepath is None:
        filepath = get_data_raw_path()
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records from {filepath}")
    return df


def get_label_matrix(df):
    labels_series = df["labels"].str.split(";")
    all_labels = sorted(set(
        label for sublist in labels_series for label in sublist
    ))
    label_matrix = pd.DataFrame(
        np.zeros((len(df), len(all_labels)), dtype=int),
        columns=all_labels,
        index=df.index
    )
    for i, labels in enumerate(labels_series):
        label_matrix.loc[i, labels] = 1
    return label_matrix, all_labels


def compute_label_stats(label_matrix):
    freq = label_matrix.sum(axis=0).sort_values(ascending=False)
    cardinality = label_matrix.sum(axis=1).mean()
    density = label_matrix.values.mean()
    cooccurrence = label_matrix.T @ label_matrix
    vals = cooccurrence.values.copy()
    np.fill_diagonal(vals, 0)
    cooccurrence = pd.DataFrame(vals, index=cooccurrence.index, columns=cooccurrence.columns)
    return freq, cardinality, density, cooccurrence


def summarize_data(df, label_matrix, all_labels):
    freq, cardinality, density, cooccurrence = compute_label_stats(label_matrix)
    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"Total samples: {len(df)}")
    print(f"Number of labels: {len(all_labels)}")
    print(f"Label cardinality (avg labels/doc): {cardinality:.3f}")
    print(f"Label density: {density:.4f}")
    print(f"\nLabel frequencies:")
    for label in freq.index:
        print(f"  {label}: {int(freq[label])} ({freq[label]/len(df)*100:.1f}%)")
    print(f"\nTop label co-occurrences (excluding self):")
    pairs = []
    for i, l1 in enumerate(all_labels):
        for j, l2 in enumerate(all_labels):
            if i < j and cooccurrence.loc[l1, l2] > 0:
                pairs.append((int(cooccurrence.loc[l1, l2]), l1, l2))
    pairs.sort(reverse=True)
    for count, l1, l2 in pairs[:8]:
        print(f"  {l1} + {l2}: {count}")
    return freq, cardinality, density, cooccurrence


def save_processed_data(df, filepath=None):
    if filepath is None:
        filepath = get_data_processed_path()
    df.to_csv(filepath, index=False)
    print(f"Saved processed data to {filepath}")
    return filepath
