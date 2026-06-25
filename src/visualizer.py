import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from src.utils import get_plot_path, ensure_dir, PLOTS_DIR

sns.set_style("whitegrid")
plt.rcParams.update({"figure.max_open_warning": 0, "font.size": 11})

ensure_dir(PLOTS_DIR)


def plot_label_frequencies(freq, title="Label Frequency Distribution"):
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("husl", len(freq))
    bars = ax.bar(freq.index, freq.values, color=colors, edgecolor="black", alpha=0.85)
    ax.set_xlabel("Label", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(range(len(freq)))
    ax.set_xticklabels(freq.index, rotation=30, ha="right")
    for bar, val in zip(bars, freq.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                str(val), ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    path = get_plot_path("label_frequencies.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_cooccurrence_heatmap(cooccurrence, title="Label Co-Occurrence Heatmap"):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cooccurrence, annot=True, fmt="d", cmap="YlOrRd",
        cbar_kws={"label": "Co-occurrence Count"},
        linewidths=0.5, ax=ax
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Label", fontsize=12)
    ax.set_ylabel("Label", fontsize=12)
    plt.tight_layout()
    path = get_plot_path("cooccurrence_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_top_features_bow(bow_vec, n=20, X_bow=None):
    feature_names = bow_vec.get_feature_names_out()
    if X_bow is not None:
        term_freqs = np.asarray(X_bow.sum(axis=0)).flatten()
        indices = term_freqs.argsort()[-n:][::-1]
        top_features = feature_names[indices]
        top_scores = term_freqs[indices]
        title = f"Top {n} BoW Features by Frequency"
    else:
        indices = np.arange(min(n, len(feature_names)))
        top_features = feature_names[indices]
        top_scores = np.ones(n)
        title = f"Top {n} BoW Features"
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, n))
    bars = ax.barh(range(n), top_scores[::-1], color=colors[::-1], edgecolor="black")
    ax.set_yticks(range(n))
    ax.set_yticklabels(top_features[::-1])
    ax.set_xlabel("Frequency" if X_bow is not None else "Index", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()
    path = get_plot_path("top_bow_features.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_top_features_tfidf(tfidf_vec, n=20):
    feature_names = tfidf_vec.get_feature_names_out()
    scores = tfidf_vec.idf_
    indices = scores.argsort()[-n:][::-1]
    title = f"Top {n} TF-IDF Features (Highest IDF = Most Discriminative)"
    top_features = feature_names[indices]
    top_scores = scores[indices]
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Greens(np.linspace(0.4, 0.9, n))
    bars = ax.barh(range(n), top_scores[::-1], color=colors[::-1], edgecolor="black")
    ax.set_yticks(range(n))
    ax.set_yticklabels(top_features[::-1])
    ax.set_xlabel("IDF Score", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()
    path = get_plot_path("top_tfidf_features.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_grid_search_results(grid):
    cv_results = grid.cv_results_
    params = cv_results["params"]
    scores = cv_results["mean_test_score"]
    stds = cv_results["std_test_score"]
    fig, ax = plt.subplots(figsize=(12, 6))
    param_labels = []
    for p in params:
        label = f"C={p['estimator__C']}\n{p['estimator__penalty']}"
        param_labels.append(label)
    x = np.arange(len(params))
    colors = ["#2ecc71" if "l2" in pl else "#e74c3c" for pl in param_labels]
    bars = ax.bar(x, scores, yerr=stds, color=colors, edgecolor="black", capsize=5)
    ax.set_xticks(x)
    ax.set_xticklabels(param_labels, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("Mean CV Score (F1-Micro)", fontsize=12)
    ax.set_xlabel("Hyperparameter Configuration", fontsize=12)
    ax.set_title("GridSearchCV Results: C vs Penalty", fontsize=14, fontweight="bold")
    ax.axhline(y=max(scores), color="black", linestyle="--", alpha=0.5, label=f"Best: {max(scores):.4f}")
    ax.legend()
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{score:.3f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    path = get_plot_path("grid_search_results.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_metrics_comparison(results):
    metrics = ["hamming_loss", "jaccard_micro", "jaccard_macro", "subset_accuracy"]
    values = [results[m] for m in metrics]
    labels = ["Hamming\nLoss", "Jaccard\n(Micro)", "Jaccard\n(Macro)", "Subset\nAccuracy"]
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", alpha=0.85)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Global Multi-Label Metrics", fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.3)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    path = get_plot_path("global_metrics.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_per_label_f1(results, label_names):
    data = pd.DataFrame({
        "Label": label_names,
        "F1-Score": results["per_label_f1"]
    }).sort_values("F1-Score", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(data)))
    bars = ax.barh(data["Label"], data["F1-Score"], color=colors, edgecolor="black")
    ax.set_xlabel("F1-Score", fontsize=12)
    ax.set_title("Per-Label F1-Score", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1.0)
    for bar, val in zip(bars, data["F1-Score"]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", ha="left", va="center", fontsize=9)
    plt.tight_layout()
    path = get_plot_path("per_label_f1.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_per_label_prf(results, label_names):
    data = pd.DataFrame({
        "Label": label_names,
        "Precision": results["per_label_precision"],
        "Recall": results["per_label_recall"],
        "F1-Score": results["per_label_f1"]
    })
    dfm = data.melt(id_vars=["Label"], var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(data=dfm, x="Label", y="Score", hue="Metric", palette="muted", ax=ax)
    ax.set_title("Per-Label Precision, Recall, and F1-Score", fontsize=14, fontweight="bold")
    for label in ax.get_xticklabels():
        label.set_rotation(25)
        label.set_ha("right")
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    path = get_plot_path("per_label_prf.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_confusion_matrices(conf_mats, label_names):
    n_labels = len(label_names)
    n_cols = min(3, n_labels)
    n_rows = (n_labels + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten() if n_labels > 1 else [axes]
    for i, (name, ax) in enumerate(zip(label_names, axes)):
        cm = conf_mats[i]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"],
                    cbar=False, ax=ax)
        ax.set_title(f"{name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual", fontsize=9)
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    fig.suptitle("Confusion Matrices per Label", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = get_plot_path("confusion_matrices.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_decision_boundaries(X, y, model, label_names, method="pca", random_state=42):
    from sklearn.linear_model import LogisticRegression
    n_labels = len(label_names)
    n_cols = min(3, n_labels)
    n_rows = (n_labels + n_cols - 1) // n_cols
    if method == "pca":
        reducer = PCA(n_components=2, random_state=random_state)
        title_prefix = "PCA"
    else:
        reducer = TSNE(n_components=2, random_state=random_state, perplexity=30)
        title_prefix = "t-SNE"
    if hasattr(X, "toarray"):
        X_dense = X.toarray()
    else:
        X_dense = np.asarray(X)
    X_2d = reducer.fit_transform(X_dense)
    x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
    y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 100),
        np.linspace(y_min, y_max, 100)
    )
    grid_2d = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten() if n_labels > 1 else [axes]
    for i, (name, ax) in enumerate(zip(label_names, axes)):
        y_i = y[:, i]
        colors = np.array(["#3498db", "#e74c3c"])
        ax.scatter(X_2d[:, 0], X_2d[:, 1], c=colors[y_i],
                   alpha=0.4, s=10, edgecolors="none")
        estimator = model.estimators_[i]
        # Compute decision boundary contour on the 2D grid
        if method == "pca":
            grid_2d = np.c_[xx.ravel(), yy.ravel()]
            grid_high = reducer.inverse_transform(grid_2d)
            Z = estimator.decision_function(grid_high)
            Z = Z.reshape(xx.shape)
        else:
            # For t-SNE, which is non-linear and not invertible, we fit a secondary 
            # 2D Logistic Regression classifier on X_2d to find the projection's boundary.
            from sklearn.linear_model import LogisticRegression as LR
            clf_2d = LR(random_state=random_state)
            clf_2d.fit(X_2d, y_i)
            grid_2d = np.c_[xx.ravel(), yy.ravel()]
            Z = clf_2d.decision_function(grid_2d)
            Z = Z.reshape(xx.shape)

        ax.contour(xx, yy, Z, levels=[0], colors="black", linewidths=2)
        ax.contourf(xx, yy, Z, levels=[-1e6, 0, 1e6],
                    colors=["#3498db", "#e74c3c"], alpha=0.1)
        ax.set_title(f"{name} ({title_prefix})", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"{title_prefix}1", fontsize=9)
        ax.set_ylabel(f"{title_prefix}2", fontsize=9)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    fig.suptitle(f"Decision Boundaries ({title_prefix} Projection)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = get_plot_path(f"decision_boundaries_{method}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def plot_label_cardinality(cardinality):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Label Cardinality"], [cardinality], color="#9b59b6",
           edgecolor="black", width=0.4)
    ax.axhline(y=cardinality, color="black", linestyle="--", alpha=0.5)
    ax.set_ylabel("Average Labels per Document", fontsize=12)
    ax.set_title("Label Cardinality", fontsize=14, fontweight="bold")
    ax.text(0, cardinality + 0.05, f"{cardinality:.3f}",
            ha="center", va="bottom", fontsize=11)
    plt.tight_layout()
    path = get_plot_path("label_cardinality.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def generate_all_plots(freq, cooccurrence, bow_vec, tfidf_vec, grid,
                       conf_mats, label_names, results, X_train, y_train,
                       model, cardinality, X_bow=None):
    paths = []
    paths.append(plot_label_frequencies(freq))
    paths.append(plot_cooccurrence_heatmap(cooccurrence))
    paths.append(plot_label_cardinality(cardinality))
    paths.append(plot_top_features_bow(bow_vec, X_bow=X_bow))
    paths.append(plot_top_features_tfidf(tfidf_vec))
    if grid is not None:
        paths.append(plot_grid_search_results(grid))
    paths.append(plot_metrics_comparison(results))
    paths.append(plot_per_label_f1(results, label_names))
    paths.append(plot_per_label_prf(results, label_names))
    paths.append(plot_confusion_matrices(conf_mats, label_names))
    paths.append(plot_decision_boundaries(X_train, y_train, model, label_names, method="pca"))
    try:
        paths.append(plot_decision_boundaries(X_train, y_train, model, label_names, method="tsne"))
    except Exception as e:
        print(f"t-SNE plot skipped: {e}")
    return paths
