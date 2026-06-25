from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer
import numpy as np


LABEL_COLUMNS = None


def prepare_labels(df):
    global LABEL_COLUMNS
    label_cols = [c for c in df.columns if c not in ("id", "abstract", "cleaned_abstract", "labels")]
    LABEL_COLUMNS = label_cols
    y = df[label_cols].values
    print(f"Label matrix shape: {y.shape}")
    return y


def split_data(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def build_model(C=1.0, penalty="l2", solver="liblinear", max_iter=1000):
    base_lr = LogisticRegression(
        C=C, penalty=penalty, solver=solver,
        max_iter=max_iter, random_state=42
    )
    model = OneVsRestClassifier(base_lr)
    return model


def grid_search_cv(X_train, y_train, param_grid=None):
    if param_grid is None:
        param_grid = {
            "estimator__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "estimator__penalty": ["l1", "l2"],
            "estimator__solver": ["liblinear"]
        }
    base_lr = LogisticRegression(max_iter=1000, random_state=42)
    model = OneVsRestClassifier(base_lr)
    grid = GridSearchCV(
        model, param_grid, cv=5,
        scoring="f1_micro", n_jobs=-1, verbose=1
    )
    grid.fit(X_train, y_train)
    print(f"Best parameters: {grid.best_params_}")
    print(f"Best CV score (f1_micro): {grid.best_score_:.4f}")
    return grid.best_estimator_, grid


def train_model(X_train, y_train, model=None, **kwargs):
    if model is None:
        model = build_model(**kwargs)
    model.fit(X_train, y_train)
    return model
