from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    roc_auc = (
        float(roc_auc_score(y_true, y_proba))
        if len(np.unique(y_true)) == 2
        else float("nan")
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def make_logreg_pipeline(
    reg_alpha: float = 1.0, max_iter: int = 1000, random_state: int = 42
) -> Pipeline:
    params = inspect.signature(LogisticRegression).parameters
    reg_kwargs = {"alpha": reg_alpha} if "alpha" in params else {"C": 1.0 / reg_alpha}
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=max_iter, random_state=random_state, **reg_kwargs
                ),
            ),
        ]
    )


def tune_and_fit_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv: StratifiedKFold,
    alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
    random_state: int = 42,
) -> tuple[Pipeline, float, dict[str, float]]:
    best_alpha = alphas[0]
    best_score = (-1.0, -1.0, -1.0)
    best_cv: dict[str, float] = {}

    for alpha in alphas:
        f1s, aucs, accs = [], [], []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            pipe = make_logreg_pipeline(reg_alpha=alpha, random_state=random_state)
            pipe.fit(X_train[tr_idx], y_train[tr_idx])
            val_pred = pipe.predict(X_train[val_idx])
            val_proba = pipe.predict_proba(X_train[val_idx])[:, 1]
            m = compute_metrics(y_train[val_idx], val_pred, val_proba)
            f1s.append(m["f1"])
            aucs.append(m["roc_auc"])
            accs.append(m["accuracy"])

        score = (float(np.mean(f1s)), float(np.mean(aucs)), float(np.mean(accs)))
        if score > best_score:
            best_score = score
            best_alpha = alpha
            best_cv = {
                "cv_acc_mean": score[2],
                "cv_f1_mean": score[0],
                "cv_auc_mean": score[1],
            }

    final_model = make_logreg_pipeline(reg_alpha=best_alpha, random_state=random_state)
    final_model.fit(X_train, y_train)
    return final_model, best_alpha, best_cv
