from __future__ import annotations

import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from baseline import compute_metrics, tune_and_fit_baseline
from data_loader import WineData, load_wine_data
from decision_tree import DecisionTreeClassifierScratch
from plots import plot_depth_curves, plot_regularization_effects

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
CRITERIA = ("gini", "entropy")
DEPTHS: tuple[int | None, ...] = (1, 2, 3, 4, 5, 7, 10, None)
MIN_SPLITS = (2, 10, 25)
MIN_LEAVES = (1, 5, 15)


def _predict_and_evaluate(model: Any, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    proba_all = model.predict_proba(X)
    y_pred = model.classes_[np.argmax(proba_all, axis=1)]
    return compute_metrics(y, y_pred, proba_all[:, 1])


def cross_validate_tree_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv: StratifiedKFold,
) -> pd.DataFrame:
    splits = list(cv.split(X_train, y_train))
    rows: list[dict[str, object]] = []

    for crit, depth, min_split, min_leaf in product(
        CRITERIA, DEPTHS, MIN_SPLITS, MIN_LEAVES
    ):
        fold_stats: list[dict[str, float]] = []
        for tr_idx, val_idx in splits:
            X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
            X_val, y_val = X_train[val_idx], y_train[val_idx]

            t0 = time.perf_counter()
            clf = DecisionTreeClassifierScratch(
                criterion=crit,
                max_depth=depth,
                min_samples_split=min_split,
                min_samples_leaf=min_leaf,
            ).fit(X_tr, y_tr)
            fit_ms = (time.perf_counter() - t0) * 1000.0

            train_acc = float(np.mean(clf.predict(X_tr) == y_tr))
            val_m = _predict_and_evaluate(clf, X_val, y_val)
            fold_stats.append(
                {
                    "train_acc": train_acc,
                    "val_acc": val_m["accuracy"],
                    "val_f1": val_m["f1"],
                    "val_auc": val_m["roc_auc"],
                    "actual_depth": float(clf.get_depth()),
                    "n_leaves": float(clf.get_n_leaves()),
                    "fit_ms": fit_ms,
                }
            )

        fdf = pd.DataFrame(fold_stats)
        rows.append(
            {
                "criterion": crit,
                "max_depth": depth,
                "min_samples_split": min_split,
                "min_samples_leaf": min_leaf,
                "actual_depth_mean": fdf["actual_depth"].mean(),
                "n_leaves_mean": fdf["n_leaves"].mean(),
                "fit_ms_mean": fdf["fit_ms"].mean(),
                "train_acc_mean": fdf["train_acc"].mean(),
                "val_acc_mean": fdf["val_acc"].mean(),
                "val_acc_std": fdf["val_acc"].std(ddof=1),
                "val_f1_mean": fdf["val_f1"].mean(),
                "val_f1_std": fdf["val_f1"].std(ddof=1),
                "val_auc_mean": fdf["val_auc"].mean(),
                "val_auc_std": fdf["val_auc"].std(ddof=1),
                "overfit_gap_acc": fdf["train_acc"].mean() - fdf["val_acc"].mean(),
            }
        )

    return pd.DataFrame(rows)


def _evaluate_variant(
    data: WineData, label: str, cv: StratifiedKFold
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    cv_df = cross_validate_tree_grid(data.X_train, data.y_train, cv)
    best = cv_df.sort_values(
        by=["val_f1_mean", "val_auc_mean", "val_acc_mean"], ascending=False
    ).iloc[0]

    best_depth = None if pd.isna(best["max_depth"]) else int(best["max_depth"])
    depth_label = "None" if best_depth is None else str(best_depth)

    best_tree = DecisionTreeClassifierScratch(
        criterion=str(best["criterion"]),
        max_depth=best_depth,
        min_samples_split=int(best["min_samples_split"]),
        min_samples_leaf=int(best["min_samples_leaf"]),
    ).fit(data.X_train, data.y_train)
    tree_test_m = _predict_and_evaluate(best_tree, data.X_test, data.y_test)

    base_model, best_alpha, base_cv = tune_and_fit_baseline(
        data.X_train, data.y_train, cv
    )
    base_test_m = _predict_and_evaluate(base_model, data.X_test, data.y_test)

    rows = [
        {
            "variant": label,
            "model": (
                f"DecisionTree({best['criterion']}, depth={depth_label}, "
                f"split={int(best['min_samples_split'])}, leaf={int(best['min_samples_leaf'])})"
            ),
            "cv_acc_mean": best["val_acc_mean"],
            "cv_f1_mean": best["val_f1_mean"],
            "cv_auc_mean": best["val_auc_mean"],
            **tree_test_m,
        },
        {
            "variant": label,
            "model": f"LogReg(alpha={best_alpha})",
            **base_cv,
            **base_test_m,
        },
    ]
    return cv_df, rows


def run_all_experiments(
    output_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    main_data = load_wine_data(threshold=6, deduplicate=True)
    print(
        f"Dataset (deduplicated): n={main_data.n_total} "
        f"(removed {main_data.n_duplicates_removed} duplicates), "
        f"train={len(main_data.y_train)}, test={len(main_data.y_test)}, "
        f"pos_rate={main_data.y_train.mean():.3f}"
    )

    cv_df, main_rows = _evaluate_variant(main_data, "dedup_thr6", cv)
    cv_df.to_csv(out_path / "tree_cv_results.csv", index=False)

    comp_df = pd.DataFrame(main_rows)
    comp_df.to_csv(out_path / "model_comparison.csv", index=False)
    print("\n=== Main comparison (CV selection -> single test evaluation) ===")
    cols = [
        "model",
        "cv_f1_mean",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    print(comp_df[cols].to_string(index=False))

    base_cv = {
        "cv_acc_mean": float(comp_df.iloc[1]["cv_acc_mean"]),
        "cv_auc_mean": float(comp_df.iloc[1]["cv_auc_mean"]),
    }
    plot_depth_curves(cv_df, base_cv, CRITERIA, DEPTHS, out_path)
    plot_regularization_effects(cv_df, CRITERIA, MIN_SPLITS, MIN_LEAVES, out_path)

    variant_rows = list(main_rows)
    for label, thr, dedup in (
        ("raw_with_dups_thr6", 6, False),
        ("dedup_imbalanced_thr7", 7, True),
    ):
        v_data = load_wine_data(threshold=thr, deduplicate=dedup)
        _, v_rows = _evaluate_variant(v_data, label, cv)
        variant_rows.extend(v_rows)

    variants_df = pd.DataFrame(variant_rows)
    variants_df.to_csv(out_path / "dataset_variants.csv", index=False)
    print("\n=== Dataset variants comparison (test metrics) ===")
    v_cols = ["variant", "model", "cv_f1_mean", "accuracy", "f1", "roc_auc"]
    print(variants_df[v_cols].to_string(index=False))
    print(f"\nSaved artifacts to: {out_path}")
    return cv_df, comp_df


if __name__ == "__main__":
    run_all_experiments()
