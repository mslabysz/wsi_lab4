from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_depth_curves(
    cv_df: pd.DataFrame,
    base_cv: dict[str, float],
    criteria: tuple[str, ...],
    depths: tuple[int | None, ...],
    out_path: Path,
) -> None:
    sl = cv_df[(cv_df["min_samples_split"] == 2) & (cv_df["min_samples_leaf"] == 1)]
    x_labels = [str(d) for d in depths]
    x_pos = np.arange(len(x_labels))
    order = {d: i for i, d in enumerate(depths)}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for crit in criteria:
        sub = sl[sl["criterion"] == crit].copy()
        sub["_ord"] = sub["max_depth"].map(
            lambda v: order[None] if pd.isna(v) else order[int(v)]
        )
        sub = sub.sort_values("_ord")

        axes[0].plot(
            x_pos,
            sub["train_acc_mean"],
            marker="o",
            linestyle="--",
            label=f"{crit} train",
        )
        axes[0].plot(x_pos, sub["val_acc_mean"], marker="s", label=f"{crit} CV val")
        axes[0].fill_between(
            x_pos,
            sub["val_acc_mean"] - sub["val_acc_std"],
            sub["val_acc_mean"] + sub["val_acc_std"],
            alpha=0.15,
        )

        axes[1].plot(x_pos, sub["val_auc_mean"], marker="o", label=f"{crit} CV AUC")
        axes[1].fill_between(
            x_pos,
            sub["val_auc_mean"] - sub["val_auc_std"],
            sub["val_auc_mean"] + sub["val_auc_std"],
            alpha=0.15,
        )

    axes[0].axhline(
        base_cv["cv_acc_mean"], color="black", linestyle=":", label="LogReg CV acc"
    )
    axes[0].set_title("5-fold CV Accuracy vs max_depth (split=2, leaf=1)")
    axes[0].set_ylabel("Accuracy")

    axes[1].axhline(
        base_cv["cv_auc_mean"], color="black", linestyle=":", label="LogReg CV AUC"
    )
    axes[1].set_title("5-fold CV ROC-AUC vs max_depth (split=2, leaf=1)")
    axes[1].set_ylabel("ROC-AUC")

    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("max_depth")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path / "depth_curves.png", dpi=150)
    plt.close(fig)


def plot_regularization_effects(
    cv_df: pd.DataFrame,
    criteria: tuple[str, ...],
    min_splits: tuple[int, ...],
    min_leaves: tuple[int, ...],
    out_path: Path,
) -> None:
    sub = cv_df[cv_df["max_depth"].isna()]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for crit in criteria:
        for split in min_splits:
            s = sub[
                (sub["criterion"] == crit) & (sub["min_samples_split"] == split)
            ].sort_values("min_samples_leaf")
            label = f"{crit}, split={split}"
            axes[0].plot(
                s["min_samples_leaf"], s["val_f1_mean"], marker="o", label=label
            )
            axes[1].plot(
                s["min_samples_leaf"], s["overfit_gap_acc"], marker="s", label=label
            )

    axes[0].set_title("5-fold CV F1 vs min_samples_leaf (max_depth=None)")
    axes[0].set_ylabel("CV F1-score")
    axes[1].set_title("Overfitting gap (train - CV val acc) vs min_samples_leaf")
    axes[1].set_ylabel("Accuracy gap")

    for ax in axes:
        ax.set_xticks(min_leaves)
        ax.set_xlabel("min_samples_leaf")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path / "regularization_effects.png", dpi=150)
    plt.close(fig)
