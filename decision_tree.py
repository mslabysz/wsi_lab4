from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TreeNode:

    feature_index: int | None = None
    threshold: float | None = None
    left: TreeNode | None = None
    right: TreeNode | None = None
    probs: np.ndarray | None = None

    @property
    def is_leaf(self) -> bool:
        return self.feature_index is None


class DecisionTreeClassifierScratch:

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None:
        if criterion not in {"gini", "entropy"}:
            raise ValueError(
                f"Unsupported criterion: {criterion}. Use 'gini' or 'entropy'."
            )
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be >= 0 or None.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2.")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1.")

        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self.root: TreeNode | None = None
        self.classes_: np.ndarray = np.array([0, 1])
        self.n_classes_: int = 2
        self.n_features_: int = 0

    def _impurity_from_counts(
        self, counts: np.ndarray, total: np.ndarray | int
    ) -> np.ndarray | float:
        probs = counts / total
        if self.criterion == "gini":
            return 1.0 - np.sum(probs**2, axis=-1)
        safe_probs = np.where(probs > 0, probs, 1.0)
        return -np.sum(probs * np.log2(safe_probs), axis=-1)

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        if n_samples < 2 * self.min_samples_leaf:
            return None, None, 0.0

        parent_counts = np.bincount(y, minlength=self.n_classes_)
        parent_impurity = float(self._impurity_from_counts(parent_counts, n_samples))

        best_gain = 1e-12
        best_feature: int | None = None
        best_threshold: float | None = None

        eye = np.eye(self.n_classes_, dtype=np.int64)
        n_left_all = np.arange(1, n_samples)[:, None]
        n_right_all = n_samples - n_left_all
        leaf_ok = (n_left_all[:, 0] >= self.min_samples_leaf) & (
            n_right_all[:, 0] >= self.min_samples_leaf
        )

        for feat_idx in range(n_features):
            col = X[:, feat_idx]
            order = np.argsort(col, kind="mergesort")
            x_sorted = col[order]
            y_sorted = y[order]

            valid = (x_sorted[:-1] < x_sorted[1:]) & leaf_ok
            if not np.any(valid):
                continue

            left_counts = np.cumsum(eye[y_sorted[:-1]], axis=0)[valid]
            right_counts = parent_counts - left_counts
            nl = n_left_all[valid]
            nr = n_right_all[valid]

            imp_left = self._impurity_from_counts(left_counts, nl)
            imp_right = self._impurity_from_counts(right_counts, nr)
            weighted_imp = (nl[:, 0] * imp_left + nr[:, 0] * imp_right) / n_samples
            gains = parent_impurity - weighted_imp

            local_idx = int(np.argmax(gains))
            gain = float(gains[local_idx])
            if gain > best_gain:
                split_pos = int(np.flatnonzero(valid)[local_idx])
                best_gain = gain
                best_feature = feat_idx
                best_threshold = float(
                    0.5 * (x_sorted[split_pos] + x_sorted[split_pos + 1])
                )

        return best_feature, best_threshold, best_gain

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        counts = np.bincount(y, minlength=self.n_classes_)
        probs = counts.astype(np.float64) / len(y)

        if (
            np.count_nonzero(counts) <= 1
            or len(y) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return TreeNode(probs=probs)

        feat_idx, thresh, _ = self._best_split(X, y)
        if feat_idx is None or thresh is None:
            return TreeNode(probs=probs)

        left_mask = X[:, feat_idx] <= thresh
        return TreeNode(
            feature_index=feat_idx,
            threshold=thresh,
            left=self._build_tree(X[left_mask], y[left_mask], depth + 1),
            right=self._build_tree(X[~left_mask], y[~left_mask], depth + 1),
            probs=probs,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifierScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2:
            raise ValueError("Expected 2D array for X.")
        if len(X_arr) == 0:
            raise ValueError("Cannot fit on empty dataset.")
        if len(X_arr) != len(y_arr):
            raise ValueError("X and y must have the same number of samples.")
        if np.isnan(X_arr).any():
            raise ValueError("Input X contains NaN values.")

        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_ = X_arr.shape[1]
        self.root = self._build_tree(X_arr, y_idx, depth=0)
        return self

    def _predict_row(self, row: np.ndarray) -> np.ndarray:
        node = self.root
        while node is not None and not node.is_leaf:
            if node.feature_index is None or node.threshold is None:
                break
            node = (
                node.left if row[node.feature_index] <= node.threshold else node.right
            )
        if node is None or node.probs is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        return node.probs

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.root is None:
            raise RuntimeError("Model must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError("Expected 2D array for X.")
        if len(X_arr) == 0:
            return np.empty((0, self.n_classes_), dtype=np.float64)
        return np.vstack([self._predict_row(row) for row in X_arr])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        if len(probs) == 0:
            return np.empty((0,), dtype=self.classes_.dtype)
        return self.classes_[np.argmax(probs, axis=1)]

    def get_depth(self) -> int:

        def _depth(node: TreeNode | None) -> int:
            if node is None or node.is_leaf:
                return 0
            return 1 + max(_depth(node.left), _depth(node.right))

        return _depth(self.root)

    def get_n_leaves(self) -> int:

        def _leaves(node: TreeNode | None) -> int:
            if node is None:
                return 0
            if node.is_leaf:
                return 1
            return _leaves(node.left) + _leaves(node.right)

        return _leaves(self.root)
