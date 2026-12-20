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
            raise ValueError("criterion must be 'gini' or 'entropy'.")
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root: TreeNode | None = None
        self.classes_: np.ndarray = np.array([0, 1])
        self.n_classes_: int = 2

    def _impurity(self, counts: np.ndarray, total: np.ndarray | int) -> np.ndarray:
        probs = counts / total
        if self.criterion == "gini":
            return 1.0 - np.sum(probs**2, axis=-1)
        safe = np.where(probs > 0, probs, 1.0)
        return -np.sum(probs * np.log2(safe), axis=-1)

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None]:
        n, n_features = X.shape
        if n < 2 * self.min_samples_leaf:
            return None, None

        parent_counts = np.bincount(y, minlength=self.n_classes_)
        parent_imp = float(self._impurity(parent_counts, n))
        n_left = np.arange(1, n)
        n_right = n - n_left
        leaf_ok = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)
        eye = np.eye(self.n_classes_, dtype=np.int64)

        best_gain, best_feat, best_thresh = 1e-12, None, None
        for feat in range(n_features):
            order = np.argsort(X[:, feat], kind="mergesort")
            x_sorted, y_sorted = X[order, feat], y[order]

            valid = (x_sorted[:-1] < x_sorted[1:]) & leaf_ok
            if not valid.any():
                continue

            left_counts = np.cumsum(eye[y_sorted[:-1]], axis=0)[valid]
            nl, nr = n_left[valid], n_right[valid]
            imp_left = self._impurity(left_counts, nl[:, None])
            imp_right = self._impurity(parent_counts - left_counts, nr[:, None])
            gains = parent_imp - (nl * imp_left + nr * imp_right) / n

            idx = int(np.argmax(gains))
            if gains[idx] > best_gain:
                pos = int(np.flatnonzero(valid)[idx])
                best_gain = float(gains[idx])
                best_feat = feat
                best_thresh = float(0.5 * (x_sorted[pos] + x_sorted[pos + 1]))

        return best_feat, best_thresh

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        counts = np.bincount(y, minlength=self.n_classes_)
        probs = counts / len(y)
        if (
            np.count_nonzero(counts) <= 1
            or len(y) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return TreeNode(probs=probs)

        feat, thresh = self._best_split(X, y)
        if feat is None or thresh is None:
            return TreeNode(probs=probs)

        left_mask = X[:, feat] <= thresh
        return TreeNode(
            feature_index=feat,
            threshold=thresh,
            left=self._build_tree(X[left_mask], y[left_mask], depth + 1),
            right=self._build_tree(X[~left_mask], y[~left_mask], depth + 1),
            probs=probs,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifierScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.root = self._build_tree(X_arr, y_idx, depth=0)
        return self

    def _predict_row(self, row: np.ndarray) -> np.ndarray:
        node = self.root
        while node and node.feature_index is not None and node.threshold is not None:
            node = (
                node.left if row[node.feature_index] <= node.threshold else node.right
            )
        assert node is not None and node.probs is not None
        return node.probs

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if len(X_arr) == 0:
            return np.empty((0, self.n_classes_), dtype=np.float64)
        return np.vstack([self._predict_row(row) for row in X_arr])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def get_depth(self) -> int:
        def _depth(n: TreeNode | None) -> int:
            if not n or n.is_leaf:
                return 0
            return 1 + max(_depth(n.left), _depth(n.right))

        return _depth(self.root)

    def get_n_leaves(self) -> int:
        def _leaves(n: TreeNode | None) -> int:
            if not n:
                return 0
            return 1 if n.is_leaf else _leaves(n.left) + _leaves(n.right)

        return _leaves(self.root)
