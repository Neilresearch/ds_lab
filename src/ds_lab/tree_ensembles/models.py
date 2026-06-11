from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _gini(y: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    if len(y) == 0:
        return 0.0
    if sample_weight is None:
        p1 = float(np.mean(y == 1))
    else:
        total = float(np.sum(sample_weight))
        if total == 0:
            return 0.0
        p1 = float(np.sum(sample_weight[y == 1]) / total)
    return 1.0 - p1**2 - (1.0 - p1) ** 2


def _majority_class(y: np.ndarray, sample_weight: np.ndarray | None = None) -> int:
    if sample_weight is None:
        return int(np.mean(y) >= 0.5)
    positive = float(np.sum(sample_weight[y == 1]))
    negative = float(np.sum(sample_weight[y == 0]))
    return int(positive >= negative)


@dataclass
class Node:
    prediction: int
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class DecisionTreeScratch:
    """Small CART-style binary classifier for learning, not production."""

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int | None = None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = np.random.default_rng(random_state)
        self.root: Node | None = None
        self.n_features_: int | None = None

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.n_features_ = X.shape[1]
        self.root = self._build(X, y, weights, depth=0)
        return self

    def predict(self, X):
        if self.root is None:
            raise ValueError("Call fit before predict.")
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row, self.root) for row in X], dtype=int)

    def prune_with_validation(self, X_val, y_val):
        if self.root is None:
            raise ValueError("Call fit before pruning.")
        X_val = np.asarray(X_val, dtype=float)
        y_val = np.asarray(y_val, dtype=int)
        self._post_prune(self.root, X_val, y_val)
        return self

    def _build(self, X, y, weights, depth: int) -> Node:
        prediction = _majority_class(y, weights)
        node = Node(prediction=prediction)
        if (
            len(np.unique(y)) == 1
            or len(y) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return node

        split = self._best_split(X, y, weights)
        if split is None:
            return node

        feature, threshold = split
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask
        if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
            return node

        node.feature = feature
        node.threshold = threshold
        left_weights = None if weights is None else weights[left_mask]
        right_weights = None if weights is None else weights[right_mask]
        node.left = self._build(X[left_mask], y[left_mask], left_weights, depth + 1)
        node.right = self._build(X[right_mask], y[right_mask], right_weights, depth + 1)
        return node

    def _best_split(self, X, y, weights):
        n_samples, n_features = X.shape
        feature_ids = np.arange(n_features)
        if self.max_features is not None and self.max_features < n_features:
            feature_ids = self.rng.choice(feature_ids, size=self.max_features, replace=False)

        parent_impurity = _gini(y, weights)
        best_gain = 0.0
        best_split = None
        total_weight = n_samples if weights is None else float(np.sum(weights))

        for feature in feature_ids:
            values = np.unique(X[:, feature])
            if len(values) <= 1:
                continue
            thresholds = (values[:-1] + values[1:]) / 2.0
            for threshold in thresholds:
                left = X[:, feature] <= threshold
                right = ~left
                if left.sum() < self.min_samples_leaf or right.sum() < self.min_samples_leaf:
                    continue
                if weights is None:
                    left_weight = float(left.sum())
                    right_weight = float(right.sum())
                    impurity = (left_weight * _gini(y[left]) + right_weight * _gini(y[right])) / total_weight
                else:
                    left_weight = float(np.sum(weights[left]))
                    right_weight = float(np.sum(weights[right]))
                    impurity = (
                        left_weight * _gini(y[left], weights[left])
                        + right_weight * _gini(y[right], weights[right])
                    ) / total_weight
                gain = parent_impurity - impurity
                if gain > best_gain:
                    best_gain = gain
                    best_split = (int(feature), float(threshold))
        return best_split

    def _predict_one(self, row, node: Node) -> int:
        while not node.is_leaf:
            if row[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.prediction

    def _post_prune(self, node: Node, X_val, y_val):
        if node.is_leaf or len(y_val) == 0:
            return
        left_mask = X_val[:, node.feature] <= node.threshold
        self._post_prune(node.left, X_val[left_mask], y_val[left_mask])
        self._post_prune(node.right, X_val[~left_mask], y_val[~left_mask])

        subtree_pred = np.array([self._predict_one(row, node) for row in X_val])
        leaf_pred = np.full(len(y_val), node.prediction)
        if np.mean(leaf_pred == y_val) >= np.mean(subtree_pred == y_val):
            node.feature = None
            node.threshold = None
            node.left = None
            node.right = None


class AdaBoostScratch:
    def __init__(self, n_estimators: int = 30, learning_rate: float = 1.0, random_state: int = 7):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.estimators_: list[DecisionTreeScratch] = []
        self.alphas_: list[float] = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y01 = np.asarray(y, dtype=int)
        y_signed = np.where(y01 == 1, 1, -1)
        weights = np.full(len(y01), 1.0 / len(y01))
        self.estimators_.clear()
        self.alphas_.clear()

        for i in range(self.n_estimators):
            stump = DecisionTreeScratch(max_depth=1, random_state=self.random_state + i)
            stump.fit(X, y01, sample_weight=weights)
            pred01 = stump.predict(X)
            pred_signed = np.where(pred01 == 1, 1, -1)
            miss = pred_signed != y_signed
            error = float(np.sum(weights[miss]))
            error = min(max(error, 1e-12), 1 - 1e-12)
            if error >= 0.5:
                break
            alpha = self.learning_rate * 0.5 * np.log((1 - error) / error)
            weights *= np.exp(-alpha * y_signed * pred_signed)
            weights /= np.sum(weights)
            self.estimators_.append(stump)
            self.alphas_.append(float(alpha))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        scores = np.zeros(X.shape[0])
        for alpha, estimator in zip(self.alphas_, self.estimators_):
            pred = np.where(estimator.predict(X) == 1, 1, -1)
            scores += alpha * pred
        return (scores >= 0).astype(int)


class RandomForestScratch:
    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int = 7,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.estimators_: list[DecisionTreeScratch] = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.random_state)
        self.estimators_.clear()
        feature_count = X.shape[1]
        max_features = self.max_features or max(1, int(np.sqrt(feature_count)))
        for i in range(self.n_estimators):
            sample_ids = rng.integers(0, len(y), size=len(y))
            tree = DecisionTreeScratch(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features,
                random_state=self.random_state + i,
            )
            tree.fit(X[sample_ids], y[sample_ids])
            self.estimators_.append(tree)
        return self

    def predict(self, X):
        votes = np.array([tree.predict(X) for tree in self.estimators_])
        return (np.mean(votes, axis=0) >= 0.5).astype(int)
