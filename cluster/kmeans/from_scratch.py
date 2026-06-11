from __future__ import annotations

import numpy as np


class KMeansScratch:
    """KMeans clustering trained by alternating assignment and center updates.

    Objective:
        Minimize sum_i ||x_i - mu_{c_i}||^2, where c_i is the assigned cluster.

    Algorithm:
        1. Initialize k centers.
        2. Assign each sample to the nearest center.
        3. Replace each center by the mean of its assigned samples.
        4. Repeat until centers stop moving or max_iter is reached.
    """

    def __init__(
        self,
        n_clusters: int = 2,
        max_iter: int = 100,
        tol: float = 1e-4,
        random_state: int | None = None,
    ):
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1.")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1.")
        if tol < 0:
            raise ValueError("tol must be non-negative.")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None
        self.inertia_history_: list[float] = []
        self.n_iter_: int = 0

    def fit(self, X):
        X = self._validate_X(X)
        n_samples = X.shape[0]
        if n_samples < self.n_clusters:
            raise ValueError("n_samples must be >= n_clusters.")

        centers = self._initialize_centers(X)
        self.inertia_history_.clear()

        for iteration in range(1, self.max_iter + 1):
            distances = self._squared_distances(X, centers)
            labels = np.argmin(distances, axis=1)
            inertia = float(np.sum(distances[np.arange(n_samples), labels]))
            new_centers = self._update_centers(X, labels, centers)

            center_shift = float(np.sqrt(np.sum((new_centers - centers) ** 2)))
            centers = new_centers
            self.inertia_history_.append(inertia)
            self.n_iter_ = iteration

            if center_shift <= self.tol:
                break

        final_distances = self._squared_distances(X, centers)
        final_labels = np.argmin(final_distances, axis=1)
        self.cluster_centers_ = centers
        self.labels_ = final_labels
        self.inertia_ = float(np.sum(final_distances[np.arange(n_samples), final_labels]))
        return self

    def predict(self, X):
        X = self._validate_X(X)
        self._check_is_fitted()
        distances = self._squared_distances(X, self.cluster_centers_)
        return np.argmin(distances, axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_

    def transform(self, X):
        X = self._validate_X(X)
        self._check_is_fitted()
        return np.sqrt(self._squared_distances(X, self.cluster_centers_))

    def _initialize_centers(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        n_samples = X.shape[0]
        chosen = [int(rng.integers(n_samples))]

        # Farthest-first initialization is simple and makes the lab examples stable.
        while len(chosen) < self.n_clusters:
            selected_centers = X[chosen]
            squared_distances = self._squared_distances(X, selected_centers)
            distance_to_nearest_center = np.min(squared_distances, axis=1)
            chosen.append(int(np.argmax(distance_to_nearest_center)))

        return X[chosen].copy()

    def _update_centers(self, X: np.ndarray, labels: np.ndarray, old_centers: np.ndarray) -> np.ndarray:
        new_centers = np.empty_like(old_centers)
        distances_to_old_centers = self._squared_distances(X, old_centers)
        distance_to_assigned_center = distances_to_old_centers[np.arange(X.shape[0]), labels]

        for k in range(self.n_clusters):
            mask = labels == k
            if np.any(mask):
                new_centers[k] = np.mean(X[mask], axis=0)
            else:
                farthest_sample = int(np.argmax(distance_to_assigned_center))
                new_centers[k] = X[farthest_sample]
        return new_centers

    @staticmethod
    def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        diff = X[:, None, :] - centers[None, :, :]
        return np.sum(diff**2, axis=2)

    @staticmethod
    def _validate_X(X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must have shape (n_samples, n_features).")
        if X.shape[0] == 0:
            raise ValueError("X must contain at least one sample.")
        return X

    def _check_is_fitted(self) -> None:
        if self.cluster_centers_ is None or self.labels_ is None or self.inertia_ is None:
            raise ValueError("Call fit before using this method.")
