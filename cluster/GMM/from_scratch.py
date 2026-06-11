from __future__ import annotations

import numpy as np


class GaussianMixtureScratch:
    """Gaussian Mixture Model trained with EM for educational use.

    Objective:
        Maximize sum_i log(sum_k pi_k * N(x_i | mu_k, Sigma_k)).

    EM update rules:
        E-step: gamma_ik = p(z_i=k | x_i)
        M-step: pi_k = N_k / n, mu_k = sum_i gamma_ik x_i / N_k,
                Sigma_k = weighted covariance around mu_k.
    """

    def __init__(
        self,
        n_components: int = 2,
        max_iter: int = 100,
        tol: float = 1e-4,
        reg_covar: float = 1e-6,
        random_state: int | None = None,
    ):
        if n_components < 1:
            raise ValueError("n_components must be at least 1.")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1.")
        if reg_covar < 0:
            raise ValueError("reg_covar must be non-negative.")
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

        self.weights_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covariances_: np.ndarray | None = None
        self.lower_bounds_: list[float] = []
        self.n_iter_: int = 0

    def fit(self, X):
        X = self._validate_X(X)
        n_samples, n_features = X.shape
        if n_samples < self.n_components:
            raise ValueError("n_samples must be >= n_components.")

        self._initialize_parameters(X)
        self.lower_bounds_.clear()

        previous_lower_bound = -np.inf
        for iteration in range(1, self.max_iter + 1):
            log_prob_norm, responsibilities = self._e_step(X)
            self._m_step(X, responsibilities)

            lower_bound = float(np.mean(log_prob_norm))
            self.lower_bounds_.append(lower_bound)
            self.n_iter_ = iteration
            if abs(lower_bound - previous_lower_bound) < self.tol:
                break
            previous_lower_bound = lower_bound
        return self

    def predict_proba(self, X):
        X = self._validate_X(X)
        self._check_is_fitted()
        _, responsibilities = self._e_step(X)
        return responsibilities

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def score_samples(self, X):
        X = self._validate_X(X)
        self._check_is_fitted()
        weighted_log_prob = self._estimate_weighted_log_prob(X)
        return self._logsumexp(weighted_log_prob, axis=1)

    def score(self, X) -> float:
        return float(np.mean(self.score_samples(X)))

    def _initialize_parameters(self, X: np.ndarray) -> None:
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        chosen = [int(rng.integers(n_samples))]

        # Farthest-first initialization reduces the chance that all initial
        # means land in the same obvious cluster on simple lab datasets.
        while len(chosen) < self.n_components:
            selected_means = X[chosen]
            squared_distances = np.sum((X[:, None, :] - selected_means[None, :, :]) ** 2, axis=2)
            distance_to_nearest_mean = np.min(squared_distances, axis=1)
            chosen.append(int(np.argmax(distance_to_nearest_mean)))

        self.means_ = X[chosen].copy()
        self.weights_ = np.full(self.n_components, 1.0 / self.n_components)

        centered = X - np.mean(X, axis=0)
        base_covariance = centered.T @ centered / max(n_samples - 1, 1)
        base_covariance += self.reg_covar * np.eye(n_features)
        self.covariances_ = np.repeat(base_covariance[None, :, :], self.n_components, axis=0)

    def _e_step(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        weighted_log_prob = self._estimate_weighted_log_prob(X)
        log_prob_norm = self._logsumexp(weighted_log_prob, axis=1)
        log_responsibilities = weighted_log_prob - log_prob_norm[:, None]
        responsibilities = np.exp(log_responsibilities)
        return log_prob_norm, responsibilities

    def _m_step(self, X: np.ndarray, responsibilities: np.ndarray) -> None:
        n_samples, n_features = X.shape
        component_counts = responsibilities.sum(axis=0) + 10 * np.finfo(float).eps

        self.weights_ = component_counts / n_samples
        self.means_ = (responsibilities.T @ X) / component_counts[:, None]

        covariances = np.empty((self.n_components, n_features, n_features))
        for k in range(self.n_components):
            diff = X - self.means_[k]
            weighted_diff = responsibilities[:, k][:, None] * diff
            covariance = weighted_diff.T @ diff / component_counts[k]
            covariance += self.reg_covar * np.eye(n_features)
            covariances[k] = covariance
        self.covariances_ = covariances

    def _estimate_weighted_log_prob(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        return self._estimate_log_gaussian_prob(X) + np.log(self.weights_)[None, :]

    def _estimate_log_gaussian_prob(self, X: np.ndarray) -> np.ndarray:
        n_samples, n_features = X.shape
        log_prob = np.empty((n_samples, self.n_components))
        constant = n_features * np.log(2.0 * np.pi)

        for k in range(self.n_components):
            covariance = self.covariances_[k]
            sign, log_det = np.linalg.slogdet(covariance)
            if sign <= 0:
                raise ValueError("Covariance matrix is not positive definite. Increase reg_covar.")
            diff = X - self.means_[k]
            solved = np.linalg.solve(covariance, diff.T).T
            mahalanobis = np.sum(diff * solved, axis=1)
            log_prob[:, k] = -0.5 * (constant + log_det + mahalanobis)
        return log_prob

    @staticmethod
    def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
        max_values = np.max(values, axis=axis, keepdims=True)
        stable_sum = np.sum(np.exp(values - max_values), axis=axis, keepdims=True)
        return np.squeeze(max_values + np.log(stable_sum), axis=axis)

    @staticmethod
    def _validate_X(X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must have shape (n_samples, n_features).")
        if X.shape[0] == 0:
            raise ValueError("X must contain at least one sample.")
        return X

    def _check_is_fitted(self) -> None:
        if self.weights_ is None or self.means_ is None or self.covariances_ is None:
            raise ValueError("Call fit before using this method.")
