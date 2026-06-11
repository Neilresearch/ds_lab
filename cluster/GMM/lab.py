from __future__ import annotations

import numpy as np

from from_scratch import GaussianMixtureScratch


def make_demo_data() -> np.ndarray:
    rng = np.random.default_rng(7)
    cluster_a = rng.multivariate_normal(mean=[-2.5, 0.0], cov=[[0.5, 0.2], [0.2, 0.4]], size=120)
    cluster_b = rng.multivariate_normal(mean=[2.5, 1.0], cov=[[0.7, -0.25], [-0.25, 0.5]], size=120)
    cluster_c = rng.multivariate_normal(mean=[0.0, 4.0], cov=[[0.4, 0.0], [0.0, 0.6]], size=80)
    return np.vstack([cluster_a, cluster_b, cluster_c])


def main() -> None:
    X = make_demo_data()
    model = GaussianMixtureScratch(n_components=3, random_state=11, max_iter=100, tol=1e-5)
    model.fit(X)

    print("weights:")
    print(np.round(model.weights_, 3))
    print("means:")
    print(np.round(model.means_, 3))
    print("covariances:")
    print(np.round(model.covariances_, 3))
    print(f"iterations: {model.n_iter_}")
    print(f"final average log likelihood: {model.lower_bounds_[-1]:.3f}")
    print("first five soft assignments:")
    print(np.round(model.predict_proba(X[:5]), 3))


if __name__ == "__main__":
    main()
