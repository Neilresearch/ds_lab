from __future__ import annotations

import numpy as np

from from_scratch import KMeansScratch


def make_demo_data() -> np.ndarray:
    rng = np.random.default_rng(9)
    cluster_a = rng.normal(loc=[-3.0, -0.5], scale=[0.4, 0.3], size=(90, 2))
    cluster_b = rng.normal(loc=[2.5, 0.5], scale=[0.5, 0.35], size=(90, 2))
    cluster_c = rng.normal(loc=[0.0, 3.5], scale=[0.35, 0.5], size=(70, 2))
    return np.vstack([cluster_a, cluster_b, cluster_c])


def main() -> None:
    X = make_demo_data()
    model = KMeansScratch(n_clusters=3, random_state=4, max_iter=100, tol=1e-5)
    model.fit(X)

    print("cluster centers:")
    print(np.round(model.cluster_centers_, 3))
    print(f"iterations: {model.n_iter_}")
    print(f"final inertia: {model.inertia_:.3f}")
    print("inertia history:")
    print(np.round(model.inertia_history_, 3))
    print("first ten labels:")
    print(model.labels_[:10])
    print("distances from first five samples to each center:")
    print(np.round(model.transform(X[:5]), 3))


if __name__ == "__main__":
    main()
