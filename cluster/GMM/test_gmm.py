from __future__ import annotations

import numpy as np

from from_scratch import GaussianMixtureScratch


def make_two_cluster_data() -> np.ndarray:
    rng = np.random.default_rng(3)
    left = rng.normal(loc=[-3.0, 0.0], scale=[0.35, 0.30], size=(80, 2))
    right = rng.normal(loc=[3.0, 0.0], scale=[0.35, 0.30], size=(80, 2))
    return np.vstack([left, right])


def test_responsibilities_are_probabilities() -> None:
    X = make_two_cluster_data()
    model = GaussianMixtureScratch(n_components=2, random_state=4, max_iter=80).fit(X)
    responsibilities = model.predict_proba(X)

    assert responsibilities.shape == (160, 2)
    np.testing.assert_allclose(responsibilities.sum(axis=1), np.ones(160), atol=1e-8)
    assert np.all(responsibilities >= 0.0)


def test_separates_clear_gaussian_groups() -> None:
    X = make_two_cluster_data()
    model = GaussianMixtureScratch(n_components=2, random_state=4, max_iter=80).fit(X)
    labels = model.predict(X)

    first_majority = np.bincount(labels[:80], minlength=2).max()
    second_majority = np.bincount(labels[80:], minlength=2).max()
    assert first_majority >= 75
    assert second_majority >= 75
    assert labels[:80].round().mean() != labels[80:].round().mean()


def test_average_log_likelihood_does_not_decrease() -> None:
    X = make_two_cluster_data()
    model = GaussianMixtureScratch(n_components=2, random_state=4, max_iter=20, tol=0.0).fit(X)
    diffs = np.diff(model.lower_bounds_)

    assert len(model.lower_bounds_) == 20
    assert np.all(diffs >= -1e-8)


def test_score_samples_shape() -> None:
    X = make_two_cluster_data()
    model = GaussianMixtureScratch(n_components=2, random_state=4, max_iter=80).fit(X)
    scores = model.score_samples(X[:5])

    assert scores.shape == (5,)
    assert np.all(np.isfinite(scores))


if __name__ == "__main__":
    test_responsibilities_are_probabilities()
    test_separates_clear_gaussian_groups()
    test_average_log_likelihood_does_not_decrease()
    test_score_samples_shape()
    print("GMM tests passed")
