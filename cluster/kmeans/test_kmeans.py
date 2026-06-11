from __future__ import annotations

import numpy as np

from from_scratch import KMeansScratch


def make_two_cluster_data() -> np.ndarray:
    rng = np.random.default_rng(5)
    left = rng.normal(loc=[-3.0, 0.0], scale=[0.25, 0.25], size=(60, 2))
    right = rng.normal(loc=[3.0, 0.0], scale=[0.25, 0.25], size=(60, 2))
    return np.vstack([left, right])


def test_fit_shapes_and_attributes() -> None:
    X = make_two_cluster_data()
    model = KMeansScratch(n_clusters=2, random_state=2, max_iter=50).fit(X)

    assert model.cluster_centers_.shape == (2, 2)
    assert model.labels_.shape == (120,)
    assert isinstance(model.inertia_, float)
    assert model.n_iter_ >= 1


def test_separates_clear_groups() -> None:
    X = make_two_cluster_data()
    model = KMeansScratch(n_clusters=2, random_state=2, max_iter=50).fit(X)
    labels = model.labels_

    first_majority = np.bincount(labels[:60], minlength=2).max()
    second_majority = np.bincount(labels[60:], minlength=2).max()
    assert first_majority >= 58
    assert second_majority >= 58
    assert labels[:60].mean() != labels[60:].mean()


def test_inertia_does_not_increase() -> None:
    X = make_two_cluster_data()
    model = KMeansScratch(n_clusters=2, random_state=2, max_iter=10, tol=0.0).fit(X)
    diffs = np.diff(model.inertia_history_)

    assert np.all(diffs <= 1e-8)


def test_predict_uses_nearest_center() -> None:
    X = make_two_cluster_data()
    model = KMeansScratch(n_clusters=2, random_state=2, max_iter=50).fit(X)
    predictions = model.predict(np.array([[-3.2, 0.0], [3.2, 0.0]]))

    distances = model.transform(np.array([[-3.2, 0.0], [3.2, 0.0]]))
    np.testing.assert_array_equal(predictions, np.argmin(distances, axis=1))
    assert predictions[0] != predictions[1]


def test_empty_cluster_is_reinitialized() -> None:
    X = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]])
    model = KMeansScratch(n_clusters=3, random_state=0, max_iter=5).fit(X)

    assert model.cluster_centers_.shape == (3, 2)
    assert np.all(np.isfinite(model.cluster_centers_))
    assert np.isfinite(model.inertia_)


def test_fit_predict_matches_labels() -> None:
    X = make_two_cluster_data()
    model = KMeansScratch(n_clusters=2, random_state=2, max_iter=50)
    labels = model.fit_predict(X)

    np.testing.assert_array_equal(labels, model.labels_)


if __name__ == "__main__":
    test_fit_shapes_and_attributes()
    test_separates_clear_groups()
    test_inertia_does_not_increase()
    test_predict_uses_nearest_center()
    test_empty_cluster_is_reinitialized()
    test_fit_predict_matches_labels()
    print("KMeans tests passed")
