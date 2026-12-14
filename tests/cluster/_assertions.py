import numpy as np


def assert_labels(labels, n_samples=None):
    assert labels is not None
    if n_samples is not None:
        assert len(labels) == n_samples


def assert_cluster_labels(labels, n_samples, n_clusters, max_label=None):
    assert_labels(labels, n_samples)
    assert len(np.unique(labels)) == n_clusters
    assert min(labels) == 0
    if max_label is None:
        max_label = n_clusters - 1
    assert max(labels) == max_label
    assert not np.isnan(labels).any()


def assert_cluster_labels_in_range(labels, n_samples, n_clusters):
    assert_labels(labels, n_samples)
    assert not np.isnan(labels).any()
    assert min(labels) == 0
    assert max(labels) < n_clusters


def assert_cluster_labels_with_missing(labels, n_clusters, n_samples=None):
    assert_labels(labels, n_samples)
    observed_labels = labels[~np.isnan(labels)]
    assert len(np.unique(observed_labels)) == n_clusters
    assert np.nanmin(labels) == 0
    assert np.nanmax(labels) == (n_clusters - 1)


def assert_embedding(embedding, n_samples, n_clusters=None, check_finite=False):
    if check_finite:
        assert not np.isnan(embedding).any()
    if n_clusters is None:
        assert embedding.shape[0] == n_samples
    else:
        assert embedding.shape == (n_samples, n_clusters)


def assert_n_iter(model):
    assert model.n_iter_ > 0
