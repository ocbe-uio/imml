import pytest

from imml.ampute import Amputer
from imml.cluster import MONET
from tests._sample_data import make_sample_data
from tests.cluster._assertions import assert_cluster_labels_with_missing

sample_data = make_sample_data(n_samples=15, n_features=10, splits=(3, 5))


@pytest.mark.parametrize("Xs", sample_data)
def test_default_params(Xs):
    model = MONET()
    n_samples = len(Xs[0])
    labels = model.fit_predict(Xs)
    assert_cluster_labels_with_missing(labels, model.n_clusters_, n_samples=n_samples)
    assert model.total_weight_ > 0


def test_custom_parameters():
    Xs = sample_data[0]
    n_samples = len(Xs[0])
    try:
        init_modules = {'module1': list(Xs[0].index[:10]),
                        'module2': list(Xs[0].index[10:]),
                        }
        model = MONET(random_state=42, percentile_remove_edge=20, init_modules=init_modules, verbose=True)
    except AttributeError:
        model = MONET(random_state=42, percentile_remove_edge=10, verbose=True, min_mod_size=1)
    labels = model.fit_predict(Xs)
    assert_cluster_labels_with_missing(labels, model.n_clusters_, n_samples=n_samples)
    assert model.total_weight_ > 0


def test_invalid_params():
    estimator = MONET
    with pytest.raises(ValueError, match="Invalid similarity_mode."):
        estimator(similarity_mode='invalid')


@pytest.mark.parametrize("Xs", sample_data)
def test_fit_predict(Xs):
    model = MONET(random_state=42, verbose=True)
    n_samples = len(Xs[0])
    labels = model.fit_predict(Xs)
    assert_cluster_labels_with_missing(labels, model.n_clusters_, n_samples=n_samples)
    assert model.total_weight_ > 0


@pytest.mark.parametrize("Xs", sample_data)
def test_missing_values_handling(Xs):
    model = MONET(random_state=42, verbose=True)
    Xs = Amputer(p= 0.3, random_state=42).fit_transform(Xs)
    labels = model.fit_predict(Xs)
    assert_cluster_labels_with_missing(labels, model.n_clusters_)
    assert model.total_weight_ > 0


if __name__ == "__main__":
    pytest.main()
