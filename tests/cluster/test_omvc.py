import pytest
oct2py = pytest.importorskip("oct2py")
import importlib
import sys
from unittest.mock import patch

from imml.ampute import Amputer
from imml.cluster import OMVC as estimator
from imml import octavemodule_installed
from tests._sample_data import make_sample_data
from tests.cluster._assertions import assert_cluster_labels, assert_embedding, assert_n_iter


sample_data = make_sample_data(n_samples=8, n_features=5, splits=(2, 4))
ENGINES = ["octave"]


def test_octave_not_installed():
    if octavemodule_installed:
        estimator(engine="octave")
        with patch.dict(sys.modules, {"oct2py": None}):
            import imml as imml_mock
            import imml.cluster.omvc as module_mock
            importlib.reload(imml_mock)
            importlib.reload(module_mock)
            with pytest.raises(ImportError, match="Module 'octave' needs to be installed."):
                estimator(engine="octave")
        importlib.reload(imml_mock)
        importlib.reload(module_mock)
    else:
        with pytest.raises(ImportError, match="Module 'octave' needs to be installed."):
            estimator(engine="octave")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("Xs", sample_data)
def test_default_params(Xs, engine):
    model = estimator(random_state=42, engine=engine)
    n_samples = len(Xs[0])
    labels = model.fit_predict(Xs)
    assert_cluster_labels(labels, n_samples, model.n_clusters)
    assert_embedding(model.embedding_, n_samples, check_finite=True)
    assert len(model.U_) == len(Xs)
    assert len(model.V_) == len(Xs)
    assert_n_iter(model)


def test_invalid_params():
    with pytest.raises(ValueError, match="Invalid engine."):
        estimator(engine='invalid')
    with pytest.raises(ValueError, match="Invalid n_clusters."):
        estimator(n_clusters='invalid')
    with pytest.raises(ValueError, match="Invalid n_clusters."):
        estimator(n_clusters=0)


@pytest.mark.parametrize("engine", ENGINES)
def test_fit_predict(engine):
    n_clusters = 3
    for Xs in sample_data:
        model = estimator(n_clusters=n_clusters, engine=engine, random_state=42)
        n_samples = len(Xs[0])
        labels = model.fit_predict(Xs)
        assert_cluster_labels(labels, n_samples, n_clusters)
        assert_embedding(model.embedding_, n_samples, n_clusters, check_finite=True)
        assert len(model.U_) == len(Xs)
        assert len(model.V_) == len(Xs)
        assert model.U_[0].shape == (n_samples, n_clusters)
        assert model.V_[0].shape == (Xs[0].shape[1], n_clusters)
        assert_n_iter(model)


@pytest.mark.parametrize("engine", ENGINES)
def test_missing_values_handling(engine):
    n_clusters = 2
    for Xs in sample_data:
        model = estimator(n_clusters=n_clusters, engine=engine, random_state=42)
        Xs = Amputer(p= 0.3, random_state=42).fit_transform(Xs)
        n_samples = len(Xs[0])
        labels = model.fit_predict(Xs)
        assert_cluster_labels(labels, n_samples, n_clusters)
        assert_embedding(model.embedding_, n_samples, n_clusters, check_finite=True)
        assert len(model.U_) == len(Xs)
        assert len(model.V_) == len(Xs)
        assert model.U_[0].shape == (n_samples, n_clusters)
        assert model.V_[0].shape == (Xs[0].shape[1], n_clusters)
        assert_n_iter(model)

if __name__ == "__main__":
    pytest.main()
