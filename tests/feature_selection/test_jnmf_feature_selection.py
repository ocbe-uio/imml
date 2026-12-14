import pytest
rpy2 = pytest.importorskip("rpy2")
import numpy as np
import pandas as pd
from rpy2.robjects.packages import importr, PackageNotInstalledError
rbase = importr("base")

from imml.ampute import Amputer
from imml.feature_selection import JNMFFeatureSelector

try:
    nnTensor = importr("nnTensor")
    nnTensor_installed = True
except PackageNotInstalledError:
    nnTensor_installed = False
estimator = JNMFFeatureSelector


@pytest.fixture
def sample_data():
    X = np.random.default_rng(42).random((20, 50))
    X = pd.DataFrame(X)
    X1, X2, X3 = X.iloc[:, :20], X.iloc[:, 20:30], X.iloc[:, 30:]
    Xs_pandas, Xs_numpy = [X1, X2, X3], [X1.values, X2.values, X3.values]
    return Xs_pandas, Xs_numpy


@pytest.fixture
def Xs(request, sample_data):
    return sample_data[request.param]


@pytest.mark.skipif(not nnTensor_installed, reason="nnTensor is not installed.")
@pytest.mark.parametrize("Xs", [0, 1], indirect=True, ids=["pandas", "numpy"])
def test_default_params(Xs):
    transformer = estimator(random_state=42)
    transformer.fit(Xs)
    assert hasattr(transformer, 'selected_features_')
    assert hasattr(transformer, 'weights_')
    assert (len(transformer.selected_features_) == transformer.n_components)
    assert (len(transformer.selected_features_) == len(transformer.weights_))

@pytest.mark.skipif(not nnTensor_installed, reason="nnTensor is not installed.")
@pytest.mark.parametrize("Xs", [0, 1], indirect=True, ids=["pandas", "numpy"])
def test_fit(Xs):
    n_components = 5
    transformer = estimator(n_components=n_components, max_iter=10, random_state=42)
    transformer.fit(Xs)
    assert hasattr(transformer, 'selected_features_')
    assert hasattr(transformer, 'weights_')
    assert (len(transformer.selected_features_) == transformer.n_components)
    assert (len(transformer.selected_features_) == len(transformer.weights_))

@pytest.mark.skipif(not nnTensor_installed, reason="nnTensor is not installed.")
@pytest.mark.parametrize("Xs", [0, 1], indirect=True, ids=["pandas", "numpy"])
def test_transform(Xs):
    n_components = 5
    transformer = estimator(n_components=n_components, random_state=42)
    n_samples = len(Xs[0])
    transformer.fit(Xs)
    transformed_X = transformer.transform(Xs)
    transformed_X = np.concatenate(transformed_X, axis=1)
    assert transformed_X.shape == (n_samples, n_components)

@pytest.mark.skipif(not nnTensor_installed, reason="nnTensor is not installed.")
@pytest.mark.parametrize("select_by", ["max", "component", "average"])
@pytest.mark.parametrize("Xs", [0, 1], indirect=True, ids=["pandas", "numpy"])
def test_param_selectby(Xs, select_by):
    n_components = 5
    transformer = estimator(n_components=n_components, select_by=select_by, random_state=42)
    n_samples = len(Xs[0])
    transformed_X = transformer.fit_transform(Xs)
    transformed_X = np.concatenate(transformed_X, axis=1)
    assert transformed_X.shape == (n_samples, n_components)
    assert hasattr(transformer, 'selected_features_')
    assert hasattr(transformer, 'weights_')
    assert (len(transformer.selected_features_) == transformer.n_components)
    assert (len(transformer.selected_features_) == len(transformer.weights_))

@pytest.mark.skipif(not nnTensor_installed, reason="nnTensor is not installed.")
@pytest.mark.parametrize("Xs", [0, 1], indirect=True, ids=["pandas", "numpy"])
def test_missing_values_handling(Xs):
    n_components = 5
    transformer = estimator(n_components=n_components, random_state=42)
    Xs = Amputer(p= 0.3, random_state=42).fit_transform(Xs)
    n_samples = len(Xs[0])
    transformed_X = transformer.fit_transform(Xs)
    transformed_X = np.concatenate(transformed_X, axis=1)
    assert transformed_X.shape == (n_samples, n_components)
    assert hasattr(transformer, 'selected_features_')
    assert hasattr(transformer, 'weights_')
    assert (len(transformer.selected_features_) == transformer.n_components)
    assert (len(transformer.selected_features_) == len(transformer.weights_))


@pytest.mark.skipif(not nnTensor_installed, reason="nnTensor is not installed.")
def test_invalid_params(sample_data):
    with pytest.raises(ValueError, match="Invalid select_by"):
        estimator(select_by="invalid")


if __name__ == "__main__":
    pytest.main()