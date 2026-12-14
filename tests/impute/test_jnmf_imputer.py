import pytest
rpy2 = pytest.importorskip("rpy2")
import numpy as np
import pandas as pd
from rpy2.robjects.packages import importr, PackageNotInstalledError
rbase = importr("base")

from imml.impute import JNMFImputer

try:
    nnTensor = importr("nnTensor")
    nnTensor_installed = True
except PackageNotInstalledError:
    nnTensor_installed = False
estimator = JNMFImputer


@pytest.fixture
def sample_data():
    X = np.random.default_rng(42).random((50, 270))
    X = pd.DataFrame(X)
    X1, X2 = X.iloc[:, :100].copy(), X.iloc[:, 100:].copy()
    X1.loc[[2,4], :] = np.nan
    X2.loc[1, :] = np.nan
    Xs_pandas, Xs_numpy = [X1, X2], [X1.values, X2.values]
    return Xs_pandas, Xs_numpy


@pytest.fixture
def Xs(request, sample_data):
    return sample_data[request.param]


@pytest.mark.skipif(not nnTensor_installed, reason="nnTensor is not installed.")
@pytest.mark.parametrize(
    "Xs", [0, 1], indirect=True, ids=["pandas", "numpy"]
)
def test_default_params(Xs):
    transformer = JNMFImputer(random_state=42)
    transformed_Xs = transformer.fit_transform(Xs)
    assert len(transformed_Xs) == len(Xs)
    assert transformed_Xs[0].shape == Xs[0].shape


@pytest.mark.skipif(not nnTensor_installed, reason="nnTensor is not installed.")
@pytest.mark.parametrize(
    "Xs", [0, 1], indirect=True, ids=["pandas", "numpy"]
)
def test_transform(Xs):
    transformer = JNMFImputer(random_state=42)
    transformer.fit(Xs)
    transformed_Xs = transformer.transform(Xs)
    assert len(transformed_Xs) == len(Xs)
    assert transformed_Xs[0].shape == Xs[0].shape
    assert not any([np.isnan(transformed_X).any().any() for transformed_X in transformed_Xs])


@pytest.mark.skipif(not nnTensor_installed, reason="nnTensor is not installed.")
def test_non_default_index(sample_data):
    Xs = [X.copy() for X in sample_data[0]]
    for X in Xs:
        X.index = [f"s{i}" for i in range(len(X))]
    original = [X.copy() for X in Xs]
    transformed_Xs = JNMFImputer(n_components=3, random_state=42).fit_transform(Xs)
    for X, original_X, transformed_X in zip(Xs, original, transformed_Xs):
        pd.testing.assert_frame_equal(X, original_X)
        assert transformed_X.index.equals(X.index)
        assert not transformed_X.isna().any().any()
        observed = X.notna().values
        assert np.array_equal(transformed_X.values[observed], X.values[observed])


@pytest.mark.skipif(not nnTensor_installed, reason="nnTensor is not installed.")
def test_filling_numpy(sample_data):
    Xs = sample_data[1]
    transformed_Xs = JNMFImputer(filling=True, n_components=3, random_state=42).fit_transform(Xs)
    assert len(transformed_Xs) == len(Xs)
    for X, transformed_X in zip(Xs, transformed_Xs):
        assert isinstance(transformed_X, np.ndarray)
        assert transformed_X.shape == X.shape
        assert not np.isnan(transformed_X).any()


if __name__ == "__main__":
    pytest.main()