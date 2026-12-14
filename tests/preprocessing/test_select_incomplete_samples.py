import pytest
import numpy as np
import pandas as pd

from imml.preprocessing import SelectIncompleteSamples, select_incomplete_samples
from imml import deepmodule_installed

if deepmodule_installed:
    import torch


DATA_TYPES = ["pandas", "numpy"] + (["torch"] if deepmodule_installed else [])


@pytest.fixture
def sample_data():
    X = np.random.default_rng(42).random((20, 10))
    X = pd.DataFrame(X)
    X1, X2, X3 = X.iloc[:, :3], X.iloc[:, 3:5], X.iloc[:, 5:]
    X1.loc[[2,4], :] = np.nan
    X2.loc[1, :] = np.nan
    X3.loc[5, 8:] = np.nan
    Xs_pandas, Xs_numpy = [X1, X2, X3], [X1.values, X2.values, X3.values]
    output = (Xs_pandas, Xs_numpy)
    if deepmodule_installed:
        Xs_torch = [torch.from_numpy(X) for X in Xs_numpy]
        output = output + (Xs_torch,)
    return output


@pytest.fixture
def Xs(request, sample_data):
    return sample_data[DATA_TYPES.index(request.param)]


@pytest.mark.parametrize("use_class", [True, False], ids=["class", "function"])
@pytest.mark.parametrize("Xs", DATA_TYPES, indirect=True)
def test_select_incomplete_samples(use_class, Xs):
    if use_class:
        transformed_Xs = SelectIncompleteSamples().fit_transform(Xs)
    else:
        transformed_Xs = select_incomplete_samples(Xs)
    assert isinstance(transformed_Xs[0], type(Xs[0]))
    expected_values = [4, 4, 4]
    for transformed_X, expected_value in zip(transformed_Xs, expected_values):
        assert len(transformed_X) == expected_value


@pytest.mark.parametrize("Xs", DATA_TYPES, indirect=True)
def test_select_incomplete_samples_return_y(Xs):
    y = np.random.default_rng(42).integers(0, 2, len(Xs[0]))
    if isinstance(Xs[0], pd.DataFrame):
        y = pd.Series(y, index=Xs[0].index)
    elif deepmodule_installed and isinstance(Xs[0], torch.Tensor):
        y = torch.from_numpy(y)
    transformed_Xs, y = select_incomplete_samples(Xs, y=y)
    assert isinstance(transformed_Xs[0], type(Xs[0]))
    expected_values = [4, 4, 4]
    for transformed_X, expected_value in zip(transformed_Xs, expected_values):
        assert len(transformed_X) == expected_value
        assert len(y) == expected_value


@pytest.mark.parametrize("input_type", ["pandas", "numpy"])
def test_select_incomplete_samples_multiple_types(input_type):
    X = np.random.default_rng(42).random((20, 10))
    X = pd.DataFrame(X)
    X1, X2, X3 = X.iloc[:, :3], X.iloc[:, 3:5], X.iloc[:, 5:]
    X1[0] = X1[0].astype("object")
    X1.loc[:, 0] = "loren ipsum"
    X1.loc[[2,4], :] = np.nan
    X2.loc[1, :] = np.nan
    X3.loc[5, 8:] = np.nan
    Xs_pandas, Xs_numpy = [X1, X2, X3], [X1.values, X2.values, X3.values]
    Xs = {"pandas": Xs_pandas, "numpy": Xs_numpy}[input_type]
    transformed_Xs = select_incomplete_samples(Xs)
    assert isinstance(transformed_Xs[0], type(Xs[0]))
    expected_values = [4, 4, 4]
    for transformed_X, expected_value in zip(transformed_Xs, expected_values):
        assert len(transformed_X) == expected_value


if __name__ == "__main__":
    pytest.main()