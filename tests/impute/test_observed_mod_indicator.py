import pytest
import numpy as np
import pandas as pd
from imml.impute import ObservedModIndicator, get_observed_mod_indicator
from imml import deepmodule_installed

if deepmodule_installed:
    import torch


DATA_TYPES = ["pandas", "numpy"] + (["torch"] if deepmodule_installed else [])


@pytest.fixture
def sample_data():
    X = np.random.default_rng(42).random((5, 5))
    X = pd.DataFrame(X)
    X1, X2 = X.iloc[:, :3].copy(), X.iloc[:, 3:].copy()
    X1.loc[[2,4], :] = np.nan
    X2.loc[1, :] = np.nan
    Xs_pandas, Xs_numpy = [X1, X2], [X1.values, X2.values]
    observed_mod_indicator = pd.DataFrame({
        0: [True, True, False, True, False],
        1: [True, False, True, True, True]
    })
    observed_mod_indicator = observed_mod_indicator.values
    output = (Xs_pandas, Xs_numpy)
    if deepmodule_installed:
        Xs_torch = [torch.from_numpy(X) for X in Xs_numpy]
        observed_mod_indicator_torch = torch.from_numpy(observed_mod_indicator).bool()
        output = output + (Xs_torch, observed_mod_indicator, observed_mod_indicator_torch,)
    else:
        output = output + (observed_mod_indicator,)
    return output


@pytest.fixture
def Xs(request, sample_data):
    return sample_data[DATA_TYPES.index(request.param)]


@pytest.mark.parametrize("Xs", DATA_TYPES, indirect=True)
def test_get_missing_mod_indicator(Xs, sample_data):
    if deepmodule_installed:
        expected_indicator = sample_data[4] if isinstance(Xs[0], torch.Tensor) else sample_data[3]
    else:
        expected_indicator = sample_data[2]
    indicator = get_observed_mod_indicator(Xs)
    np.testing.assert_array_equal(indicator, expected_indicator)


@pytest.mark.parametrize("Xs", DATA_TYPES, indirect=True)
def test_missing_mod_indicator_class(Xs, sample_data):
    if deepmodule_installed:
        expected_indicator = sample_data[4] if isinstance(Xs[0], torch.Tensor) else sample_data[3]
    else:
        expected_indicator = sample_data[2]
    transformer = ObservedModIndicator()
    indicator = transformer.fit_transform(Xs)
    np.testing.assert_array_equal(indicator, expected_indicator)
