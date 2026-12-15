import numpy as np
import pandas as pd
import pytest

from imml import deepmodule_installed
from imml.preprocessing import RemoveMissingSamplesByMod, remove_missing_samples_by_mod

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
    output = [X1, X2, X3], [X1.values, X2.values, X3.values]
    if deepmodule_installed:
        output = (*output, [torch.from_numpy(X) for X in output[1]])
    return output


@pytest.fixture
def Xs(request, sample_data):
    return sample_data[DATA_TYPES.index(request.param)]


@pytest.mark.parametrize("use_class", [True, False], ids=["class", "function"])
@pytest.mark.parametrize("Xs", DATA_TYPES, indirect=True)
def test_remove_missing_sample_by_mod(use_class, Xs):
    if use_class:
        transformed_Xs = RemoveMissingSamplesByMod().fit_transform(Xs)
    else:
        transformed_Xs = remove_missing_samples_by_mod(Xs)
    expected_values = [18, 19, 20]
    for transformed_X, expected_value in zip(transformed_Xs, expected_values):
        assert len(transformed_X) == expected_value


if __name__ == "__main__":
    pytest.main()