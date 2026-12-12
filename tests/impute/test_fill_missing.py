import numpy as np
import pandas as pd

from imml.impute._fill_missing import _fill_missing


def test_fill_missing_keeps_observed_and_index():
    X = pd.DataFrame([[1., np.nan], [np.nan, 4.]], index=["a", "b"], columns=["x", "y"])
    reconstruction = np.array([[10., 20.], [30., 40.]])
    filled = _fill_missing(X, reconstruction)
    assert filled.index.tolist() == ["a", "b"]
    assert filled.columns.tolist() == ["x", "y"]
    assert filled.values.tolist() == [[1., 20.], [30., 4.]]
    assert np.isnan(X.values).sum() == 2
