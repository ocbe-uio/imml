# License: BSD-3-Clause

import numpy as np
import pandas as pd


def _fill_missing(X: pd.DataFrame, reconstruction) -> pd.DataFrame:
    r"""
    Fill the missing values of `X` with the values of `reconstruction`, keeping the observed values.

    Parameters
    ----------
    X : pd.DataFrame of shape (n_samples, n_features)
        Data with missing values.
    reconstruction : array-like of shape (n_samples, n_features)
        Complete reconstruction of `X`, with rows and columns in the same order as `X`.

    Returns
    -------
    filled_X : pd.DataFrame of shape (n_samples, n_features)
        Copy of `X` with the same index and columns, where missing values come from `reconstruction`.
    """
    reconstruction = pd.DataFrame(np.asarray(reconstruction), index=X.index, columns=X.columns)
    return X.fillna(reconstruction)
