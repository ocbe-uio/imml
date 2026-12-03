# License: BSD-3-Clause

import numpy as np
import pandas as pd


def _fill_missing(X: pd.DataFrame, reconstruction) -> pd.DataFrame:
    r"""
    Fill missing values of `X` from a reconstruction.

    Observed values of `X` are kept. The reconstruction is matched to `X` by position, not by index label.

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

    Raises
    ------
    ValueError
        If the shape of `reconstruction` differs from the shape of `X`.
    """
    reconstruction = pd.DataFrame(np.asarray(reconstruction), index=X.index, columns=X.columns)
    return X.fillna(reconstruction)
