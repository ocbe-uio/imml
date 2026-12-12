import pytest
import numpy as np
import pandas as pd
from imml.impute import DFMFImputer, JNMFImputer, MOFAImputer
from imml.impute._fill_missing import _fill_missing

N_SAMPLES = 50
IMPUTERS = {
    "mofa": lambda: MOFAImputer(n_components=2, random_state=42),
    "dfmf": lambda: DFMFImputer(n_components=2, random_state=42),
    "jnmf": lambda: JNMFImputer(n_components=3, random_state=42),
}
INDEXES = {
    "string": [f"s{i}" for i in range(N_SAMPLES)],
    "shuffled_int": list(np.random.default_rng(1).permutation(N_SAMPLES)),
    "duplicated": [i // 2 for i in range(N_SAMPLES)],
}


def make_data(index=None):
    X = pd.DataFrame(np.random.default_rng(42).random((N_SAMPLES, 190)))
    X1, X2 = X.iloc[:, :100].copy(), X.iloc[:, 100:].copy()
    X1.loc[[2, 4], :] = np.nan
    X2.loc[1, :] = np.nan
    if index is not None:
        X1.index = X2.index = index
    return [X1, X2]


@pytest.fixture(scope="module")
def default_index_outputs():
    return {name: [o.values for o in make().fit_transform(make_data())] for name, make in IMPUTERS.items()}


@pytest.mark.parametrize("index_name", INDEXES)
@pytest.mark.parametrize("name", IMPUTERS)
def test_values_do_not_depend_on_index(name, index_name, default_index_outputs):
    Xs = make_data(INDEXES[index_name])
    original = [X.copy() for X in Xs]
    transformed_Xs = IMPUTERS[name]().fit_transform(Xs)
    for X, original_X, transformed_X, expected in zip(Xs, original, transformed_Xs, default_index_outputs[name]):
        pd.testing.assert_frame_equal(X, original_X)
        assert transformed_X.index.equals(X.index)
        assert transformed_X.columns.equals(X.columns)
        assert np.array_equal(transformed_X.values, expected)


@pytest.mark.parametrize("name", IMPUTERS)
def test_numpy_input_not_mutated_and_complete(name):
    Xs = [X.values for X in make_data()]
    original = [X.copy() for X in Xs]
    transformed_Xs = IMPUTERS[name]().fit_transform(Xs)
    for X, original_X, transformed_X in zip(Xs, original, transformed_Xs):
        assert np.array_equal(X, original_X, equal_nan=True)
        assert np.asarray(transformed_X).shape == X.shape
        assert not np.isnan(np.asarray(transformed_X)).any()


@pytest.mark.parametrize("name", IMPUTERS)
def test_same_seed_gives_same_output(name):
    first = IMPUTERS[name]().fit_transform(make_data(INDEXES["string"]))
    second = IMPUTERS[name]().fit_transform(make_data(INDEXES["string"]))
    for a, b in zip(first, second):
        assert np.array_equal(a.values, b.values)


@pytest.mark.parametrize("name", IMPUTERS)
def test_complete_input_is_returned_unchanged(name):
    Xs = [X.fillna(0.5) for X in make_data(INDEXES["string"])]
    transformed_Xs = IMPUTERS[name]().fit_transform(Xs)
    for X, transformed_X in zip(Xs, transformed_Xs):
        pd.testing.assert_frame_equal(transformed_X, X)


def test_jnmf_filling_with_string_index():
    Xs = make_data(INDEXES["string"])
    transformed_Xs = JNMFImputer(filling=True, n_components=3, random_state=42).fit_transform(Xs)
    for X, transformed_X in zip(Xs, transformed_Xs):
        assert transformed_X.index.equals(X.index)
        assert not transformed_X.isna().any().any()
        observed = X.notna().values
        assert np.array_equal(transformed_X.values[observed], X.values[observed])


def test_jnmf_filling_numpy_then_transform_returns_numpy():
    Xs = [X.values for X in make_data()]
    imputer = JNMFImputer(filling=True, n_components=3, random_state=42)
    imputer.fit_transform(Xs)
    transformed_Xs = imputer.transform(Xs)
    assert all(isinstance(transformed_X, np.ndarray) for transformed_X in transformed_Xs)
    assert imputer.transform_ == "numpy"


def test_fill_missing_accepts_dataframe_reconstruction():
    X = pd.DataFrame([[np.nan]], index=["z"])
    filled = _fill_missing(X, pd.DataFrame([[3.]]))
    assert filled.index.tolist() == ["z"]
    assert filled.values.tolist() == [[3.]]


def test_fill_missing_empty_input():
    filled = _fill_missing(pd.DataFrame(np.empty((0, 2))), np.empty((0, 2)))
    assert filled.shape == (0, 2)


def test_fill_missing_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        _fill_missing(pd.DataFrame([[np.nan, 1.]]), np.zeros((1, 3)))


def test_fill_missing_does_not_mutate_input():
    X = pd.DataFrame([[np.nan, 1.], [2., np.nan]])
    original = X.copy()
    _fill_missing(X, np.full((2, 2), 9.))
    pd.testing.assert_frame_equal(X, original)


if __name__ == "__main__":
    pytest.main()
