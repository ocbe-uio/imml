import pytest
import numpy as np
import pandas as pd
from imml.ampute import Amputer
from imml.explore import get_pct_incom_samples, get_pct_com_samples

@pytest.fixture
def sample_data():
    X = np.random.default_rng(42).random((20, 10))
    X = pd.DataFrame(X)
    X1, X2, X3 = X.iloc[:, :3], X.iloc[:, 3:5], X.iloc[:, 5:]
    Xs_pandas, Xs_numpy = [X1, X2, X3], [X1.values, X2.values, X3.values]
    return Xs_pandas, Xs_numpy


@pytest.fixture
def Xs(request, sample_data):
    return sample_data[request.param]


@pytest.mark.parametrize("Xs", [0, 1], indirect=True, ids=["pandas", "numpy"])
def test_default_params(Xs):
    amputer = Amputer(random_state=42)
    transformed_Xs = amputer.fit_transform(Xs)
    assert get_pct_incom_samples(transformed_Xs) == round(amputer.p * 100)
    assert get_pct_com_samples(transformed_Xs) == round((1 - amputer.p) * 100)
    assert amputer.n_mods == len(Xs)


def test_invalid_params():
    with pytest.raises(ValueError):
        Amputer(mechanism='Invalid mechanism')
    with pytest.raises(ValueError):
        Amputer(p=-1)


@pytest.mark.parametrize("Xs", [0, 1], indirect=True, ids=["pandas", "numpy"])
def test_fit(Xs):
    p = 0.2
    amputer = Amputer(p=p, random_state=42)
    amputer.fit(Xs)
    assert amputer.n_mods == len(Xs)


@pytest.mark.parametrize("Xs", [0, 1], indirect=True, ids=["pandas", "numpy"])
def test_tranform(Xs):
    p = 0.2
    amputer = Amputer(p=p, random_state=42)
    amputer.fit(Xs)
    transformed_Xs = amputer.transform(Xs)
    assert get_pct_incom_samples(transformed_Xs) == round(amputer.p * 100)
    assert get_pct_com_samples(transformed_Xs) == round((1 - amputer.p) * 100)
    assert amputer.n_mods == len(Xs)


@pytest.mark.parametrize("Xs", [0, 1], indirect=True, ids=["pandas", "numpy"])
def test_extreme_p(Xs):
    for p in [0, 0.9]:
        for mechanism in ["mem", "mcar", "pm", "mnar"]:
            amputer = Amputer(p=p, random_state=42, mechanism=mechanism)
            Xs = Xs[:2]
            transformed_Xs = amputer.fit_transform(Xs)
            assert get_pct_incom_samples(transformed_Xs) == round(amputer.p*100)
            assert get_pct_com_samples(transformed_Xs) == round((1 - amputer.p)*100)
            assert amputer.n_mods == len(Xs)


@pytest.mark.parametrize("mechanism", ["mem", "mcar", "pm", "mnar"])
@pytest.mark.parametrize("Xs", [0, 1], indirect=True, ids=["pandas", "numpy"])
def test_param_mechanism(Xs, mechanism):
    p = 0.2
    amputer = Amputer(p=p, mechanism=mechanism, random_state=42)
    transformed_Xs = amputer.fit_transform(Xs)
    assert len(transformed_Xs) == len(Xs)
    assert get_pct_incom_samples(transformed_Xs) == round(amputer.p*100)
    assert get_pct_com_samples(transformed_Xs) == round((1 - amputer.p)*100)
    assert sum([np.isnan(transformed_X).sum().sum() > 0
                for transformed_X, X in zip(transformed_Xs, Xs)])
    for transformed_X, X in zip(transformed_Xs, Xs):
        assert transformed_X.shape == X.shape


def test_param_mechanism_with_three_modalities():
    p = 0.2
    X = np.random.default_rng(0).random((8, 5))
    X = pd.DataFrame(X)
    X1, X2, X3 = X.iloc[:, :2], X.iloc[:, 2:4], X.iloc[:, 4:]
    Amputer(p=p, mechanism="pm", random_state=0).fit_transform([X1, X2, X3])


def test_mnar_factor_x_groups_samples_by_features():
    rng = np.random.default_rng(42)
    Xs = [rng.normal(size=(80, 4)), rng.normal(size=(80, 3))]
    reference = Amputer(p=0.5, mechanism="mnar", factor="x", random_state=42).fit(Xs)
    groups = reference._factor_groups(Xs)

    amputer = Amputer(p=0.5, mechanism="mnar", factor="x", random_state=42)
    transformed_Xs = amputer.fit_transform(Xs)
    repeated_Xs = Amputer(p=0.5, mechanism="mnar", factor="x", random_state=42).fit_transform(Xs)

    observed = np.column_stack([~np.isnan(X).all(axis=1) for X in transformed_Xs])
    assert all(np.array_equal(np.isnan(X1), np.isnan(X2))
               for X1, X2 in zip(transformed_Xs, repeated_Xs))
    assert len(np.unique(groups)) >= 2
    assert (~observed.all(axis=1)).sum() == 40
    assert all(X.shape == original.shape for X, original in zip(transformed_Xs, Xs))
    group_patterns = []
    for group in np.unique(groups):
        incomplete = observed[groups == group]
        incomplete_patterns = np.unique(incomplete[~incomplete.all(axis=1)], axis=0)
        if len(incomplete_patterns):
            assert len(incomplete_patterns) == 1
            group_patterns.append(incomplete_patterns[0])
    assert len(group_patterns) == len(np.unique(groups)) - 1
    assert len(np.unique(group_patterns, axis=0)) == len(group_patterns)


def test_mnar_factor_y_assigns_patterns_by_outcome_group():
    rng = np.random.default_rng(42)
    Xs = [rng.normal(size=(80, 3)) for _ in range(3)]
    y = np.repeat(["a", "b", "c", "d"], 20)
    amputer = Amputer(p=0.4, mechanism="mnar", factor="y", random_state=42)
    transformed_Xs = amputer.fit_transform(Xs, y=y)

    observed = np.column_stack([~np.isnan(X).all(axis=1) for X in transformed_Xs])
    incomplete_patterns = []
    for label in np.unique(y):
        label_patterns = np.unique(observed[y == label], axis=0)
        incomplete = label_patterns[~label_patterns.all(axis=1)]
        if len(incomplete):
            assert len(incomplete) == 1
            incomplete_patterns.append(incomplete[0])

    assert (~observed.all(axis=1)).sum() == 32
    assert len(incomplete_patterns) == 3
    assert len(np.unique(incomplete_patterns, axis=0)) == 3
    assert all(X.shape == original.shape for X, original in zip(transformed_Xs, Xs))


def test_mnar_factor_x_preserves_pandas_format():
    rng = np.random.default_rng(42)
    Xs = [pd.DataFrame(rng.normal(size=(40, 3)), columns=list("abc")) for _ in range(2)]
    transformed_Xs = Amputer(p=0.5, mechanism="mnar", factor="x", random_state=42).fit_transform(Xs)

    assert all(isinstance(X, pd.DataFrame) for X in transformed_Xs)
    assert all(X.columns.equals(original.columns) for X, original in zip(transformed_Xs, Xs))
    assert all(X.index.equals(original.index) for X, original in zip(transformed_Xs, Xs))


def test_mnar_noise_ratio_preserves_missing_rate_and_is_reproducible():
    rng = np.random.default_rng(42)
    Xs = [rng.normal(size=(80, 3)) for _ in range(3)]
    y = np.repeat(["a", "b", "c", "d"], 20)
    baseline = Amputer(p=0.4, mechanism="mnar", factor="y", random_state=42).fit_transform(Xs, y=y)
    no_noise = Amputer(
        p=0.4, mechanism="mnar", factor="y", noise_ratio=0, random_state=42
    ).fit_transform(Xs, y=y)
    noisy = Amputer(
        p=0.4, mechanism="mnar", factor="y", noise_ratio=0.4, random_state=42
    ).fit_transform(Xs, y=y)
    repeated = Amputer(
        p=0.4, mechanism="mnar", factor="y", noise_ratio=0.4, random_state=42
    ).fit_transform(Xs, y=y)

    baseline_mask = np.column_stack([~np.isnan(X).all(axis=1) for X in baseline])
    no_noise_mask = np.column_stack([~np.isnan(X).all(axis=1) for X in no_noise])
    noisy_mask = np.column_stack([~np.isnan(X).all(axis=1) for X in noisy])
    repeated_mask = np.column_stack([~np.isnan(X).all(axis=1) for X in repeated])

    assert np.array_equal(baseline_mask, no_noise_mask)
    assert np.array_equal(noisy_mask, repeated_mask)
    assert (~noisy_mask.all(axis=1)).sum() == 32
    assert np.any(baseline_mask.all(axis=1) & ~noisy_mask.all(axis=1))
    assert np.any(~baseline_mask.all(axis=1) & noisy_mask.all(axis=1))
    assert (baseline_mask != noisy_mask).any(axis=1).sum() == 32


def test_invalid_noise_ratio():
    for noise_ratio in [-0.1, 1.1, np.nan, np.inf]:
        with pytest.raises(ValueError):
            Amputer(noise_ratio=noise_ratio)
    with pytest.raises(ValueError, match="factor-based MNAR"):
        Amputer(mechanism="mnar", noise_ratio=0.1)


def test_mnar_factor_y_requires_one_dimensional_y():
    Xs = [np.ones((8, 2)) for _ in range(2)]
    with pytest.raises(ValueError, match="one-dimensional"):
        Amputer(mechanism="mnar", factor="y").fit_transform(Xs, y=np.ones((8, 1)))
    with pytest.raises(ValueError, match="must be provided"):
        Amputer(mechanism="mnar", factor="y").fit_transform(Xs)
    with pytest.raises(ValueError, match="same number of samples"):
        Amputer(mechanism="mnar", factor="y").fit_transform(Xs, y=np.ones(7))


def test_mnar_factor_y_is_reproducible():
    rng = np.random.default_rng(42)
    Xs = [rng.normal(size=(80, 3)) for _ in range(3)]
    y = np.repeat(["a", "b", "c", "d"], 20)
    first = Amputer(p=0.4, mechanism="mnar", factor="y", random_state=42).fit_transform(Xs, y=y)
    second = Amputer(p=0.4, mechanism="mnar", factor="y", random_state=42).fit_transform(Xs, y=y)
    assert all(np.array_equal(np.isnan(X1), np.isnan(X2)) for X1, X2 in zip(first, second))


def test_invalid_mnar_factor():
    with pytest.raises(ValueError):
        Amputer(mechanism="mnar", factor="z")
    with pytest.raises(ValueError):
        Amputer(mechanism="mcar", factor="x")


if __name__ == "__main__":
    pytest.main()