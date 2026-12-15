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


def test_mnar_noise_ratio_one_reassigns_all_rows_when_feasible():
    rng = np.random.default_rng(42)
    Xs = [rng.normal(size=(80, 3)) for _ in range(4)]
    y = np.repeat(["a", "b", "c", "d"], 20)
    baseline = Amputer(p=0.5, mechanism="mnar", factor="y", random_state=42).fit_transform(Xs, y=y)
    noisy = Amputer(
        p=0.5, mechanism="mnar", factor="y", noise_ratio=1, random_state=42
    ).fit_transform(Xs, y=y)
    baseline_mask = np.column_stack([~np.isnan(X).all(axis=1) for X in baseline])
    noisy_mask = np.column_stack([~np.isnan(X).all(axis=1) for X in noisy])

    assert (baseline_mask != noisy_mask).any(axis=1).sum() == len(y)
    assert (~noisy_mask.all(axis=1)).sum() == 40


def test_mnar_noise_ratio_infeasible_exact_p_raises():
    Xs = [np.ones((9, 2)) for _ in range(3)]
    y = np.repeat([0, 1, 2], 3)
    with pytest.raises(ValueError, match="infeasible"):
        Amputer(
            p=1 / 3, mechanism="mnar", factor="y", noise_ratio=0.1, random_state=42
        ).fit_transform(Xs, y=y)


def test_mnar_factor_does_not_mutate_inputs():
    rng = np.random.default_rng(42)
    Xs = [rng.normal(size=(40, 3)) for _ in range(3)]
    original_Xs = [X.copy() for X in Xs]
    y = np.repeat(["a", "b", "c", "d"], 10)
    original_y = y.copy()

    Amputer(
        p=0.4, mechanism="mnar", factor="y", noise_ratio=0.2, random_state=42
    ).fit_transform(Xs, y=y)

    assert all(np.array_equal(X, original) for X, original in zip(Xs, original_Xs))
    assert np.array_equal(y, original_y)


def test_mnar_noise_ratio_requires_nonzero_missingness():
    Xs = [np.ones((20, 2)) for _ in range(3)]
    y = np.repeat([0, 1], 10)
    with pytest.raises(ValueError, match="infeasible"):
        Amputer(
            p=0, mechanism="mnar", factor="y", noise_ratio=0.5, random_state=42
        ).fit_transform(Xs, y=y)


def test_mnar_factor_x_rejects_insufficient_samples():
    amputer = Amputer(mechanism="mnar", factor="x").fit([np.ones((1, 2))])
    with pytest.raises(ValueError, match="at least two samples"):
        amputer._factor_groups([np.ones((1, 2))])


def test_mnar_factor_x_rejects_missingness_rate_without_two_groups():
    Xs = [np.arange(12, dtype=float).reshape(6, 2)]
    amputer = Amputer(p=0, mechanism="mnar", factor="x").fit(Xs)
    with pytest.raises(ValueError, match="cannot form enough groups"):
        amputer._factor_groups(Xs)


def test_mnar_factor_group_validation_errors():
    Xs = [np.ones((8, 2)) for _ in range(2)]

    y_mismatch = Amputer(mechanism="mnar", factor="y").fit(Xs, y=np.arange(8))
    with pytest.raises(ValueError, match="same number of samples"):
        y_mismatch._factor_groups([np.ones((7, 2)) for _ in range(2)])

    y_single_group = Amputer(p=0.5, mechanism="mnar", factor="y").fit(Xs, y=np.zeros(8))
    with pytest.raises(ValueError, match="at least two groups"):
        y_single_group._factor_mnar_mask(pd.Index(range(8)), Xs)

    y_too_many_groups = Amputer(p=0.5, mechanism="mnar", factor="y").fit(Xs, y=np.arange(8))
    with pytest.raises(ValueError, match="too small"):
        y_too_many_groups._factor_mnar_mask(pd.Index(range(8)), Xs)


def test_mnar_factor_mask_rejects_unachievable_complete_group_and_pattern_count():
    Xs = [np.ones((12, 2)) for _ in range(2)]
    y_no_complete_group = Amputer(p=2 / 3, mechanism="mnar", factor="y").fit(
        Xs, y=np.repeat([0, 1], 6)
    )
    with pytest.raises(ValueError, match="keeping one factor group complete"):
        y_no_complete_group._factor_mnar_mask(pd.Index(range(12)), Xs)

    y_too_many_patterns = Amputer(p=0.75, mechanism="mnar", factor="y").fit(
        Xs, y=np.repeat([0, 1, 2, 3], 3)
    )
    with pytest.raises(ValueError, match="more groups than distinct"):
        y_too_many_patterns._factor_mnar_mask(pd.Index(range(12)), Xs)


@pytest.mark.parametrize(
    "weights",
    [[], [np.nan], [-1], [0.2], [0.2, 0.2]],
)
def test_mnar_factor_rejects_invalid_weights(weights):
    Xs = [np.ones((8, 2)) for _ in range(2)]
    amputer = Amputer(mechanism="mnar", factor="y", weights=weights).fit(
        Xs, y=np.repeat([0, 1], 4)
    )
    with pytest.raises(ValueError, match="Invalid weights"):
        amputer._mnar_pattern_distribution()


def test_mnar_factor_normalizes_valid_weights_and_supports_one_modality():
    Xs = [np.arange(16, dtype=float).reshape(8, 2)]
    amputer = Amputer(p=0.5, mechanism="mnar", factor="y").fit(
        Xs, y=np.repeat([0, 1], 4)
    )
    missing_counts, probabilities = amputer._mnar_pattern_distribution()
    mask = amputer._factor_mnar_mask(pd.Index(range(8)), Xs)

    assert np.array_equal(missing_counts, [1])
    assert np.array_equal(probabilities, [1])
    assert (~mask.to_numpy(dtype=bool).all(axis=1)).sum() == 4


def test_factor_mnar_mask_rejects_all_incomplete_and_noise_without_alternatives():
    Xs = [np.ones((8, 2)) for _ in range(2)]
    y = np.repeat([0, 1], 4)
    all_incomplete = Amputer(p=1, mechanism="mnar", factor="y").fit(Xs, y=y)
    with pytest.raises(ValueError, match="at least one complete"):
        all_incomplete._factor_mnar_mask(pd.Index(range(8)), Xs)

    noisy = Amputer(p=0.5, mechanism="mnar", factor="y", noise_ratio=0.5).fit(Xs, y=y)
    with pytest.raises(ValueError, match="fewer than two mask patterns"):
        noisy._add_mnar_noise(pd.DataFrame(np.ones((8, 2)), dtype=bool))


def test_factor_mnar_pattern_sampler_rejects_insufficient_patterns():
    Xs = [np.ones((8, 2)) for _ in range(2)]
    amputer = Amputer(mechanism="mnar", factor="y", weights=[1]).fit(
        Xs, y=np.repeat([0, 1], 4)
    )
    with pytest.raises(ValueError, match="enough distinct missingness patterns"):
        amputer._sample_mnar_patterns(3)


def test_mem_accepts_explicit_modality_weights():
    Xs = [np.ones((20, 2)) for _ in range(2)]
    transformed_Xs = Amputer(
        p=0.4, mechanism="mem", weights=[0.5, 0.5], random_state=42
    ).fit_transform(Xs)

    assert get_pct_incom_samples(transformed_Xs) == 40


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