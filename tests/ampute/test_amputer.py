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

if __name__ == "__main__":
    pytest.main()