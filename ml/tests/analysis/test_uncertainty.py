import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from scipy.stats import norm

from ml.analysis import uncertainty


def _member(mean, sd):
    mean, sd = np.array([[mean]]), np.array([[sd]])
    return {"mean": mean, "sd": sd, "mu": mean[..., None], "sigma": sd[..., None],
            "pi": np.ones((1, 1, 1))}


def test_two_members_split_into_aleatoric_and_epistemic_sd():
    out = uncertainty.combine([_member(58.0, 1.0), _member(62.0, 3.0)])
    assert out["mean"][0, 0] == 60.0 and out["spread"][0, 0] == 2.0
    assert out["aleatoric"][0, 0] == pytest.approx(np.sqrt((1 + 9) / 2))
    assert out["pi"].sum() == pytest.approx(1.0) and out["mu"].shape[-1] == 2


def test_the_cdf_of_one_component_is_the_normal_cdf():
    m = _member(60.0, 2.0)
    f = uncertainty.mixture_cdf(np.array([[62.0]]), m["mu"], m["sigma"], m["pi"])
    assert f[0, 0] == pytest.approx(norm.cdf(1.0))


def test_a_normal_sample_is_covered_as_a_normal_distribution():
    rng = np.random.default_rng(0)
    y, mean, sd = rng.normal(size=20000), np.zeros(20000), np.ones(20000)
    row = uncertainty.calibration(y, mean, sd, None, norm.cdf(y))
    assert row["within_1_sigma"] == pytest.approx(0.683, abs=0.01)
    assert row["within_2_sigma"] == pytest.approx(0.954, abs=0.01)
    assert np.isnan(row["rho_abs_error_epistemic"])


def test_decile_maes_take_the_lowest_and_highest_tenth_of_the_uncertainty():
    unc = np.arange(1.0, 101.0)
    abs_error = unc * 10
    most, least = uncertainty.decile_maes(abs_error, unc)
    assert most == abs_error[:10].mean() and least == abs_error[-10:].mean()


def test_a_molecule_takes_the_light_of_its_worst_target():
    limits = pd.DataFrame({"green_max": [1.0, 1.0, 1.0], "yellow_max": [2.0, 2.0, 2.0]})
    spread = np.array([[0.5, 0.5, 0.5], [0.5, 1.5, 0.5], [0.5, 1.5, 3.0]])
    assert uncertainty.lights(spread, limits).tolist() == [0, 1, 2]


def test_warnings_name_unseen_and_rare_elements_and_size():
    mol = Chem.MolFromSmiles("C[Se][Sn](C)(C)C")
    out = uncertainty.element_warnings(mol, {"C": 100, "Sn": 3}, (4, 25))
    assert out == "element Se not in training; element Sn in 3 training molecules"
    assert uncertainty.element_warnings(Chem.MolFromSmiles("CC"), {"C": 100}, (4, 25)) \
        == "2 heavy atoms"


def test_rounding_is_two_decimals_for_kcal_and_three_for_unitless():
    table = pd.DataFrame({"target": ["adiabatic_energy"], "within_1_sigma": [0.73345],
                          "mae_most_certain_decile": [0.38765],
                          "rho_abs_error_epistemic": [0.41234]})
    out = uncertainty.rounded(table)
    assert out["within_1_sigma"].tolist() == [0.733]
    assert out["mae_most_certain_decile"].tolist() == [0.39]
    assert out["rho_abs_error_epistemic"].tolist() == [0.412]
