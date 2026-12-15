"""The public API: entdecker.predict, assess, screen and the photocatalyst library."""

import subprocess
import sys

import numpy as np
import pytest

import entdecker
from entdecker import ensemble
from entdecker.rates import RatePredictor

SMILES = ["C=CC(=O)OC", "c1ccc(cc1)/C=C/c1ccccc1", "O=C(c1ccccc1)c1ccccc1"]
RAW = {"E_T": "triplet_energy_adiabatic", "lambda_S_T": "lamda_S_T", "lambda_T_S": "lamda_T_S"}


def test_importing_the_package_does_not_import_torch():
    probe = "import entdecker, sys; print('torch' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert done.stdout.strip() == "False", done.stderr


def test_the_version_is_the_distribution_version():
    from importlib.metadata import version

    assert entdecker.__version__ == version("entdecker") == "1.0.0"


def test_predict_gives_the_ensemble_values_under_the_public_names():
    table = entdecker.predict(SMILES, nearest=True)
    raw = ensemble.predict(SMILES, nearest=True)
    assert list(table["smiles"]) == SMILES
    for name, column in RAW.items():
        assert np.array_equal(table[name], raw[column])
        assert np.array_equal(table[f"{name}_sigma"], raw[f"{column}_uncertainty"])
        assert np.array_equal(table[f"{name}_sigma_epi"], raw[f"{column}_sigma_epi"])
        assert list(table[f"{name}_flag"]) == list(raw[f"{column}_flag"])
    assert list(table["flag"]) == list(raw["flag"])
    assert list(table["nearest_smiles"]) == list(raw["nearest_smiles"])
    assert [len(s) for s in table["spin"]] == [len(s) for s in raw["spin_map"]]


def test_predict_takes_one_smiles():
    table = entdecker.predict("C=CC(=O)OC")
    assert len(table) == 1 and 30 < table["E_T"].iloc[0] < 90


def test_predict_single_has_no_flags():
    table = entdecker.predict(SMILES, ensemble=False)
    assert "flag" not in table and "E_T_sigma_epi" not in table
    assert (table["E_T_sigma"] > 0).all()


def test_an_invalid_smiles_is_refused():
    with pytest.raises(ValueError, match="not a valid SMILES"):
        entdecker.predict(["C1CC"])


def test_the_library_has_35_photocatalysts():
    table = entdecker.photocatalysts()
    assert len(table) == 35 and table["id"].is_unique
    assert list(table["id"][:2]) == ["PC1", "PC2"] and "OPC1" in set(table["id"])


def test_a_library_photocatalyst_carries_its_dft_values():
    row = entdecker.photocatalysts().set_index("id").loc["PC1"]
    pc = entdecker.photocatalyst("pc1")
    assert (pc.smiles, pc.source) == ("PC1", "dft")
    assert (pc.E_T, pc.lambda_S_T, pc.lambda_T_S) == (row.E_T, row.lambda_S0_T1,
                                                      row.lambda_T1_S0)


def test_an_unknown_library_id_is_a_key_error():
    with pytest.raises(KeyError, match="PC99"):
        entdecker.photocatalyst("PC99")


def test_assess_matches_the_rate_predictor():
    pc = entdecker.photocatalyst("PC1")
    expected = RatePredictor(ensemble=True).predict(pc, SMILES[0])
    result = entdecker.assess(SMILES[0], "PC1")
    assert result.dG_kcal == expected.dG_kcal
    assert result.dG_barrier_kcal == expected.dG_barrier_kcal
    assert result.k_ent == expected.k_ent
    assert result.two_gate is None
    assert result.quencher_properties.flag in {"green", "yellow", "red"}


def test_assess_with_a_lifetime_gives_the_two_gate_verdict():
    result = entdecker.assess(SMILES[1], "PC1", tau0_ns=1000)
    assert result.t_pc_kcal is not None
    assert result.two_gate is (result.dG_kcal <= 0 and result.dG_barrier_kcal
                               <= result.t_pc_kcal)
    with pytest.raises(ValueError, match="tau0"):
        entdecker.assess(SMILES[1], "PC1", tau0_ns=0)


def test_assess_takes_own_photocatalyst_values():
    pc = entdecker.MolecularProperties(smiles="own", E_T=60.0, lambda_S_T=10.0,
                                       lambda_T_S=8.0)
    result = entdecker.assess(SMILES[0], pc)
    q = result.quencher_properties
    assert result.photocatalyst == "own"
    assert result.dG_kcal == pytest.approx(q.E_T - 60.0)


def test_screen_gives_every_pair():
    table = entdecker.screen(SMILES[:2])
    assert len(table) == 2 * 35
    assert list(table.columns[:5]) == ["photocatalyst", "quencher", "dG_kcal",
                                       "dG_barrier_kcal", "k_ent"]
    one = entdecker.assess(SMILES[1], "OPC3")
    row = table[(table.quencher == SMILES[1]) & (table.photocatalyst == "OPC3")].iloc[0]
    assert row.dG_barrier_kcal == one.dG_barrier_kcal


def test_the_repository_names_are_the_package_modules():
    pytest.importorskip("ml.training", reason="needs a repository checkout")
    import ml.ensemble
    import ml.model.inference
    import ml.predict

    import entdecker.model.inference
    import entdecker.rates

    assert ml.ensemble is ensemble
    assert ml.predict is entdecker.rates
    assert ml.model.inference is entdecker.model.inference


def test_checkpoints_pickled_under_ml_load_into_entdecker():
    """model_final.pt pickles its scaler as ml.utils.molecule_dataset.DualScaler."""
    from entdecker import weights
    from entdecker.model.inference import load_checkpoint
    from entdecker.utils.molecule_dataset import DualScaler

    checkpoint = load_checkpoint(weights.path(), map_location="cpu")
    assert type(checkpoint["scaler"]) is DualScaler
