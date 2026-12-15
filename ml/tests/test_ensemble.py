import importlib.resources as ir
from pathlib import Path

import numpy as np
import pytest

from ml import ensemble
from ml.predict import RatePredictor
from ml.prediction import predict as single_predict

SMILES = ["c1ccccc1", "C=Cc1ccccc1", "O=C(c1ccccc1)c1ccccc1"]
MODEL_FINAL = Path(str(ir.files("ml.data").joinpath("model_final.pt")))
COLUMNS = ensemble.GRAPH_COLUMNS


def _output(mean, sd):
    mean, sd = np.array([[mean]]), np.array([[sd]])
    return {"mean": mean, "sd": sd, "mu": mean[..., None], "sigma": sd[..., None],
            "pi": np.ones((1, 1, 1))}


def test_one_member_is_returned_unchanged():
    out = ensemble.combine([_output(60.0, 2.0)])
    assert out["mean"][0, 0] == 60.0 and out["aleatoric"][0, 0] == pytest.approx(2.0)
    assert out["spread"][0, 0] == 0.0


def test_two_members_combine_by_the_law_of_total_variance():
    out = ensemble.combine([_output(58.0, 1.0), _output(62.0, 3.0)])
    assert out["mean"][0, 0] == 60.0
    assert out["aleatoric"][0, 0] == pytest.approx(np.sqrt((1 + 9) / 2))
    assert out["spread"][0, 0] == 2.0
    total = ensemble._head(out)["uncertainties"][0, 0]
    assert total == pytest.approx(np.sqrt((1 + 9) / 2 + 4))
    assert out["pi"].sum() == pytest.approx(1.0)
    assert out["mu"].shape[-1] == 2


def test_the_default_ensemble_is_model_final_and_the_four_seed_models():
    from ml.ensemble import default_checkpoints
    from entdecker import weights

    paths = default_checkpoints()
    assert [p.parent.name for p in paths] == [
        "full", "full_seed101", "full_seed143", "full_seed404", "full_seed666"]
    assert MODEL_FINAL.read_bytes() == paths[0].read_bytes()
    assert [weights.sha256(p) for p in paths] == [weights.FILES[n] for n in weights.ENSEMBLE]


def test_an_ensemble_of_model_final_alone_is_the_deployed_model():
    alone = ensemble.Ensemble([MODEL_FINAL]).predict(SMILES)
    deployed = single_predict(SMILES)
    for column in COLUMNS:
        assert np.allclose(alone[column], deployed[column], atol=1e-5)
        assert np.allclose(alone[f"{column}_uncertainty"], deployed[f"{column}_uncertainty"],
                           atol=1e-5)
        assert (alone[f"{column}_sigma_epi"] == 0).all()
    assert (alone["flag"] == "green").all()


def test_the_default_ensemble_reports_both_uncertainties_and_the_flags():
    table = ensemble.predict(SMILES, nearest=True)
    for column in COLUMNS:
        assert np.isfinite(table[column]).all()
        total = np.sqrt(table[f"{column}_sigma_ale"] ** 2 + table[f"{column}_sigma_epi"] ** 2)
        assert np.allclose(table[f"{column}_uncertainty"], total)
        assert set(table[f"{column}_flag"]) <= {"green", "yellow", "red"}
    assert table["nearest_tanimoto"].between(0, 1).all()
    # benzene: Tc 0.27 to its nearest training molecule
    assert table["warnings"].iloc[0].startswith("no close training analogue")
    assert (table["warnings"].iloc[1:] == "").all()


def test_the_nearest_training_molecule_is_opt_in_but_its_warning_is_not():
    table = ensemble.predict(SMILES + ["CN=[N+]=[N-]"])
    assert "nearest_smiles" not in table and "nearest_tanimoto" not in table
    assert "flag" in table
    assert table["warnings"].iloc[-1].startswith("no close training analogue (Tc = ")


def test_rate_predictor_can_use_the_ensemble():
    props = RatePredictor(ensemble=True).properties(["c1ccccc1"])[0]
    assert props.source == "ensemble" and props.E_T_uncertainty > 0
    assert props.flag in {"green", "yellow", "red"}
    assert set(props.sigma_epi) == {"E_T", "lambda_S_T", "lambda_T_S"}
    assert props.nearest_smiles is None and props.nearest_tanimoto is None
