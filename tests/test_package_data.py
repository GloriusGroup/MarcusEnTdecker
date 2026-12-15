"""The files under entdecker/data are copies of what the repository's ml/ writes."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DATA = ROOT / "entdecker" / "data"
ML = ROOT / "ml"

pytestmark = pytest.mark.skipif(not (ML / "results").is_dir(),
                                reason="needs a repository checkout")


@pytest.mark.parametrize("name", ["uncertainty_thresholds.csv", "uncertainty_tc_limit.csv"])
def test_the_reliability_limits_are_the_analysis_output(name):
    packaged = (PACKAGE_DATA / name).read_text(encoding="utf-8").splitlines()
    written = (ML / "results" / name).read_text(encoding="utf-8").splitlines()
    assert packaged == written, f"copy ml/results/{name} to entdecker/data/"


def test_the_training_smiles_are_the_training_dataset_in_order():
    import pandas as pd

    packaged = pd.read_csv(PACKAGE_DATA / "training_smiles.csv")
    dataset = pd.read_csv(ML / "data" / "training_dataset_full.csv", usecols=["smiles"])
    assert list(packaged.columns) == ["smiles"]
    assert packaged["smiles"].tolist() == dataset["smiles"].tolist()


def test_the_checkout_checkpoints_are_the_released_files():
    from entdecker import weights

    for name in weights.ENSEMBLE:
        path = weights._checkout(name)
        assert path is not None and weights.sha256(path) == weights.FILES[name], name
    assert (weights.sha256(ML / "data" / "model_final.pt")
            == weights.FILES[weights.MODEL_FINAL])
