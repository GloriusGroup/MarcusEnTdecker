"""The installed command and each of the five models, against the reference tables."""

import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from entdecker import weights
from entdecker.model.inference import get_predictions

HERE = Path(__file__).parent
MODELS = pd.read_csv(HERE / "reference_models.csv")
ENSEMBLE = pd.read_csv(HERE / "reference_predictions.csv").set_index("smiles")
SMILES = MODELS["smiles"].drop_duplicates().tolist()
TARGETS = ["E_T", "lambda_S_T", "lambda_T_S"]
TOLERANCE = 1e-3  # kcal/mol


def _run(*arguments):
    command = shutil.which("entdecker", path=str(Path(sys.executable).parent))
    assert command, "the entdecker command is not installed"
    done = subprocess.run([command, *arguments], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize("name", weights.ENSEMBLE)
def test_each_model_is_available_and_predicts(name):
    path = weights.path(name)
    assert weights.sha256(path) == weights.FILES[name]
    output = get_predictions(SMILES, model_path=path, device="cpu", task="all")
    reference = MODELS[MODELS["model"] == name]
    for i, target in enumerate(TARGETS):
        assert output["graph"]["predictions"][:, i].tolist() == pytest.approx(
            reference[target].tolist(), abs=TOLERANCE), target


def test_the_command_predicts_with_the_ensemble():
    rows = list(csv.DictReader(io.StringIO(_run("predict", *SMILES, "--format", "csv"))))
    assert [row["smiles"] for row in rows] == SMILES
    for row in rows:
        for target in TARGETS:
            assert float(row[target]) == pytest.approx(
                ENSEMBLE.loc[row["smiles"], target], abs=TOLERANCE)


def test_the_command_predicts_with_the_single_model():
    rows = json.loads(_run("predict", *SMILES, "--single", "--format", "json"))
    reference = MODELS[MODELS["model"] == weights.MODEL_FINAL]
    assert [row["E_T"] for row in rows] == pytest.approx(reference["E_T"].tolist(),
                                                         abs=TOLERANCE)


def test_the_command_assesses_a_pair():
    row, = json.loads(_run("assess", SMILES[0], "--photocatalyst", "PC1", "--format", "json"))
    assert row["photocatalyst"] == "PC1" and row["k_ent"] > 0
