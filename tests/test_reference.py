"""Predictions against reference_predictions.csv (ensemble, versions of uv.lock)."""

from pathlib import Path

import pandas as pd
import pytest

import entdecker

REFERENCE = Path(__file__).with_name("reference_predictions.csv")
VALUES = [f"{target}{suffix}" for target in ("E_T", "lambda_S_T", "lambda_T_S")
          for suffix in ("", "_sigma_ale", "_sigma_epi")]
TOLERANCE = 1e-3  # kcal/mol


def test_the_ensemble_reproduces_the_reference_predictions():
    reference = pd.read_csv(REFERENCE, keep_default_na=False)
    table = entdecker.predict(reference["smiles"].tolist())
    for column in VALUES:
        assert table[column].tolist() == pytest.approx(reference[column].tolist(),
                                                       abs=TOLERANCE), column
    assert table["flag"].tolist() == reference["flag"].tolist()
    assert table["warnings"].tolist() == reference["warnings"].tolist()
