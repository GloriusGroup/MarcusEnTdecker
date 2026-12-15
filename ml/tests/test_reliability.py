from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

import ml
from ml import reliability


@pytest.fixture
def limits_file(tmp_path):
    path = tmp_path / "uncertainty_thresholds.csv"
    # Rows out of order: read by target name, not position.
    path.write_text("target,n,green_max,yellow_max\n"
                    "lambda_donor_triplet,10,3.0,6.0\n"
                    "adiabatic_energy,10,1.0,2.0\n"
                    "lambda_acceptor_singlet,10,2.0,4.0\n", encoding="utf-8")
    return path


def test_thresholds_are_read_from_the_file_in_target_order(limits_file):
    limits = reliability.thresholds(limits_file)
    assert list(limits["target"]) == list(reliability.TARGETS)
    assert list(limits["green_max"]) == [1.0, 2.0, 3.0]
    assert list(limits["yellow_max"]) == [2.0, 4.0, 6.0]


def test_the_committed_thresholds_cover_the_three_targets():
    limits = reliability.thresholds()
    assert list(limits["target"]) == list(reliability.TARGETS)
    assert (limits["green_max"] < limits["yellow_max"]).all()


def test_the_tc_limit_is_read_from_the_file(tmp_path):
    path = tmp_path / "uncertainty_tc_limit.csv"
    path.write_text("split,part,n,percentile,tc_limit\nrandom_42,validation,10,10,0.5\n",
                    encoding="utf-8")
    assert reliability.tc_limit(path) == 0.5
    assert 0 < reliability.tc_limit() < 1


def test_the_analogue_warning_fires_below_the_limit_only():
    assert reliability.analogue_warning(0.375, 0.382) == (
        "no close training analogue (Tc = 0.375 < 0.382)")
    assert reliability.analogue_warning(0.382, 0.382) == ""
    assert reliability.analogue_warning(0.6, 0.382) == ""


def test_assess_joins_the_element_and_the_analogue_warnings():
    warnings, neighbours = reliability.assess(["O=[Se](C=C)C1=CC=CC=C1", "C=C"], limit=0.5)
    assert warnings[0].startswith("element Se not in training; no close training analogue")
    assert warnings[1].startswith("2 heavy atoms; no close training analogue")
    warnings, _ = reliability.assess(["O=[Se](C=C)C1=CC=CC=C1", "C=C"], limit=0.1)
    assert warnings == ["element Se not in training", "2 heavy atoms"]
    assert all(0 <= tc <= 1 for _, tc in neighbours)


def test_lights_per_target_and_the_worst_target(limits_file):
    limits = reliability.thresholds(limits_file)
    spread = np.array([[0.5, 1.0, 1.0],     # all green
                       [1.0, 2.0, 3.0],     # at the green limit: green
                       [1.5, 1.0, 1.0],     # E_T yellow
                       [0.5, 1.0, 6.5]])    # lambda_T_S red
    per_target = reliability.target_lights(spread, limits)
    assert per_target.tolist() == [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 2]]
    assert reliability.lights(spread, limits).tolist() == [0, 0, 1, 2]


def test_warnings():
    counts = {"C": 100, "O": 50, "Sn": 3}
    mol = Chem.MolFromSmiles("C[Se][Sn](C)(C)C")
    assert reliability.element_warnings(mol, counts, (4, 25)) == (
        "element Se not in training; element Sn in 3 training molecules")
    assert reliability.element_warnings(Chem.MolFromSmiles("CC"), counts, (4, 25)) == (
        "2 heavy atoms")
    assert reliability.element_warnings(Chem.MolFromSmiles("CCCCO"), counts, (4, 25)) == ""


def test_training_set_counts_range_and_nearest_neighbour():
    training = reliability.TrainingSet(["CCCC", "c1ccccc1O", "CCCCCCCCCC"])
    assert training.element_counts == {"C": 3, "O": 1}
    assert training.heavy_range == (4, 10)
    smiles, tc = training.nearest(Chem.MolFromSmiles("c1ccccc1O"))
    assert smiles == "c1ccccc1O" and tc == pytest.approx(1.0)
    smiles, tc = training.nearest(Chem.MolFromSmiles("c1ccccc1N"))
    assert smiles == "c1ccccc1O" and 0 < tc < 1


def test_the_packaged_training_set_matches_the_analysis():
    """Element counts and heavy-atom range as in ml/results/uncertainty_external.csv."""
    training = reliability.training_set()
    assert training.heavy_range == (4, 25)
    assert "Se" not in training.element_counts
    assert 0 < training.element_counts["Sn"] < reliability.RARE_ELEMENT
    limit = reliability.tc_limit()
    assert reliability.rule_warnings(["O=[Se](C=C)C1=CC=CC=C1", "C=C"]) == [
        f"element Se not in training; no close training analogue (Tc = 0.364 < {limit:.3f})",
        f"2 heavy atoms; no close training analogue (Tc = 0.167 < {limit:.3f})"]

    external = pd.read_csv(Path(ml.__file__).parent / "results" / "uncertainty_external.csv")
    rows = external.head(10)
    neighbours = reliability.nearest(rows["smiles"].tolist())
    assert [s for s, _ in neighbours] == rows["nn_training_smiles"].tolist()
    assert np.allclose([tc for _, tc in neighbours], rows["nn_tc"], atol=0.005)
    assert reliability.rule_warnings(external["smiles"].tolist()) == (
        external["warnings"].fillna("").tolist())
