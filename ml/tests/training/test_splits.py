import numpy as np
import pandas as pd
import pytest

from ml.training import splits


@pytest.mark.parametrize("seed", splits.RANDOM_SEEDS)
def test_committed_random_split_is_the_procedure(seed):
    n = len(pd.read_csv(splits.DATASET, usecols=["idx"]))
    expected = splits.labels(n, splits.random_split(n, seed))
    committed = pd.read_csv(splits.SPLITS / f"random_{seed}.csv")["split"].to_numpy()
    assert (committed == expected).all()


@pytest.mark.parametrize("family", splits.OOS_FAMILIES)
def test_committed_oos_split_is_the_procedure(family):
    dataset = pd.read_csv(splits.DATASET, usecols=["smiles"])
    expected = splits.labels(len(dataset),
                             splits.oos_split(dataset["smiles"].tolist(), family=family))
    committed = pd.read_csv(splits.SPLITS / f"oos_{family}.csv")["split"].to_numpy()
    assert (committed == expected).all()


def test_the_held_out_families_are_nested():
    tests = [set(splits.read_split(f"oos_{family}")[2]) for family in splits.OOS_FAMILIES]
    assert all(inner < outer for inner, outer in zip(tests, tests[1:]))


def test_random_split_is_80_10_10_and_disjoint():
    train, val, test = splits.random_split(1000, 42)
    assert (len(train), len(val), len(test)) == (800, 100, 100)
    assert len(set(train) | set(val) | set(test)) == 1000


def test_oos_split_holds_out_every_styryl_molecule():
    smiles = ["C=Cc1ccccc1", "CC", "CCC", "c1ccccc1/C=C/C", "CCO", "CCN", "CCCl", "O"] * 5
    train, val, test = splits.oos_split(smiles)
    styryl = {i for i, s in enumerate(smiles) if "C=C" in s and "c1ccccc1" in s}
    assert set(test) == styryl
    assert len(train) == int(0.8 * (len(smiles) - len(styryl)))
    assert sorted(train + val + test) == list(range(len(smiles)))
    assert splits.oos_split(smiles) == (train, val, test)


def test_a_cluster_never_spans_two_parts():
    smiles = ["C" * k for k in range(1, 9)] + ["c1ccccc1" + "C" * k for k in range(8)] \
        + ["O" + "C" * k for k in range(1, 9)] + ["N#C" + "C" * k for k in range(8)]
    clusters = splits.butina_clusters(smiles, cutoff=0.3)
    part = splits.labels(len(smiles), splits.cluster_split(smiles, clusters=clusters))
    assert sorted(i for c in clusters for i in c) == list(range(len(smiles)))
    assert all(len({part[i] for i in c}) == 1 for c in clusters)
    assert {"train", "val", "test"} <= set(part)


def test_read_split_returns_positional_indices():
    train, val, test = splits.read_split("random_42")
    assert len(np.intersect1d(train, test)) == 0
    assert (np.diff(train) > 0).all()
