"""
Train/validation/test splits of the training dataset.

Reads   ml/data/training_dataset_full.csv
Writes  ml/data/splits/random_<seed>.csv   80:10:10 random split, one per seed
        ml/data/splits/oos_<family>.csv    out-of-sample split, one molecule family as test set
        ml/data/splits/cluster_butina.csv  cluster split, whole Butina clusters as val and test set

    uv sync --extra ml
    uv run --extra ml python -m ml.training.splits

Split file: one row per molecule in dataset order, columns `idx`, `split` (train/val/test).

The random and styryl procedures are Leon Schlosser's, taken from his training scripts:

- random: `train_test_split` (test_size 0.2, the seed), then a second one with the same seed
  halves that into val and test.
- out-of-sample: molecules matching any SMARTS of the family (`OOS_FAMILIES`; styryl is
  `c1ccc(cc1)C=C`) are the test set; the rest, in dataset order, shuffled with
  `random.Random(42)`, first 80 % train, rest val. The families are nested.
- cluster: Butina clustering on Morgan fingerprints (radius 2, 2048 bits), a molecule joins a
  centroid at Tanimoto >= `CLUSTER_CUTOFF`, centroids in order of descending neighbour count
  (ties: lower index first). The clusters, shuffled with `random.Random(42)`, fill test, then
  val, until each holds >= 10 % of the molecules; the rest is train.
"""

import importlib.resources as ir
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PACKAGE_DATA = Path(str(ir.files("ml.data")))
DATASET = PACKAGE_DATA / "training_dataset_full.csv"
SPLITS = PACKAGE_DATA / "splits"

RANDOM_SEEDS = (42, 101, 143, 404, 666)

#: Held-out families: a molecule belongs to one if it matches any of its SMARTS.
OOS_FAMILIES = {
    "styryl": ("c1ccc(cc1)C=C",),
    "vinyl": ("[a][CX3]=[CX3]",),
    "vinyl_imine": ("[a][CX3]=[CX3,NX2]",),
    "vinyl_imine_alkyne": ("[a][CX3]=[CX3,NX2]", "[a]C#C"),
}
OOS_SEED = 42
OOS_TRAIN_FRACTION = 0.8

CLUSTER_CUTOFF = 0.3
CLUSTER_SEED = 42
CLUSTER_FRACTION = 0.1
MORGAN_RADIUS = 2
MORGAN_BITS = 2048


def random_split(n, seed):
    """Train, validation and test indices of n molecules, as Leon's training script draws them."""
    train_idx, temp_idx = train_test_split(range(n), test_size=0.2, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=seed)
    return train_idx, val_idx, test_idx


def molecules(smiles):
    """RDKit molecules of the SMILES."""
    from rdkit import Chem

    mols = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"unparsable SMILES: {s}")
        mols.append(mol)
    return mols


def in_family(smiles, family="styryl"):
    """True for each SMILES that matches any SMARTS of the family."""
    from rdkit import Chem

    patterns = [Chem.MolFromSmarts(smarts) for smarts in OOS_FAMILIES[family]]
    return np.array([any(mol.HasSubstructMatch(p) for p in patterns)
                     for mol in molecules(smiles)])


def oos_split(smiles, seed=OOS_SEED, train_fraction=OOS_TRAIN_FRACTION, family="styryl"):
    """Family molecules -> test; the rest shuffled and cut train/val, as in Leon's OOS script."""
    held_out = in_family(smiles, family)
    tmp_idx = np.flatnonzero(~held_out).tolist()
    test_idx = np.flatnonzero(held_out).tolist()
    random.Random(seed).shuffle(tmp_idx)
    n_train = int(train_fraction * len(tmp_idx))
    return tmp_idx[:n_train], tmp_idx[n_train:], test_idx


def morgan_fingerprints(smiles):
    """Morgan bit vectors (radius 2, 2048 bits) of the SMILES."""
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    return [generator.GetFingerprint(mol) for mol in molecules(smiles)]


def butina_clusters(smiles, cutoff=CLUSTER_CUTOFF):
    """Butina clusters (index lists, centroid first) at Tanimoto >= cutoff."""
    from rdkit import DataStructs

    fps = morgan_fingerprints(smiles)
    neighbours = [np.flatnonzero(np.array(DataStructs.BulkTanimotoSimilarity(fp, fps)) >= cutoff)
                  for fp in fps]
    order = sorted(range(len(fps)), key=lambda i: -len(neighbours[i]))
    assigned = np.zeros(len(fps), dtype=bool)
    clusters = []
    for centroid in order:
        if assigned[centroid]:
            continue
        members = [centroid] + [j for j in neighbours[centroid].tolist()
                                if j != centroid and not assigned[j]]
        assigned[members] = True
        clusters.append(members)
    return clusters


def cluster_split(smiles, cutoff=CLUSTER_CUTOFF, seed=CLUSTER_SEED, fraction=CLUSTER_FRACTION,
                  clusters=None):
    """Shuffled whole clusters fill test, then val, to >= `fraction` each; the rest is train."""
    clusters = butina_clusters(smiles, cutoff) if clusters is None else clusters
    clusters = list(clusters)
    random.Random(seed).shuffle(clusters)
    train_idx, val_idx, test_idx = [], [], []
    for cluster in clusters:
        if len(test_idx) < fraction * len(smiles):
            test_idx += cluster
        elif len(val_idx) < fraction * len(smiles):
            val_idx += cluster
        else:
            train_idx += cluster
    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


def labels(n, parts):
    """One train/val/test label per molecule from the three index lists."""
    out = np.empty(n, dtype=object)
    for name, idx in zip(("train", "val", "test"), parts):
        out[list(idx)] = name
    return out


def read_split(name):
    """Positional train, val and test indices of a split, e.g. `random_42` or `oos_styryl`."""
    split = pd.read_csv(SPLITS / f"{name}.csv")["split"].to_numpy()
    return tuple(np.flatnonzero(split == part) for part in ("train", "val", "test"))


def main():
    import argparse

    argparse.ArgumentParser(description=__doc__.splitlines()[1]).parse_args()
    dataset = pd.read_csv(DATASET, usecols=["idx", "smiles"])
    SPLITS.mkdir(exist_ok=True)

    n = len(dataset)
    splits = {f"random_{seed}": labels(n, random_split(n, seed)) for seed in RANDOM_SEEDS}
    smiles = dataset["smiles"].tolist()
    for family in OOS_FAMILIES:
        splits[f"oos_{family}"] = labels(n, oos_split(smiles, family=family))
    splits["cluster_butina"] = labels(n, cluster_split(smiles))

    for name, split in splits.items():
        out = SPLITS / f"{name}.csv"
        pd.DataFrame({"idx": dataset["idx"], "split": split}).to_csv(
            out, index=False, lineterminator="\n")
        counts = pd.Series(split).value_counts()
        print(f"{out.name}  "
              + "  ".join(f"{part} {counts.get(part, 0)}" for part in ("train", "val", "test")))


if __name__ == "__main__":
    main()
