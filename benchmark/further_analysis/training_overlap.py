# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.4.2", "pandas==2.3.3", "openpyxl==3.1.5", "rdkit==2025.9.4"]
# ///
"""
Overlap of the molecules the ML model predicts for with its training set.

Reads   ../../ml/data/training_dataset_full.csv                 training set of model_final.pt
        ../../data/compound_identification.xlsx                 benchmark quenchers
        ../results/literature/predictions_<case>.csv            literature cases
Writes  results/training_overlap/molecules.csv   per molecule: case, compound id, SI label,
                                                 name, SMILES, in_training, nn_tanimoto,
                                                 nearest training SMILES
        results/training_overlap/summary.csv     per case: n, n_in_training, median, min and
                                                 max of nn_tanimoto, n with nn_tanimoto >= 0.6
                                                 and < 0.4

    uv run benchmark/further_analysis/training_overlap.py

in_training: canonical SMILES without stereochemistry equal to that of a training molecule.
nn_tanimoto: largest Tanimoto similarity to a training molecule, Morgan fingerprints
(radius 2, 2048 bits). Molecule sets, order and labels as in the SI tables.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TRAINING = ROOT / "ml" / "data" / "training_dataset_full.csv"
QUENCHERS = ROOT / "data" / "compound_identification.xlsx"
LITERATURE = HERE.parent / "results" / "literature"
RESULTS = HERE / "results" / "training_overlap"

NN_HIGH, NN_LOW = 0.6, 0.4

# (case, predictions file, [(compound_id, SI label)])
LITERATURE_CASES = [
    ("Paton", "paton_2024",
     [("P1", "Paton-1"), ("P2-E", "(E)-Paton-2"), ("P2-Z", "(Z)-Paton-2")]
     + [(f"P{k}", f"Paton-{k}") for k in range(3, 24)]),
    ("Ma", "ma_2023",
     [(c, c) for c in ("quinoline", "isoquinoline", "phenanthridine", "benzofquinoline",
                       "47phenanthroline")]
     + [(c, f"Ma-{c}") for c in "abcdefghijkl"]
     + [(c, c) for c in ("anthracene", "phenanthrene")]),
    ("Maseras", "sole_daura_2024",
     [(f"{k}{iso}", f"({iso})-Maseras-{k}") for k in range(1, 5) for iso in "EZ"]
     + [("PC_TX", "TXT")]),
    ("Leonori", "leonori_2025",
     [(f"N{k}", f"Leonori-N{k}") for k in range(1, 37)]
     + [("1E", "(E)-Leonori-5"), ("1Z", "(Z)-Leonori-5"), ("2E", "(E)-Leonori-2"),
        ("2Z", "(Z)-Leonori-2"), ("27", "Leonori-27"), ("S11E", "(E)-Leonori-S11"),
        ("S11Z", "(Z)-Leonori-S11"), ("S12", "Leonori-S12")]),
    ("Bach", "bach_2026",
     [(c, f"Bach-{c}") for c in ("7a", "7b", "7c", "7d", "7f", "7g", "7h", "7i", "7j", "7k",
                                 "7l", "7m", "7n", "11", "13b", "13c", "13d")]
     + [("PC_XT", "XT"), ("PC_TXT", "TXT")]),
]

FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def mol(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(f"unparsable SMILES: {smiles}")
    return m


def no_stereo_smiles(m):
    """Canonical SMILES with stereochemistry removed."""
    m = Chem.Mol(m)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def molecules():
    """case, compound_id, label, name, smiles of every molecule, in SI order."""
    q = pd.read_excel(QUENCHERS, sheet_name="Quenchers")
    rows = [("quenchers", f"Q{r.quencher_id}", f"Q{r.quencher_id}", r.name, r.smiles)
            for r in q.sort_values("quencher_id").itertuples()]
    for case, stem, ids in LITERATURE_CASES:
        p = pd.read_csv(LITERATURE / f"predictions_{stem}.csv").set_index("compound_id")
        rows += [(case, cid, label, p.at[cid, "name"], p.at[cid, "smiles"]) for cid, label in ids]
    return pd.DataFrame(rows, columns=["case", "compound_id", "label", "name", "smiles"])


def main():
    RDLogger.DisableLog("rdApp.*")
    train = pd.read_csv(TRAINING, usecols=["smiles"])["smiles"].to_numpy()
    train_mols = [mol(s) for s in train]
    train_keys = {no_stereo_smiles(m) for m in train_mols}
    train_fps = [FINGERPRINT.GetFingerprint(m) for m in train_mols]

    table = molecules()
    in_training, nn, nearest = [], [], []
    for s in table["smiles"]:
        m = mol(s)
        in_training.append("yes" if no_stereo_smiles(m) in train_keys else "no")
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(FINGERPRINT.GetFingerprint(m), train_fps))
        j = int(sims.argmax())
        nn.append(sims[j])
        nearest.append(train[j])
    table["in_training"] = in_training
    table["nn_tanimoto"] = np.round(nn, 3)
    table["nn_training_smiles"] = nearest

    t = table.assign(nn=nn, yes=table["in_training"] == "yes")
    summary = t.groupby("case", sort=False).agg(
        n=("smiles", "size"), n_in_training=("yes", "sum"),
        nn_tanimoto_median=("nn", "median"), nn_tanimoto_min=("nn", "min"),
        nn_tanimoto_max=("nn", "max"),
        n_nn_tanimoto_ge_0_6=("nn", lambda x: int((x >= NN_HIGH).sum())),
        n_nn_tanimoto_lt_0_4=("nn", lambda x: int((x < NN_LOW).sum())),
    ).reset_index().round(3)

    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "molecules.csv", index=False, lineterminator="\n")
    summary.to_csv(RESULTS / "summary.csv", index=False, lineterminator="\n")
    print(summary.to_string(index=False))
    print(table[table["in_training"] == "yes"][["case", "label", "name"]].to_string(index=False))
    print(f"\n{len(table)} molecules, {len(train)} training molecules -> {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
