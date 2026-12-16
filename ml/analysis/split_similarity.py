"""
Similarity of the test molecules of each split to its training molecules.

Reads   ml/data/training_dataset_full.csv, ml/data/splits/<split>.csv
Writes  ml/results/split_similarity.csv   one row per split

    uv run --group ml python -m ml.analysis.split_similarity

Morgan fingerprints (radius 2, 2048 bits), Tanimoto similarity Tc of every test molecule to
every training molecule (validation molecules not counted). Columns: n_test; nearest-neighbour
Tc median, 5th and 95th percentile, mean; fraction of test molecules with nearest-neighbour
Tc >= 0.6 and < 0.4; mean number of training molecules with Tc >= 0.6 per test molecule; per
graph target the training and test mean and the two-sample KS statistic.

Rounding: kcal/mol 2 decimals, unitless 3.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ml.training.splits import DATASET, OOS_FAMILIES, RANDOM_SEEDS, morgan_fingerprints, read_split
from ml.training.test_predictions import GRAPH_TARGETS, RESULTS

SPLITS = ([f"random_{seed}" for seed in RANDOM_SEEDS]
          + [f"oos_{family}" for family in OOS_FAMILIES] + ["cluster_butina"])
NEIGHBOUR_TC = 0.6
DISTANT_TC = 0.4


def nearest_neighbours(test_fps, train_fps, threshold=NEIGHBOUR_TC):
    """Nearest-neighbour Tc and number of training molecules with Tc >= threshold, per test molecule."""
    from rdkit import DataStructs

    nn, count = [], []
    for fp in test_fps:
        tc = np.array(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
        nn.append(tc.max())
        count.append(int((tc >= threshold).sum()))
    return np.array(nn), np.array(count)


def split_similarity(split, data, fps):
    """One row of split_similarity.csv."""
    train_idx, _, test_idx = read_split(split)
    nn, count = nearest_neighbours([fps[i] for i in test_idx], [fps[i] for i in train_idx])
    row = {"split": split, "n_test": len(test_idx),
           "nn_tc_median": np.median(nn), "nn_tc_p5": np.percentile(nn, 5),
           "nn_tc_p95": np.percentile(nn, 95), "nn_tc_mean": nn.mean(),
           "frac_nn_tc_ge_0.6": (nn >= NEIGHBOUR_TC).mean(),
           "frac_nn_tc_lt_0.4": (nn < DISTANT_TC).mean(),
           "neighbours_tc_ge_0.6_mean": count.mean()}
    for target in GRAPH_TARGETS:
        train, test = data[target].to_numpy()[train_idx], data[target].to_numpy()[test_idx]
        row[f"{target}_train_mean"] = round(train.mean(), 2)
        row[f"{target}_test_mean"] = round(test.mean(), 2)
        row[f"{target}_ks"] = ks_2samp(train, test).statistic
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[1]).parse_args()
    data = pd.read_csv(DATASET, usecols=["smiles"] + GRAPH_TARGETS)
    fps = morgan_fingerprints(data["smiles"].tolist())
    table = pd.DataFrame([split_similarity(split, data, fps) for split in SPLITS])
    out = RESULTS / "split_similarity.csv"
    table.to_csv(out, index=False, lineterminator="\n")
    print(f"wrote {out} ({len(table)} rows)")


if __name__ == "__main__":
    main()
