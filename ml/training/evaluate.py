"""
Metrics of the validation runs, from their test predictions.

Reads   ml/results/<run>/test_predictions_{graph,node}.csv   for every run folder that has them
Writes  ml/results/metrics.csv                  MAE, RMSE, R², Spearman ρ per run and target
        ml/results/metrics_random_splits.csv    mean and population SD over the random splits
        ml/results/metrics_seed_ensembles.csv   mean and population SD over the seeds of a run:
                                                <run> (seed 42) and <run>_seed<seed>

    uv run --extra ml python -m ml.training.evaluate

Spin population: pooled over all test atoms, no ρ. Rounding: kcal/mol 2 decimals, unitless 3.

Adapted from Leon Schlosser's evaluation scripts.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from ml.training.splits import RANDOM_SEEDS
from ml.training.test_predictions import ALL_TARGETS, NODE_TARGETS, RESULTS, run_dir

RANDOM_SPLITS = [f"random_{seed}" for seed in RANDOM_SEEDS]
SPLITS = RANDOM_SPLITS + ["oos_styryl"]
ENSEMBLE_SEEDS = RANDOM_SEEDS[1:]


def decimals(target):
    return 3 if target in NODE_TARGETS else 2


def runs():
    """SPLITS, then every other run folder with test predictions, sorted."""
    found = sorted(p.parent.name for p in RESULTS.glob("*/test_predictions_graph.csv"))
    return SPLITS + [run for run in found if run not in SPLITS]


def predictions(split, target):
    """Targets and predictions of one target on the test set of a split."""
    kind = "node" if target in NODE_TARGETS else "graph"
    path = run_dir(split) / f"test_predictions_{kind}.csv"
    if not path.exists():
        return None
    data = pd.read_csv(path)
    return data[f"{target}_target"].to_numpy(), data[f"{target}_pred"].to_numpy()


def split_metrics(splits):
    rows = []
    for split in splits:
        for target in ALL_TARGETS:
            found = predictions(split, target)
            if found is None:
                continue
            y, yhat = found
            rows.append({"split": split, "target": target, "n": len(y),
                         "mae": mean_absolute_error(y, yhat),
                         "rmse": root_mean_squared_error(y, yhat),
                         "r2": r2_score(y, yhat),
                         "rho": np.nan if target in NODE_TARGETS else spearmanr(y, yhat).statistic})
    return pd.DataFrame(rows)


def summary(metrics, splits=RANDOM_SPLITS, count="n_splits"):
    rows = []
    for target, group in metrics[metrics["split"].isin(splits)].groupby("target", sort=False):
        row = {"target": target, count: len(group)}
        for col in ("mae", "rmse", "r2", "rho"):
            row[f"{col}_mean"] = group[col].to_numpy().mean()
            row[f"{col}_sd"] = group[col].to_numpy().std()
        rows.append(row)
    return pd.DataFrame(rows)


def seed_ensembles(metrics):
    """summary() over <run> and its <run>_seed<seed> runs, for every run that has them."""
    found = set(metrics["split"])
    tables = []
    for run in metrics["split"].unique():
        members = [run] + [f"{run}_seed{seed}" for seed in ENSEMBLE_SEEDS]
        if not any(m in found for m in members[1:]):
            continue
        table = summary(metrics, members, count="n_runs")
        table.insert(0, "run", run)
        tables.append(table)
    if not tables:
        return pd.DataFrame(columns=["run", "target", "n_runs"])
    return pd.concat(tables, ignore_index=True)


def rounded(table):
    """Two decimals for kcal/mol, three for unitless values; counts untouched."""
    table = table.copy()
    per_target = [c for c in table.columns if c.startswith(("mae", "rmse"))]
    for target in table["target"].unique():
        rows = table["target"] == target
        table.loc[rows, per_target] = table.loc[rows, per_target].round(decimals(target))
    unitless = [c for c in table.columns if c.startswith(("r2", "rho"))]
    table[unitless] = table[unitless].round(3)
    return table


def evaluate():
    """Write the three metric tables; needs all random splits."""
    metrics = split_metrics(runs())
    found = set(metrics["split"]) if not metrics.empty else set()
    missing_random = [s for s in RANDOM_SPLITS if s not in found]
    if missing_random:
        raise SystemExit("no test predictions for " + ", ".join(missing_random))
    missing = [s for s in SPLITS if s not in found]
    if missing:
        print("no test predictions for " + ", ".join(missing))

    outputs = {"metrics.csv": metrics,
               "metrics_random_splits.csv": summary(metrics),
               "metrics_seed_ensembles.csv": seed_ensembles(metrics)}
    for file, table in outputs.items():
        rounded(table).to_csv(RESULTS / file, index=False, lineterminator="\n")
        print(f"wrote {file} ({len(table)} rows)")


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[1]).parse_args()
    evaluate()


if __name__ == "__main__":
    main()
