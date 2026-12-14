"""
Test-set predictions of a trained checkpoint.

Reads   ml/results/<split>/model.pt              the checkpoint trained on that split
        ml/data/splits/<split>.csv, ml/data/training_dataset_full.csv
Writes  ml/results/<split>/test_predictions_graph.csv   one row per test molecule: idx, smiles,
                                                         <target>_target, _pred, _uncertainty
        ml/results/<split>/test_predictions_node.csv    one row per atom of a test molecule:
                                                         idx, atom, spin_population_*

    uv run --extra ml python -m ml.training.test_predictions random_42 random_101 ...

A seeded or retuned run (train.py --seed/--tuned-on) keeps its checkpoint and predictions in its
own run folder; the predictions are for the test set of the underlying split.

Adapted from Leon Schlosser's test-prediction and training scripts.
"""

import argparse
import ast
import importlib.resources as ir
from pathlib import Path

import numpy as np
import pandas as pd

from ml.training.splits import DATASET, read_split

RESULTS = Path(str(ir.files("ml"))) / "results"

GRAPH_TARGETS = ["adiabatic_energy", "lambda_acceptor_singlet", "lambda_donor_triplet"]
NODE_TARGETS = ["spin_population"]
ALL_TARGETS = GRAPH_TARGETS + NODE_TARGETS


def run_dir(split, tuned_on=None, seed=None):
    """ml/results/<split>[_hp-<tuned_on>][_seed<seed>]."""
    name = split
    if tuned_on is not None:
        name += f"_hp-{tuned_on}"
    if seed is not None:
        name += f"_seed{seed}"
    return RESULTS / name


def load_dataset():
    """The training dataset, with spin populations parsed as Leon's `compute_targets` does."""
    data = pd.read_csv(DATASET)
    data["spin_population"] = data["spin_population"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    return data


def write_test_predictions(split, device="cpu", data=None, out_dir=None):
    """Predict the test molecules of `split` with the checkpoint in `out_dir`; write both CSVs."""
    from ml.model import inference

    out_dir = run_dir(split) if out_dir is None else out_dir
    checkpoint_path = out_dir / "model.pt"

    data = load_dataset() if data is None else data
    _, _, test_idx = read_split(split)
    test = data.iloc[test_idx].reset_index(drop=True)

    result = inference.get_predictions(test["smiles"].tolist(), model_path=checkpoint_path,
                                       device=device, task="all")

    graph = pd.DataFrame({"idx": test["idx"], "smiles": test["smiles"]})
    for i, target in enumerate(GRAPH_TARGETS):
        graph[f"{target}_target"] = test[target].to_numpy()
        graph[f"{target}_pred"] = result["graph"]["predictions"][:, i]
        graph[f"{target}_uncertainty"] = result["graph"]["uncertainties"][:, i]

    atoms = test["spin_population"].map(len).to_numpy()
    node = pd.DataFrame({"idx": np.repeat(test["idx"].to_numpy(), atoms),
                         "atom": np.concatenate([np.arange(k) for k in atoms])})
    node["spin_population_target"] = np.concatenate(test["spin_population"].tolist())
    node_pred = result["node"]["predictions"].ravel()
    if len(node_pred) != len(node):
        raise ValueError(f"{split}: {len(node_pred)} atom predictions for {len(node)} atoms")
    node["spin_population_pred"] = node_pred
    node["spin_population_uncertainty"] = result["node"]["uncertainties"].ravel()

    graph.to_csv(out_dir / "test_predictions_graph.csv", index=False, lineterminator="\n")
    node.to_csv(out_dir / "test_predictions_node.csv", index=False, lineterminator="\n")
    return graph, node


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("splits", nargs="+", help="split names, e.g. random_42 oos_styryl")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    data = load_dataset()
    for split in args.splits:
        graph, node = write_test_predictions(split, args.device, data)
        print(f"{split}: {len(graph)} molecules, {len(node)} atoms")


if __name__ == "__main__":
    main()
