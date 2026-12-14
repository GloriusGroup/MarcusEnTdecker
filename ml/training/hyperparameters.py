"""
Hyperparameters of the graph MDN: trial 55 (lowest validation loss) of Leon Schlosser's
Optuna search, ml/results/hyperparameter_optimization/optuna_results.csv.

`tuned_hyperparameters` reads the best trial of a search on another split instead,
ml/results/hyperparameter_optimization/optuna_results_<split>.csv.
"""

import csv

from ml.training.test_predictions import RESULTS

OPTUNA_RESULTS = RESULTS / "hyperparameter_optimization"
SPLIT = "random_42"

#: Recorded in checkpoints under `hyperparameters`.
NAME = "trial_55"

HYPERPARAMETERS = {
    "node_hidden_dim": 512,
    "encoder_layers": 5,
    "encoder_dropout": 0.07465492107616403,
    "num_heads": 4,
    "walk_length": 7,
    "pe_dim": 64,
    "n_components": 5,
    "mdn_hidden_dims": [128, 128],
    "mdn_dropout": 0.15748581493970132,
    "lr": 0.0002432899422488752,
    "weight_decay": 1.6542298899097116e-06,
}


def optuna_results(split=SPLIT):
    """optuna_results.csv of the search on random_42, optuna_results_<split>.csv otherwise."""
    name = "optuna_results.csv" if split == SPLIT else f"optuna_results_{split}.csv"
    return OPTUNA_RESULTS / name


def tuned_hyperparameters(split):
    """Name (`<split>/trial_<n>`) and hyperparameters of the best COMPLETE trial on `split`."""
    with open(optuna_results(split), newline="", encoding="utf-8") as f:
        complete = [r for r in csv.DictReader(f) if r["state"] == "COMPLETE"]
    best = min(complete, key=lambda r: float(r["value"]))
    p = {k[len("params_"):]: v for k, v in best.items() if k.startswith("params_")}
    return f"{split}/trial_{best['number']}", {
        "node_hidden_dim": int(p["base_node_hidden_dim"]) * int(p["num_heads"]),
        "encoder_layers": int(p["encoder_layers"]),
        "encoder_dropout": float(p["encoder_dropout"]),
        "num_heads": int(p["num_heads"]),
        "walk_length": int(p["walk_length"]),
        "pe_dim": int(p["pe_dim"]),
        "n_components": int(p["n_components"]),
        "mdn_hidden_dims": [int(p["mdn_hidden_dim_size"])] * int(p["n_mdn_layers"]),
        "mdn_dropout": float(p["mdn_dropout"]),
        "lr": float(p["lr"]),
        "weight_decay": float(p["weight_decay"]),
    }
