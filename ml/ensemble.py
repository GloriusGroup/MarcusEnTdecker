"""
The five full-data models as one ensemble.

    from ml.ensemble import predict
    predict(["c1ccccc1"])     # the columns of ml.prediction.predict, plus the ones below

    from ml.predict import RatePredictor
    RatePredictor(ensemble=True).predict(photocatalyst, quencher)

    ent-ml predict SMILES ...            ensemble (default)
    ent-ml predict --single SMILES ...   ml/data/model_final.pt alone

Members: ml/data/model_final.pt (seed 42) and ml/results/full_seed<seed>/model.pt. Not in
the installed package; outside a checkout, pass `checkpoints=`.

Equal-weight mixture of the M members' Gaussian mixtures (weights / M), with member mean m_i
and mixture SD s_i:

    mean       = (1/M) sum_i m_i
    sigma_ale  = sqrt((1/M) sum_i s_i^2)
    sigma_epi  = sqrt((1/M) sum_i (m_i - mean)^2)
    sigma_tot  = sqrt(sigma_ale^2 + sigma_epi^2)     `<target>_uncertainty`

Added columns per graph target: `<target>_sigma_ale`, `_sigma_epi`, `_flag` (green, yellow,
red; ml.reliability); then `flag` (the worst target) and `warnings`; with `nearest=True` also
`nearest_smiles` and `nearest_tanimoto`.
"""

from __future__ import annotations

import importlib.resources as ir
import threading
from pathlib import Path
from typing import Iterable

import numpy as np

RESULTS = Path(str(ir.files("ml"))) / "results"
MODEL_FINAL = Path(str(ir.files("ml.data").joinpath("model_final.pt")))
SEEDS = (101, 143, 404, 666)
BATCH_SIZE = 48

#: Column names of the graph targets in the prediction table, in model output order.
GRAPH_COLUMNS = ("triplet_energy_adiabatic", "lamda_S_T", "lamda_T_S")


def default_checkpoints() -> list[Path]:
    """model_final.pt and the four seed models."""
    return [MODEL_FINAL] + [RESULTS / f"full_seed{seed}" / "model.pt" for seed in SEEDS]


def require_checkout(checkpoints: Iterable[Path]) -> None:
    """FileNotFoundError naming the checkpoints and reliability files that are absent."""
    from ml.reliability import TC_LIMIT, THRESHOLDS, TRAINING

    missing = [str(p) for p in [*checkpoints, THRESHOLDS, TC_LIMIT, TRAINING]
               if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(
            "the ensemble needs a repository checkout; missing " + ", ".join(missing)
            + " (ent-ml --single or ml.prediction.predict use model_final.pt alone)")


def combine(outputs: list[dict]) -> dict:
    """Equal-weight mixture of the members: mean, aleatoric and epistemic SD, pooled mixture.

    Each output: `mean`, `sd` (mixture SD) and the mixture `mu`, `sigma`, `pi`.
    """
    means = np.stack([o["mean"] for o in outputs])
    sds = np.stack([o["sd"] for o in outputs])
    return {"mean": means.mean(axis=0), "aleatoric": np.sqrt((sds ** 2).mean(axis=0)),
            "spread": means.std(axis=0),
            "mu": np.concatenate([o["mu"] for o in outputs], axis=-1),
            "sigma": np.concatenate([o["sigma"] for o in outputs], axis=-1),
            "pi": np.concatenate([o["pi"] for o in outputs], axis=-1) / len(outputs)}


def _member(head: dict) -> dict:
    """One head of ml.model.inference.predict as combine() takes it."""
    return {"mean": head["predictions"], "sd": head["uncertainties"], **head["mdn_params"]}


def _head(combined: dict) -> dict:
    """A combined head shaped as ml.model.inference.predict's, for ml.prediction.frame."""
    return {"predictions": combined["mean"],
            "uncertainties": np.sqrt(combined["aleatoric"] ** 2 + combined["spread"] ** 2),
            "mdn_params": {k: combined[k] for k in ("mu", "sigma", "pi")}}


class Ensemble:
    """Several checkpoints that predict together. The models load on the first prediction."""

    def __init__(self, checkpoints: Iterable[str | Path] | None = None, device: str = "cpu"):
        self.checkpoints = ([Path(p) for p in checkpoints] if checkpoints is not None
                            else default_checkpoints())
        if not self.checkpoints:
            raise ValueError("an ensemble needs at least one checkpoint")
        require_checkout(self.checkpoints)
        self.device = device
        self._members = None
        self._lock = threading.Lock()

    def _load(self, smiles: list[str]) -> list[tuple]:
        import torch

        from ml.model.inference import build_model

        members = []
        for path in self.checkpoints:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            model = build_model(checkpoint, self.device, smiles, batch_size=BATCH_SIZE)
            members.append((model, checkpoint["scaler"], checkpoint["model_config"]))
        return members

    def outputs(self, smiles: Iterable[str]) -> dict:
        """combine() of the graph and the node head."""
        from torch.utils.data import DataLoader

        from ml.model.inference import predict
        from ml.utils.molecule_dataset import MoleculeDataset, collate_fn

        smiles = list(smiles)
        with self._lock:
            if self._members is None:
                self._members = self._load(smiles)
            results = []
            for model, scaler, config in self._members:
                dataset = MoleculeDataset(smiles, positional_encoding_kwargs=config)
                loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                                    collate_fn=collate_fn)
                results.append(predict(model, loader, self.device, scaler))
        return {head: combine([_member(r[head]) for r in results]) for head in ("graph", "node")}

    def predict(self, smiles: Iterable[str], nearest: bool = False):
        """The table of ml.prediction.predict with the ensemble, plus the reliability columns."""
        from ml.prediction import frame
        from ml.reliability import LIGHTS, assess, target_lights, thresholds

        smiles = list(smiles)
        out = self.outputs(smiles)
        table = frame(smiles, _head(out["graph"]), _head(out["node"]))

        graph = out["graph"]
        flags = target_lights(graph["spread"], thresholds())
        for i, name in enumerate(GRAPH_COLUMNS):
            table[f"{name}_sigma_ale"] = graph["aleatoric"][:, i]
            table[f"{name}_sigma_epi"] = graph["spread"][:, i]
            table[f"{name}_flag"] = [LIGHTS[k] for k in flags[:, i]]
        table["flag"] = [LIGHTS[k] for k in flags.max(axis=1)]
        table["warnings"], neighbours = assess(smiles)
        if nearest:
            table["nearest_smiles"] = [s for s, _ in neighbours]
            table["nearest_tanimoto"] = [tc for _, tc in neighbours]
        return table


_default: Ensemble | None = None
_default_lock = threading.Lock()


def predict(smiles: Iterable[str], checkpoints: Iterable[str | Path] | None = None,
            device: str = "cpu", nearest: bool = False):
    """Predict with the ensemble; the default (full-data) ensemble is cached."""
    global _default
    if checkpoints is not None:
        return Ensemble(checkpoints, device).predict(smiles, nearest=nearest)
    with _default_lock:
        if _default is None:
            _default = Ensemble(device=device)
    return _default.predict(smiles, nearest=nearest)
