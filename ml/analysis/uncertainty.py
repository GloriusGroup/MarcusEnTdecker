"""
Aleatoric and epistemic uncertainty of the five-seed ensembles, and their traffic light.

The light is built on the ensemble spread; with --external also for the full-data ensemble.

Reads   ml/data/training_dataset_full.csv, ml/data/splits/<split>.csv
        ml/results/<run>[_seed<seed>]/model.pt          the five members of each ensemble
        ml/data/model_final.pt, ml/results/full_seed<seed>/model.pt   with --external
        <external>.csv   with --external: columns case, compound_id, label, name, smiles, e.g.
                         benchmark/further_analysis/results/training_overlap/molecules.csv
Writes  ml/results/uncertainty_calibration.csv   per ensemble, model (ensemble, single) and
                                                 target: Spearman rho of |error| with the
                                                 aleatoric and the epistemic SD, coverage of
                                                 the central 1 and 2 sigma intervals, MAE of
                                                 the most and least certain decile
        ml/results/uncertainty_thresholds.csv    per graph target: green and yellow limits of
                                                 the spread
        ml/results/uncertainty_lights.csv        per ensemble and light: n, fraction, MAE per
                                                 graph target
        ml/results/uncertainty_external.csv      with --external: per molecule, the full-data
                                                 ensemble's predictions, spread and light, the
                                                 warnings, nn_tc and the nearest training SMILES

    uv run --extra ml python -m ml.analysis.uncertainty [--external CSV] [--cache DIR]

CPU inference of every member on the test set of its split; --cache keeps its outputs as npz.
Aleatoric SD: root mean square of the members' mixture SDs. Epistemic SD (spread): population
SD of the five member means. Total: equal-weight mixture of the five members; coverage from its
CDF F, |F(y) - 0.5| <= Phi(k) - 0.5; deciles of the total SD, closed on both sides. Lights from
the random_42 ensemble on its validation set: green <= p90, yellow <= p99, red above, per
graph target; a molecule's light is its worst. Warnings: an element in no training molecule,
in fewer than 10, a heavy-atom count outside the training range. nn_tc: largest Tanimoto
similarity to a training molecule (Morgan, radius 2, 2048 bits). Spin population: pooled over
all test atoms, in uncertainty_calibration.csv only. single: the seed-42 member alone, its
mixture SD as the aleatoric and total SD, no epistemic SD. Rounding: kcal/mol 2 decimals,
unitless 3.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from ml.training.evaluate import ENSEMBLE_SEEDS, decimals
from ml.training.splits import PACKAGE_DATA, morgan_fingerprints, read_split
from ml.training.test_predictions import (GRAPH_TARGETS, NODE_TARGETS, RESULTS, load_dataset,
                                          run_dir)

ENSEMBLES = ["random_42", "oos_styryl_hp-oos_vinyl_imine_alkyne"]
REFERENCE = "random_42"
FULL_MEMBERS = [PACKAGE_DATA / "model_final.pt"] + [
    RESULTS / f"full_seed{seed}" / "model.pt" for seed in ENSEMBLE_SEEDS]

GREEN, YELLOW = 90, 99
LIGHTS = ("green", "yellow", "red")
RARE_ELEMENT = 10


def members(run):
    """<run> and its <run>_seed<seed> folders."""
    return [run] + [f"{run}_seed{seed}" for seed in ENSEMBLE_SEEDS]


def split_of(run):
    """The split a run folder was trained on."""
    return run.split("_hp-")[0].split("_seed")[0]


def member_outputs(checkpoint, smiles, name, cache=None):
    """Graph and node mean, mixture SD and mixture parameters of one checkpoint, on CPU."""
    path = None if cache is None else Path(cache) / f"{name}.npz"
    if path is not None and path.exists():
        saved = np.load(path)
        return {head: {k: saved[f"{head}_{k}"] for k in ("mean", "sd", "mu", "sigma", "pi")}
                for head in ("graph", "node")}
    from ml.model import inference

    result = inference.get_predictions(list(smiles), model_path=checkpoint, device="cpu",
                                       task="all")
    out = {head: {"mean": result[head]["predictions"], "sd": result[head]["uncertainties"],
                  **result[head]["mdn_params"]} for head in ("graph", "node")}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f"{head}_{k}": v for head, d in out.items() for k, v in d.items()})
    return out


def combine(outputs):
    """Equal-weight mixture of the members: mean, aleatoric and epistemic SD, pooled mixture."""
    means = np.stack([o["mean"] for o in outputs])
    sds = np.stack([o["sd"] for o in outputs])
    return {"mean": means.mean(axis=0), "aleatoric": np.sqrt((sds ** 2).mean(axis=0)),
            "spread": means.std(axis=0),
            "mu": np.concatenate([o["mu"] for o in outputs], axis=-1),
            "sigma": np.concatenate([o["sigma"] for o in outputs], axis=-1),
            "pi": np.concatenate([o["pi"] for o in outputs], axis=-1) / len(outputs)}


def mixture_cdf(y, mu, sigma, pi):
    """F(y) of a Gaussian mixture; y (n, targets), parameters (n, targets, components)."""
    return (pi * norm.cdf((y[..., None] - mu) / sigma)).sum(axis=-1)


def decile_maes(abs_error, unc):
    """MAE in the lowest and the highest decile of the uncertainty."""
    edges = np.quantile(unc, np.linspace(0, 1, 11))
    lowest = abs_error[(unc >= edges[0]) & (unc <= edges[1])]
    highest = abs_error[(unc >= edges[-2]) & (unc <= edges[-1])]
    return lowest.mean(), highest.mean()


def calibration(y, mean, aleatoric, spread, cdf):
    """One target: y, mean, aleatoric and epistemic SD (None: single model) and F(y)."""
    abs_error = np.abs(mean - y)
    total = aleatoric if spread is None else np.sqrt(aleatoric ** 2 + spread ** 2)
    most, least = decile_maes(abs_error, total)
    return {"n": len(y),
            "rho_abs_error_aleatoric": spearmanr(abs_error, aleatoric).statistic,
            "rho_abs_error_epistemic": (np.nan if spread is None
                                        else spearmanr(abs_error, spread).statistic),
            "within_1_sigma": np.mean(np.abs(cdf - 0.5) <= norm.cdf(1) - 0.5),
            "within_2_sigma": np.mean(np.abs(cdf - 0.5) <= norm.cdf(2) - 0.5),
            "mae_most_certain_decile": most,
            "mae_least_certain_decile": least}


def thresholds(spread):
    """Green and yellow limits of the spread, per graph target."""
    return pd.DataFrame({"target": GRAPH_TARGETS, "n": len(spread),
                         "green_max": np.percentile(spread, GREEN, axis=0),
                         "yellow_max": np.percentile(spread, YELLOW, axis=0)})


def lights(spread, limits):
    """0 green, 1 yellow, 2 red per molecule: the worst graph target."""
    green = limits["green_max"].to_numpy()
    yellow = limits["yellow_max"].to_numpy()
    return ((spread > green).astype(int) + (spread > yellow).astype(int)).max(axis=1)


def element_warnings(mol, element_counts, heavy_range):
    """Elements in no or fewer than RARE_ELEMENT training molecules; heavy atoms out of range."""
    warnings = []
    for element in sorted({a.GetSymbol() for a in mol.GetAtoms()}):
        count = element_counts.get(element, 0)
        if count == 0:
            warnings.append(f"element {element} not in training")
        elif count < RARE_ELEMENT:
            warnings.append(f"element {element} in {count} training molecules")
    heavy = mol.GetNumHeavyAtoms()
    if not heavy_range[0] <= heavy <= heavy_range[1]:
        warnings.append(f"{heavy} heavy atoms")
    return "; ".join(warnings)


def ensemble_predictions(run, data, part, cache=None):
    """Targets, combined graph and node outputs and the seed-42 member's on one part."""
    _, val_idx, test_idx = read_split(split_of(run))
    idx = {"val": val_idx, "test": test_idx}[part]
    smiles = data["smiles"].iloc[idx].tolist()
    outputs = [member_outputs(run_dir(m) / "model.pt", smiles, f"{m}_{part}", cache)
               for m in members(run)]
    return {"y": data[GRAPH_TARGETS].to_numpy()[idx],
            "y_node": np.concatenate(data["spin_population"].iloc[idx].tolist())[:, None],
            "graph": combine([o["graph"] for o in outputs]),
            "node": combine([o["node"] for o in outputs]),
            "single": outputs[0]}


def analyse(data, cache=None):
    """Calibration, limits and lights of the ensembles."""
    val = ensemble_predictions(REFERENCE, data, "val", cache)
    limits = thresholds(val["graph"]["spread"])
    calib, light_rows = [], []
    for run in ENSEMBLES:
        p = ensemble_predictions(run, data, "test", cache)
        for head, targets, y in [("graph", GRAPH_TARGETS, p["y"]),
                                 ("node", NODE_TARGETS, p["y_node"])]:
            c, m = p[head], p["single"][head]
            cdf = mixture_cdf(y, c["mu"], c["sigma"], c["pi"])
            cdf_single = mixture_cdf(y, m["mu"], m["sigma"], m["pi"])
            for i, target in enumerate(targets):
                calib.append({"ensemble": run, "model": "ensemble", "target": target,
                              **calibration(y[:, i], c["mean"][:, i], c["aleatoric"][:, i],
                                            c["spread"][:, i], cdf[:, i])})
                calib.append({"ensemble": run, "model": "single", "target": target,
                              **calibration(y[:, i], m["mean"][:, i], m["sd"][:, i], None,
                                            cdf_single[:, i])})
        abs_error = np.abs(p["graph"]["mean"] - p["y"])
        light = lights(p["graph"]["spread"], limits)
        for k, name in enumerate(LIGHTS):
            inside = light == k
            light_rows.append({
                "ensemble": run, "light": name, "n": int(inside.sum()),
                "fraction": inside.mean(),
                **{f"mae_{t}": abs_error[inside, i].mean() if inside.any() else np.nan
                   for i, t in enumerate(GRAPH_TARGETS)}})
    return {"uncertainty_calibration.csv": pd.DataFrame(calib),
            "uncertainty_thresholds.csv": limits,
            "uncertainty_lights.csv": pd.DataFrame(light_rows)}, limits


def external(molecules, data, limits, cache=None):
    """The full-data ensemble on external molecules."""
    from collections import Counter

    from rdkit import Chem, DataStructs

    smiles = molecules["smiles"].tolist()
    outputs = [member_outputs(path, smiles, f"{path.parent.name}_{path.stem}_external", cache)
               for path in FULL_MEMBERS]
    graph = combine([o["graph"] for o in outputs])
    mols = [Chem.MolFromSmiles(s) for s in data["smiles"]]
    element_counts = Counter(e for m in mols for e in {a.GetSymbol() for a in m.GetAtoms()})
    heavy = [m.GetNumHeavyAtoms() for m in mols]
    heavy_range = (min(heavy), max(heavy))
    fps = morgan_fingerprints(data["smiles"].tolist())

    table = molecules[["case", "compound_id", "label", "name", "smiles"]].copy()
    for i, target in enumerate(GRAPH_TARGETS):
        table[f"{target}_pred"] = graph["mean"][:, i]
        table[f"{target}_spread"] = graph["spread"][:, i]
    table["light"] = [LIGHTS[k] for k in lights(graph["spread"], limits)]
    nn_tc, nn_smiles, warnings = [], [], []
    for s, fp in zip(smiles, morgan_fingerprints(smiles)):
        tc = np.array(DataStructs.BulkTanimotoSimilarity(fp, fps))
        nn_tc.append(tc.max())
        nn_smiles.append(data["smiles"].iloc[int(tc.argmax())])
        warnings.append(element_warnings(Chem.MolFromSmiles(s), element_counts, heavy_range))
    table["warnings"] = warnings
    table["nn_tc"] = nn_tc
    table["nn_training_smiles"] = nn_smiles
    return table


def rounded(table):
    """Two decimals for kcal/mol, three for unitless values; counts untouched."""
    table = table.copy()
    energies = [c for c in table.columns
                if c.startswith(("mae", "green_max", "yellow_max"))
                or c.endswith(("_pred", "_spread"))]
    if "target" in table.columns:
        for target in table["target"].unique():
            rows = table["target"] == target
            table.loc[rows, energies] = table.loc[rows, energies].round(decimals(target))
    else:
        table[energies] = table[energies].round(2)
    unitless = [c for c in table.columns if c.startswith(("rho", "within", "fraction", "nn_tc"))]
    table[unitless] = table[unitless].round(3)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--external", type=Path, help="CSV of external molecules")
    parser.add_argument("--cache", type=Path, help="folder for the members' npz outputs")
    args = parser.parse_args()

    data = load_dataset()
    tables, limits = analyse(data, args.cache)
    if args.external is not None:
        tables["uncertainty_external.csv"] = external(pd.read_csv(args.external), data, limits,
                                                      args.cache)
    for file, table in tables.items():
        rounded(table).to_csv(RESULTS / file, index=False, lineterminator="\n")
        print(f"wrote {file} ({len(table)} rows)")


if __name__ == "__main__":
    main()
