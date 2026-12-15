"""entdecker: triplet energy transfer from a SMILES string.

    entdecker predict SMILES ...      triplet energy, both reorganization energies, their
                                      uncertainties and reliability flags
    entdecker assess SMILES           driving force, Marcus barrier and k_EnT against one or
                                      all library photocatalysts
    entdecker rate --quencher ...     the same for a photocatalyst from your own table
    entdecker photocatalysts          the photocatalyst library
    entdecker download                fetch the model weights
    entdecker info                    model files, checkpoint and element vocabulary

Predictions from the five full-data models (entdecker.ensemble): mean, sigma_ale, sigma_epi
and flag per target, then the molecule's flag and warnings; `--nearest` adds the nearest
training molecule. `--single`: model_final.pt alone, sigma_ale only. Output: a table, CSV
or JSON to stdout or `--out`. `ent-ml` is the same command.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import csv
import io
import json
import math
import sys
from pathlib import Path

from entdecker.rates import RatePredictor, photocatalyst_properties

PROG = "entdecker"


def _valid(smiles: list[str]) -> list[str]:
    """The SMILES unchanged; ValueError if any does not parse."""
    from rdkit import Chem

    unparsed = [s for s in smiles if Chem.MolFromSmiles(s) is None]
    if unparsed:
        raise ValueError(f"not a valid SMILES: {', '.join(unparsed)}")
    return smiles


def _quiet_model():
    """Redirect stdout (checkpoint loading output) to stderr."""
    return contextlib.redirect_stdout(sys.stderr)


def _cell(value) -> str:
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def _emit(rows: list[dict], fmt: str, out: str | None) -> None:
    if fmt == "json":
        text = json.dumps(rows, indent=2)
    elif fmt == "csv":
        buffer = io.StringIO()
        # LF line endings
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        text = buffer.getvalue().strip("\n")
    else:
        columns = list(rows[0])
        cells = [[_cell(row[c]) for c in columns] for row in rows]
        widths = [max(len(c), *(len(row[i]) for row in cells))
                  for i, c in enumerate(columns)]
        header = [c.ljust(w) for c, w in zip(columns, widths)]
        body = [[v.ljust(w) for v, w in zip(row, widths)] for row in cells]
        text = "\n".join("  ".join(line).rstrip() for line in [header, *body])

    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _predict(args) -> None:
    if args.file:
        lines = Path(args.file).read_text(encoding="utf-8").splitlines()
        smiles = [line.strip() for line in lines if line.strip()]
    else:
        smiles = args.smiles
    if not smiles:
        raise ValueError("no SMILES given; pass them as arguments or with --file")

    with _quiet_model():
        predicted = RatePredictor(ensemble=not args.single,
                                  nearest=args.nearest).properties(_valid(smiles))

    targets = ("E_T", "lambda_S_T", "lambda_T_S")
    rows = []
    for p in predicted:
        row = {"smiles": p.smiles}
        for t in targets:
            row[t] = getattr(p, t)
            if args.single:
                row[f"{t}_sigma_ale"] = getattr(p, f"{t}_uncertainty")
            else:
                row |= {f"{t}_sigma_ale": p.sigma_ale[t], f"{t}_sigma_epi": p.sigma_epi[t],
                        f"{t}_flag": p.target_flags[t]}
        if not args.single:
            row |= {"flag": p.flag, "warnings": p.warnings}
            if args.nearest:
                row |= {"nearest_smiles": p.nearest_smiles,
                        "nearest_tanimoto": p.nearest_tanimoto}
        rows.append(row)
    _emit(rows, args.format, args.out)


def _rate(args) -> None:
    quencher = _valid([args.quencher])[0]
    photocatalyst = photocatalyst_properties(args.photocatalysts, args.photocatalyst)
    if args.tau0 is not None:
        photocatalyst = dataclasses.replace(photocatalyst, tau0_ns=args.tau0)
    with _quiet_model():
        result = RatePredictor(ensemble=not args.single).predict(photocatalyst, quencher)
    row = {"photocatalyst": result.photocatalyst,
           "quencher": result.quencher,
           "dG_kcal": result.dG_kcal,
           "dG_barrier_kcal": result.dG_barrier_kcal,
           "k_ent": result.k_ent}
    if result.two_gate is not None:
        row |= {"t_pc_kcal": result.t_pc_kcal, "two_gate": result.two_gate}
    _emit([row], args.format, args.out)


def _assess(args) -> None:
    from entdecker import api
    from entdecker.library import photocatalysts

    quencher = _valid([args.quencher])[0]
    ids = [args.photocatalyst] if args.photocatalyst else list(photocatalysts()["id"])
    ensemble = not args.single
    with _quiet_model():
        q = RatePredictor(ensemble=ensemble).properties([quencher])[0]
        results = [api.assess(q, pc, tau0_ns=args.tau0, ensemble=ensemble) for pc in ids]
    rows = []
    for result in results:
        row = {"photocatalyst": result.photocatalyst, "quencher": result.quencher,
               "dG_kcal": result.dG_kcal, "dG_barrier_kcal": result.dG_barrier_kcal,
               "k_ent": result.k_ent}
        if result.two_gate is not None:
            row |= {"t_pc_kcal": result.t_pc_kcal, "two_gate": result.two_gate}
        if ensemble:
            row |= {"flag": q.flag, "warnings": q.warnings}
        rows.append(row)
    _emit(rows, args.format, args.out)


def _photocatalysts(args) -> None:
    from entdecker.library import photocatalysts

    table = photocatalysts()
    rows = [{k: ("" if v is None or (isinstance(v, float) and math.isnan(v)) else v)
             for k, v in row.items()} for row in table.to_dict("records")]
    _emit(rows, args.format, args.out)


def _download(args) -> None:
    from entdecker import weights

    names = [weights.MODEL_FINAL] if args.single else list(weights.ENSEMBLE)
    for name in names:
        print(f"{name}  {weights.path(name)}")


def _info(args) -> None:
    from rdkit.Chem import GetPeriodicTable

    from entdecker import weights
    from entdecker.utils.graph_construction import ATOM_FEATURES

    print(f"cache       {weights.cache_dir()}")
    path = weights.locate(weights.MODEL_FINAL)
    if path is not None:
        from entdecker.model.inference import load_checkpoint

        checkpoint = load_checkpoint(path, map_location="cpu")
        print(f"checkpoint  {weights.MODEL_FINAL}  {path}")
        for key, label in (("hyperparameters", "hyperparams"), ("split", "split"),
                           ("seed", "seed"), ("epoch", "epoch"), ("val_loss", "val loss")):
            value = checkpoint.get(key)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue  # full-data model: no val loss
            print(f"{label:<11} {value}")
    for name in weights.ENSEMBLE:
        found = weights.locate(name)
        print(f"ensemble    {name}  {found if found else '(not downloaded)'}")
    elements = GetPeriodicTable()
    print("elements    " + " ".join(elements.GetElementSymbol(z)
                                    for z in ATOM_FEATURES["atomic_num"]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--format", choices=("table", "csv", "json"), default="table")
    shared.add_argument("--out", metavar="PATH", help="write here instead of to stdout")
    shared.add_argument("--single", action="store_true",
                        help="model_final.pt alone instead of the ensemble")

    predict = commands.add_parser("predict", parents=[shared],
                                  help="properties of each structure, from the five-model "
                                       "ensemble (--single: model_final.pt alone)")
    predict.add_argument("smiles", nargs="*")
    predict.add_argument("--file", metavar="PATH",
                         help="read SMILES from this file, one per line")
    predict.add_argument("--nearest", action="store_true",
                         help="add the most similar training molecule and its Tanimoto "
                              "similarity (ensemble only)")
    predict.set_defaults(run=_predict)

    assess = commands.add_parser("assess", parents=[shared],
                                 help="driving force, barrier and k_EnT against library "
                                      "photocatalysts")
    assess.add_argument("quencher", metavar="SMILES")
    assess.add_argument("--photocatalyst", metavar="ID",
                        help="library id (PC1-PC27, OPC1-OPC8) or SMILES; default: all")
    assess.add_argument("--tau0", type=float, metavar="NS",
                        help="excited-state lifetime in ns, for the two-gate verdict")
    assess.set_defaults(run=_assess)

    rate = commands.add_parser("rate", parents=[shared],
                               help="rate constant for one photocatalyst-quencher pair, "
                                    "from the ensemble means (--single: model_final.pt)")
    rate.add_argument("--quencher", required=True, metavar="SMILES")
    rate.add_argument("--photocatalysts", required=True, metavar="PATH",
                      help="an .xlsx or .csv with one row per photocatalyst")
    rate.add_argument("--photocatalyst", metavar="ID",
                      help="new_id of the row to use; omit only if the table has one row")
    rate.add_argument("--tau0", type=float, metavar="NS",
                      help="excited-state lifetime of the photocatalyst in ns, for the "
                           "two-gate verdict; overrides a `tau0 / ns` column of the table")
    rate.set_defaults(run=_rate)

    library = commands.add_parser("photocatalysts", help="the photocatalyst library")
    library.add_argument("--format", choices=("table", "csv", "json"), default="table")
    library.add_argument("--out", metavar="PATH", help="write here instead of to stdout")
    library.set_defaults(run=_photocatalysts)

    download = commands.add_parser("download", help="fetch the model weights into the cache")
    download.add_argument("--single", action="store_true", help="model_final.pt only")
    download.set_defaults(run=_download)

    info = commands.add_parser("info", help="model files, checkpoint and element vocabulary")
    info.set_defaults(run=_info)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except KeyError as exc:
        sys.exit(f"{PROG}: {exc.args[0]}")
    except (OSError, ValueError) as exc:
        sys.exit(f"{PROG}: {exc}")


if __name__ == "__main__":
    main()
