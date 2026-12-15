"""ent-ml: the command line over `ml.predict`.

    ent-ml predict SMILES ...   triplet energy and both reorganization energies, from the
                                five-model ensemble (--single: model_final.pt alone)
    ent-ml rate --quencher ...  driving force, Marcus barrier and k_EnT for one pair, and
                                the two-gate verdict when the photocatalyst's tau0 is known
    ent-ml info                 model_final.pt, the ensemble members and the element
                                vocabulary

Predictions from the five full-data models (ml.ensemble): mean, sigma_ale, sigma_epi and
flag per target, then the molecule's flag and warnings; `--nearest` adds the nearest
training molecule. `--single`: ml/data/model_final.pt alone, sigma_ale only.

Reads SMILES (arguments or file) and a photocatalyst table (path). Writes a table, CSV or
JSON to stdout or `--out`.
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

from ml.predict import RatePredictor, photocatalyst_properties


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


def _info(args) -> None:
    import importlib.resources as ir

    import torch
    from rdkit.Chem import GetPeriodicTable

    from ml.utils.graph_construction import ATOM_FEATURES

    path = Path(str(ir.files("ml.data").joinpath("model_final.pt")))
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    elements = GetPeriodicTable()

    from ml.ensemble import default_checkpoints

    print(f"checkpoint  {path}")
    for key, label in (("hyperparameters", "hyperparams"), ("split", "split"),
                       ("seed", "seed"), ("epoch", "epoch"), ("val_loss", "val loss")):
        value = checkpoint.get(key)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue  # full-data model: no val loss
        print(f"{label:<11} {value}")
    for member in default_checkpoints():
        print(f"ensemble    {member}" + ("" if member.is_file() else "  (missing)"))
    print("elements    " + " ".join(elements.GetElementSymbol(z)
                                    for z in ATOM_FEATURES["atomic_num"]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ent-ml", description=__doc__.splitlines()[0])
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

    info = commands.add_parser("info", help="model_final.pt, the ensemble members and the "
                                            "element vocabulary")
    info.set_defaults(run=_info)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except KeyError as exc:
        sys.exit(f"ent-ml: {exc.args[0]}")
    except (OSError, ValueError) as exc:
        sys.exit(f"ent-ml: {exc}")


if __name__ == "__main__":
    main()
