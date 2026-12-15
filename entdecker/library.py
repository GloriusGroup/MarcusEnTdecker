"""The photocatalyst library: data/photocatalysts.csv.

One row per photocatalyst, screened (PC<n>) first, then organic photocatalysts (OPC<n>):

    id                  PC<n> or OPC<n>
    name                the compound
    smiles              organic photocatalysts only; the metal complexes have none
    E_T                 adiabatic triplet energy, DFT, kcal/mol
    lambda_S0_T1        reorganization energy on the S0 surface (at the T1 geometry), kcal/mol
    lambda_T1_S0        reorganization energy on the T1 surface (at the S0 geometry), kcal/mol
    E_PCplus_PCstar     E(PC+/PC*), DFT, V vs SCE; blank where not computed
    E_PCstar_PCminus    E(PC*/PC-), DFT, V vs SCE; blank where not computed
"""

from __future__ import annotations

import importlib.resources as ir
import math
from functools import lru_cache
from typing import Any, Dict, List, Optional

COLUMNS = ("id", "name", "smiles", "E_T", "lambda_S0_T1", "lambda_T1_S0",
           "E_PCplus_PCstar", "E_PCstar_PCminus")
TEXT = ("id", "name", "smiles")
REQUIRED = ("E_T", "lambda_S0_T1", "lambda_T1_S0")


@lru_cache(maxsize=1)
def load_photocatalysts_df():
    """The packaged photocatalysts.csv as a DataFrame (cached)."""
    import pandas as pd

    with ir.files("entdecker.data").joinpath("photocatalysts.csv").open("rb") as f:
        df = pd.read_csv(f, dtype={c: str for c in TEXT}, keep_default_na=False,
                         na_values={c: [""] for c in COLUMNS if c not in TEXT})
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"photocatalysts.csv has no column {', '.join(missing)}")
    if df["id"].duplicated().any():
        raise ValueError("photocatalysts.csv lists a photocatalyst twice")
    if df[list(REQUIRED)].isna().any().any():
        raise ValueError(f"photocatalysts.csv has a blank {', '.join(REQUIRED)}")
    return df


def photocatalysts():
    """The library as a DataFrame (a copy)."""
    return load_photocatalysts_df().copy()


def _record(row) -> Dict[str, Any]:
    """One row with str for the text columns and float or None for the numbers."""
    out: Dict[str, Any] = {}
    for column in COLUMNS:
        value = row[column]
        if column in TEXT:
            out[column] = str(value)
        else:
            out[column] = None if value is None or math.isnan(float(value)) else float(value)
    return out


def records() -> List[Dict[str, Any]]:
    """Every photocatalyst of the library as a dict, in table order."""
    return [_record(row) for _, row in load_photocatalysts_df().iterrows()]


def get_photocatalyst(pc_id: str) -> Optional[Dict[str, Any]]:
    """The photocatalyst with this id (e.g. "PC1", "OPC2") as a dict, or None."""
    df = load_photocatalysts_df()
    match = df[df["id"] == str(pc_id).strip().upper()]
    return None if match.empty else _record(match.iloc[0])


def library_entry(pc_id: str):
    """A library photocatalyst as `MolecularProperties` (source "dft"), or None."""
    from entdecker.rates import MolecularProperties

    pc = get_photocatalyst(pc_id)
    if pc is None:
        return None
    return MolecularProperties(smiles=pc["id"], E_T=pc["E_T"], lambda_S_T=pc["lambda_S0_T1"],
                               lambda_T_S=pc["lambda_T1_S0"], source="dft")
