"""
Public API, re-exported by the package.

    import entdecker

    entdecker.predict(["C=CC(=O)OC"])            # E_T, lambdas, uncertainties, flags
    entdecker.assess("C=CC(=O)OC", "PC1")        # driving force, barrier, k_EnT
    entdecker.screen(["C=CC(=O)OC"])             # every pair with the library
    entdecker.photocatalysts()                   # the photocatalyst library

Energies in kcal/mol. lambda_S_T: reorganization energy on the S0 surface (S0 at the T1
geometry minus S0, lambda_S0-T1). lambda_T_S: on the T1 surface (T1 at the S0 geometry
minus T1, lambda_T1-S0).
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import re
import threading
from typing import Iterable, Sequence

from entdecker.library import library_entry
from entdecker.library import photocatalysts as _library
from entdecker.rates import DEFAULT_TEMPERATURE_K, MolecularProperties, RatePrediction, RatePredictor

#: Targets, as named in MolecularProperties and the `predict` table.
TARGETS = ("E_T", "lambda_S_T", "lambda_T_S")

_LIBRARY_ID = re.compile(r"^O?PC\d+$", re.IGNORECASE)
_predictors: dict[tuple, RatePredictor] = {}
_lock = threading.Lock()


def _quiet():
    """Keep the checkpoint loading messages off stdout."""
    return contextlib.redirect_stdout(io.StringIO())


def _predictor(ensemble: bool, nearest: bool = False,
               temperature: float = DEFAULT_TEMPERATURE_K) -> RatePredictor:
    """One RatePredictor per setting, so properties are cached across calls."""
    key = (ensemble, nearest, temperature)
    with _lock:
        if key not in _predictors:
            _predictors[key] = RatePredictor(temperature=temperature, ensemble=ensemble,
                                             nearest=nearest)
        return _predictors[key]


def _as_list(smiles: str | Iterable[str]) -> list[str]:
    return [smiles] if isinstance(smiles, str) else list(smiles)


def _check(smiles: Sequence[str]) -> None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        bad = [s for s in smiles if Chem.MolFromSmiles(s) is None]
    finally:
        RDLogger.EnableLog("rdApp.*")
    if bad:
        raise ValueError(f"not a valid SMILES: {', '.join(bad)}")


def properties(smiles: str | Iterable[str], *, ensemble: bool = True,
               nearest: bool = False) -> list[MolecularProperties]:
    """Predicted properties per SMILES, as `MolecularProperties`."""
    smiles = _as_list(smiles)
    _check(smiles)
    with _quiet():
        return _predictor(ensemble, nearest).properties(smiles)


def predict(smiles: str | Iterable[str], *, ensemble: bool = True, nearest: bool = False):
    """Triplet energy, reorganization energies and spin populations per SMILES.

    A pandas DataFrame, one row per SMILES. Per target in TARGETS: the mean and
    `<target>_sigma` (total SD); with the ensemble also `_sigma_ale`, `_sigma_epi` and `_flag`
    (green, yellow, red), then `flag` (worst target) and `warnings`. `spin`: spin
    population per heavy atom, in the atom order of the SMILES. `nearest=True` adds
    `nearest_smiles` and `nearest_tanimoto`. `ensemble=False`: model_final.pt alone.
    """
    import pandas as pd

    rows = []
    for p in properties(smiles, ensemble=ensemble, nearest=nearest):
        row = {"smiles": p.smiles}
        for t in TARGETS:
            row[t] = getattr(p, t)
            row[f"{t}_sigma"] = getattr(p, f"{t}_uncertainty")
            if ensemble:
                row |= {f"{t}_sigma_ale": p.sigma_ale[t], f"{t}_sigma_epi": p.sigma_epi[t],
                        f"{t}_flag": p.target_flags[t]}
        row["spin"] = list(p.spin_density)
        if ensemble:
            row |= {"flag": p.flag, "warnings": p.warnings}
            if nearest:
                row |= {"nearest_smiles": p.nearest_smiles,
                        "nearest_tanimoto": p.nearest_tanimoto}
        rows.append(row)
    return pd.DataFrame(rows)


def photocatalysts():
    """The photocatalyst library (PC1-PC27, OPC1-OPC8; DFT values) as a DataFrame."""
    return _library()


def photocatalyst(pc: str | MolecularProperties, *, tau0_ns: float | None = None,
                  ensemble: bool = True) -> MolecularProperties:
    """A photocatalyst as `MolecularProperties`.

    `pc`: a library id (DFT values), a SMILES (predicted; organic photocatalysts only) or
    `MolecularProperties`. `tau0_ns`: excited-state lifetime in ns, for the two-gate verdict.
    """
    if isinstance(pc, MolecularProperties):
        found = pc
    else:
        found = library_entry(pc)
        if found is None:
            if _LIBRARY_ID.match(pc.strip()):
                raise KeyError(f"no photocatalyst {pc} in the library")
            found = properties(pc, ensemble=ensemble)[0]
    if tau0_ns is None:
        return found
    if not tau0_ns > 0:
        raise ValueError(f"tau0 must be positive, got {tau0_ns}")
    return dataclasses.replace(found, tau0_ns=float(tau0_ns))


_resolve_photocatalyst = photocatalyst


def assess(quencher: str | MolecularProperties, photocatalyst: str | MolecularProperties,
           *, tau0_ns: float | None = None, ensemble: bool = True,
           temperature: float = DEFAULT_TEMPERATURE_K) -> RatePrediction:
    """Driving force, Marcus barrier and k_EnT for one photocatalyst-quencher pair.

    `quencher`: a SMILES or `MolecularProperties`. `photocatalyst`: as for `photocatalyst()`.
    With `tau0_ns` also t_PC and the two-gate verdict.
    """
    pc = _resolve_photocatalyst(photocatalyst, tau0_ns=tau0_ns, ensemble=ensemble)
    if isinstance(quencher, str):
        quencher = properties(quencher, ensemble=ensemble)[0]
    with _quiet():
        return _predictor(ensemble, temperature=temperature).predict(pc, quencher)


def screen(quenchers: str | Iterable[str], photocatalysts: Iterable | None = None, *,
           tau0_ns: float | None = None, ensemble: bool = True):
    """Every quencher against every photocatalyst (default: the whole library).

    A pandas DataFrame, one row per pair: photocatalyst, quencher, dG_kcal,
    dG_barrier_kcal, k_ent; with `tau0_ns` t_pc_kcal and two_gate; with the ensemble the
    quencher's flag and warnings.
    """
    import pandas as pd

    quenchers = _as_list(quenchers)
    ids = list(_library()["id"]) if photocatalysts is None else list(photocatalysts)
    pcs = [photocatalyst(pc, tau0_ns=tau0_ns, ensemble=ensemble) for pc in ids]
    props = properties(quenchers, ensemble=ensemble)
    with _quiet():
        results = _predictor(ensemble).predict_many([(pc, q) for q in props for pc in pcs])
    rows = []
    for r in results:
        row = {"photocatalyst": r.photocatalyst, "quencher": r.quencher,
               "dG_kcal": r.dG_kcal, "dG_barrier_kcal": r.dG_barrier_kcal, "k_ent": r.k_ent}
        if r.two_gate is not None:
            row |= {"t_pc_kcal": r.t_pc_kcal, "two_gate": r.two_gate}
        if ensemble:
            row |= {"flag": r.quencher_properties.flag,
                    "warnings": r.quencher_properties.warnings}
        rows.append(row)
    return pd.DataFrame(rows)
