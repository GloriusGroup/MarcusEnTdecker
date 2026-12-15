"""
Reliability of a prediction: traffic light from the ensemble spread, rule warnings and the
nearest training molecule.

    from entdecker.reliability import assess, lights, thresholds, tc_limit

Light per graph target: green <= p90, yellow <= p99, red above, of the spread of the
random_42 ensemble on its validation set (data/uncertainty_thresholds.csv, a copy of what
ml.analysis.uncertainty writes in the repository); a molecule's light is its worst target. Warnings: an element in no
training molecule, in fewer than 10, a heavy-atom count outside the training range, a Tanimoto
similarity to the nearest training molecule below the limit in
data/uncertainty_tc_limit.csv (p10 of the random_42 validation molecules to their
training set). Nearest training molecule: largest Tanimoto similarity, Morgan fingerprints
(radius 2, 2048 bits). Training set: data/training_smiles.csv, the SMILES of the training dataset in its order,
read on first use.
"""

from __future__ import annotations

import importlib.resources as ir
import threading
from collections import Counter
from pathlib import Path

import numpy as np

THRESHOLDS = Path(str(ir.files("entdecker.data").joinpath("uncertainty_thresholds.csv")))
TC_LIMIT = THRESHOLDS.parent / "uncertainty_tc_limit.csv"
TRAINING = Path(str(ir.files("entdecker.data").joinpath("training_smiles.csv")))

#: Thresholds file names of the graph targets, in model output order.
TARGETS = ("adiabatic_energy", "lambda_acceptor_singlet", "lambda_donor_triplet")
LIGHTS = ("green", "yellow", "red")
RARE_ELEMENT = 10
MORGAN_RADIUS = 2
MORGAN_BITS = 2048


def thresholds(path=THRESHOLDS):
    """Green and yellow limits per graph target, in model output order."""
    import pandas as pd

    table = pd.read_csv(path).set_index("target")
    return table.loc[list(TARGETS)].reset_index()


def target_lights(spread, limits):
    """0 green, 1 yellow, 2 red per molecule and graph target."""
    green = limits["green_max"].to_numpy()
    yellow = limits["yellow_max"].to_numpy()
    return (spread > green).astype(int) + (spread > yellow).astype(int)


def tc_limit(path=TC_LIMIT):
    """Tanimoto similarity below which a molecule has no close training analogue."""
    import pandas as pd

    return float(pd.read_csv(path)["tc_limit"].iloc[0])


def analogue_warning(tc, limit):
    """Warning for a nearest-neighbour similarity below the limit, else ''."""
    return f"no close training analogue (Tc = {tc:.3f} < {limit:.3f})" if tc < limit else ""


def joined(*warnings):
    return "; ".join(w for w in warnings if w)


def lights(spread, limits):
    """0 green, 1 yellow, 2 red per molecule: the worst graph target."""
    return target_lights(spread, limits).max(axis=1)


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


def fingerprints(mols):
    """Morgan bit vectors (radius 2, 2048 bits) of RDKit molecules."""
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS,
                                                          fpSize=MORGAN_BITS)
    return [generator.GetFingerprint(mol) for mol in mols]


class TrainingSet:
    """Fingerprints, element counts and heavy-atom range of the training molecules."""

    def __init__(self, smiles):
        from rdkit import Chem

        self.smiles = list(smiles)
        mols = [Chem.MolFromSmiles(s) for s in self.smiles]
        self.fingerprints = fingerprints(mols)
        self.element_counts = Counter(e for m in mols for e in {a.GetSymbol()
                                                                 for a in m.GetAtoms()})
        heavy = [m.GetNumHeavyAtoms() for m in mols]
        self.heavy_range = (min(heavy), max(heavy))

    def nearest(self, mol):
        """Nearest training SMILES and its Tanimoto similarity."""
        from rdkit import DataStructs

        tc = np.array(DataStructs.BulkTanimotoSimilarity(fingerprints([mol])[0],
                                                         self.fingerprints))
        best = int(tc.argmax())
        return self.smiles[best], float(tc[best])

    def warnings(self, mol):
        return element_warnings(mol, self.element_counts, self.heavy_range)


_training: TrainingSet | None = None
_lock = threading.Lock()


def training_set() -> TrainingSet:
    """The training set, loaded once."""
    global _training
    with _lock:
        if _training is None:
            import pandas as pd

            _training = TrainingSet(pd.read_csv(TRAINING, usecols=["smiles"])["smiles"])
    return _training


def assess(smiles, limit=None):
    """Warnings ('' when none) and (nearest training SMILES, Tanimoto similarity) per SMILES."""
    from rdkit import Chem

    training = training_set()
    limit = tc_limit() if limit is None else limit
    warnings, neighbours = [], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        neighbour = training.nearest(mol)
        warnings.append(joined(training.warnings(mol), analogue_warning(neighbour[1], limit)))
        neighbours.append(neighbour)
    return warnings, neighbours


def rule_warnings(smiles):
    """Warnings per SMILES, '' when none."""
    return assess(smiles)[0]


def nearest(smiles):
    """(nearest training SMILES, Tanimoto similarity) per SMILES."""
    from rdkit import Chem

    training = training_set()
    return [training.nearest(Chem.MolFromSmiles(s)) for s in smiles]
