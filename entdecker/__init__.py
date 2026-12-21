"""entdecker: triplet energy transfer from a SMILES string.

    import entdecker

    entdecker.predict(["C=CC(=O)OC"])            # E_T, lambda_S_T, lambda_T_S, flags
    entdecker.assess("C=CC(=O)OC", "PC1")        # driving force, barrier, k_EnT
    entdecker.screen(["C=CC(=O)OC"])             # against the photocatalyst library

Model weights: entdecker.weights (downloaded on first use).
"""

from entdecker.api import (TARGETS, assess, photocatalyst, photocatalysts, predict, properties,
                           screen)
from entdecker.rates import (MolecularProperties, RatePrediction, RatePredictor,
                             photocatalyst_properties)

__version__ = "1.0.1"

__all__ = [
    "TARGETS",
    "MolecularProperties",
    "RatePrediction",
    "RatePredictor",
    "assess",
    "photocatalyst",
    "photocatalyst_properties",
    "photocatalysts",
    "predict",
    "properties",
    "screen",
    "__version__",
]
