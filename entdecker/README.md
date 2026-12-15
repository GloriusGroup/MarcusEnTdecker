# entdecker

Triplet energy transfer (EnT) from a SMILES string. A graph neural network with a mixture
density head predicts, for any organic molecule,

- the adiabatic triplet energy *E*<sub>T</sub>,
- the reorganization energies *λ*<sub>S0-T1</sub> and *λ*<sub>T1-S0</sub>,
- the triplet spin populations,

each with an uncertainty. Marcus theory turns the properties of a photocatalyst and a
substrate (quencher) into the driving force, the activation barrier and the rate constant
of energy transfer. A library of 35 photocatalysts with DFT properties is included.

Web application: [entdecker.uni-muenster.de](https://entdecker.uni-muenster.de).
Source, training code and paper data: [GloriusGroup/MarcusEnTdecker](https://github.com/GloriusGroup/MarcusEnTdecker).

## Installation

```bash
pip install entdecker
```

Python ≥ 3.12. PyTorch is installed from PyPI. For a CPU-only build (smaller download
on Linux), install it first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install entdecker
```

### Model weights

The five trained models (about 70 MB each) are not part of the wheel. They are downloaded
on first use, checked against their SHA-256 and cached. To fetch them ahead of time:

```bash
entdecker download            # all five; --single for model_final.pt only
entdecker info                # where each file is found
```

| variable | effect |
|---|---|
| `ENTDECKER_MODEL_DIR` | directory holding `model_final.pt` and `model_seed{101,143,404,666}.pt`, used instead of the cache |
| `ENTDECKER_CACHE` | cache directory (default: the platform cache folder, `entdecker/`) |
| `ENTDECKER_WEIGHTS_URL` | base URL to download from (a mirror) |
| `ENTDECKER_OFFLINE=1` | never download |

## Quick start

```python
import entdecker

table = entdecker.predict(["C=CC(=O)OC", "c1ccc(cc1)/C=C/c1ccccc1", "O=C(c1ccccc1)c1ccccc1"])
table[["smiles", "E_T", "E_T_sigma", "lambda_S_T", "lambda_T_S", "flag", "warnings"]]

result = entdecker.assess("C=CC(=O)OC", "PC1")
result.dG_kcal, result.dG_barrier_kcal, result.k_ent

entdecker.screen(["C=CC(=O)OC"])          # against all 35 photocatalysts
```

Energies are in kcal/mol, rate constants in M<sup>-1</sup> s<sup>-1</sup>.

## Python API

| function | returns |
|---|---|
| `predict(smiles, ensemble=True, nearest=False)` | DataFrame, one row per SMILES |
| `properties(smiles, ensemble=True, nearest=False)` | list of `MolecularProperties` |
| `assess(quencher, photocatalyst, tau0_ns=None, ensemble=True)` | `RatePrediction` for one pair |
| `screen(quenchers, photocatalysts=None, tau0_ns=None, ensemble=True)` | DataFrame, one row per pair |
| `photocatalysts()` | the photocatalyst library as a DataFrame |
| `photocatalyst(pc, tau0_ns=None)` | one photocatalyst as `MolecularProperties` |

`smiles` is one SMILES or a list. Columns of `predict`:

| column | meaning |
|---|---|
| `E_T` | adiabatic triplet energy |
| `lambda_S_T` | *λ*<sub>S0-T1</sub>: S0 energy at the T1 geometry minus S0 energy |
| `lambda_T_S` | *λ*<sub>T1-S0</sub>: T1 energy at the S0 geometry minus T1 energy |
| `<target>_sigma` | total standard deviation |
| `<target>_sigma_ale`, `<target>_sigma_epi` | aleatoric and epistemic part (ensemble) |
| `<target>_flag`, `flag` | reliability flag per target and of the molecule (ensemble) |
| `warnings` | applicability warnings, empty when none (ensemble) |
| `spin` | spin population per heavy atom, in the atom order of the SMILES |
| `nearest_smiles`, `nearest_tanimoto` | most similar training molecule (`nearest=True`) |

A photocatalyst is a library id (`PC1`–`PC27`, `OPC1`–`OPC8`, DFT values), a SMILES
(predicted by the model; organic photocatalysts only) or a `MolecularProperties` with your
own values. Metal complexes cannot be encoded by the model and are passed as library ids or
as `MolecularProperties`:

```python
from entdecker import MolecularProperties

pc = MolecularProperties(smiles="my-Ir-complex", E_T=61.0, lambda_S_T=10.5, lambda_T_S=8.2)
entdecker.assess("C=CC(=O)OC", pc, tau0_ns=1100)
```

`RatePrediction` fields: `dG_kcal` (driving force), `dG_barrier_kcal` (Marcus barrier),
`k_ent` (rate constant), `k_eyring`, `uncertainty` (propagated *E*<sub>T</sub> uncertainty
of the predicted partners), and with `tau0_ns`: `t_pc_kcal` (the barrier at which *k*·*τ*<sub>0</sub>
reaches *K*<sub>SV,crit</sub> = 10 M<sup>-1</sup>) and `two_gate` (True when dG ≤ 0 and the
barrier ≤ t<sub>PC</sub>).

Lower-level modules: `entdecker.rates` (`RatePredictor`, `photocatalyst_properties` for
your own photocatalyst tables), `entdecker.ensemble`, `entdecker.reliability`,
`entdecker.energy` (Marcus, Eyring and two-gate expressions).

## Command line

```bash
entdecker predict "C=CC(=O)OC" "O=C(c1ccccc1)c1ccccc1"
entdecker predict --file substrates.smi --format csv --out predictions.csv
entdecker predict --nearest "C=CC(=O)OC"
entdecker assess "C=CC(=O)OC" --photocatalyst PC1 --tau0 1100
entdecker assess "C=CC(=O)OC"                     # all library photocatalysts
entdecker rate --quencher "C=CC(=O)OC" --photocatalysts my_pcs.csv --photocatalyst 1
entdecker photocatalysts
entdecker info
```

`--single` uses `model_final.pt` alone instead of the ensemble. `--format table|csv|json`.
`rate` reads your own photocatalyst table (.csv or .xlsx) with the columns `new_id`,
`E_T / kcal mol-1`, `lambda_S0_T1 / kcal mol-1`, `lambda_T1_S0 / kcal mol-1` and optionally
`tau0 / ns`.
`ent-ml` is an alias of `entdecker`.

## Reliability

Predictions come from an ensemble of five models trained on all data with different seeds.
`sigma_ale` is the mean predicted spread of the members, `sigma_epi` the spread of their
means.

| flag | meaning |
|---|---|
| green | `sigma_epi` within the 90th percentile of the validation molecules |
| yellow | between the 90th and the 99th percentile |
| red | above the 99th percentile: treat the value with caution |

The molecule's `flag` is its worst target. `warnings` lists:

- an element that occurs in no or in fewer than 10 training molecules,
- a heavy-atom count outside the range of the training set,
- no close training analogue: Tanimoto similarity (Morgan, radius 2, 2048 bits) to the
  nearest training molecule below the 10th percentile of the validation molecules.

Supported elements: H, B, C, N, O, F, Si, P, S, Cl, Se, Br, Sn, I. Other elements raise
`UnknownAtomError`.

## Citation

If you use this package, please cite:

Hölter, N.; Schlosser, L.; Hümpel, C.; Spierling, L.; Glorius, F. A Hybrid Machine Learning
and Marcus Theory Approach for Rationalizing and Predicting Triplet Energy Transfer.
*Manuscript in preparation* (DOI to follow).

Code, models and data: [doi:10.5281/zenodo.23505512](https://doi.org/10.5281/zenodo.23505512).

The model builds on EnTdecker: Schlosser, L.; Rana, D.; Pflüger, P.; Katzenburg, F.;
Glorius, F. *J. Am. Chem. Soc.* **2024**, *146*, 13266–13275.
[doi:10.1021/jacs.4c01352](https://doi.org/10.1021/jacs.4c01352).

## License

MIT, see `LICENSE`. The model code is adapted from
[pyrates](https://github.com/le-schlo/pyrates) by Leon Schlosser, MIT, see `LICENSE-pyrates`.
