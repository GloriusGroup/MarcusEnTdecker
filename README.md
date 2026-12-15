# MarcusEnTdecker

![Python](https://img.shields.io/badge/python-%E2%89%A53.12-blue?logo=python&logoColor=white)
![Paper](https://img.shields.io/badge/paper-link%20to%20follow-lightgrey)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23505512-blue?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.23505512)
[![ioChem-BD](https://img.shields.io/badge/ioChem--BD-DFT%20data-blue)](https://doi.org/10.19061/iochem-bd-6-716)
[![Web app](https://img.shields.io/badge/web%20app-EnTdecker-2ea44f)](https://entdecker.uni-muenster.de)

This repository accompanies our manuscript:

<p align="center">
Hölter, N.; Schlosser, L.; Hümpel, C.; Spierling, L.; Glorius, F.<br>
A Hybrid Machine Learning and Marcus Theory Approach for Rationalizing and Predicting Triplet Energy Transfer.<br>
Manuscript in preparation; publication link to follow.
</p>

It builds on the original EnTdecker platform:

<p align="center">
Schlosser, L.; Rana, D.; Pflüger, P.; Katzenburg, F.; Glorius, F.<br>
EnTdecker—A Machine Learning-Based Platform for Guiding Substrate Discovery in Energy Transfer Catalysis.<br>
<i>J. Am. Chem. Soc.</i> <b>2024</b>, <i>146</i> <b>(19)</b>, 13266–13275.
<a href="https://doi.org/10.1021/jacs.4c01352">DOI: 10.1021/jacs.4c01352</a>.
</p>

The ML framework in this repository predicts, from a SMILES string, the adiabatic triplet energy
<i>E</i><sub>T</sub>, the reorganization energies <i>λ</i><sub>S0-T1</sub> and <i>λ</i><sub>T1-S0</sub>, and the triplet spin populations of a
molecule. Each prediction comes with an uncertainty. Combined with Marcus theory, these
predictions give the driving force and the barrier of triplet energy transfer from a
photocatalyst.

## Installation

Requires Python ≥ 3.12. The `entdecker` package is the installable part of this repository:

```bash
pip install entdecker
```

It downloads the five trained models on first use; `entdecker/README.md` describes the
package, its Python API and command line.

From a checkout, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/GloriusGroup/MarcusEnTdecker.git
cd MarcusEnTdecker
uv sync                     # the entdecker package, editable; models from ml/results
uv sync --extra train       # plus training and analysis (ml/)
uv sync --extra webapp      # plus the web application
```

## Usage

Command line:

```bash
entdecker predict "C=Cc1ccccc1"                      # triplet and reorganization energies, uncertainties
entdecker predict --file smiles.txt --format csv --out predictions.csv
entdecker assess "C=Cc1ccccc1" --photocatalyst PC1   # driving force, barrier, rate constant
entdecker assess "C=Cc1ccccc1"                       # against all 35 photocatalysts
entdecker --help
```

Python:

```python
import entdecker

entdecker.predict(["C=Cc1ccccc1"])      # DataFrame: energies, uncertainties, flags, spin populations
result = entdecker.assess("C=Cc1ccccc1", "PC1")
result.dG_kcal, result.dG_barrier_kcal, result.k_ent
```

The photocatalyst properties (<i>E</i><sub>T</sub>, <i>λ</i>) come from DFT. `ml/README.md` describes the model and
its training.

## Web application

EnTdecker serves the model in the browser and computes the EnT barrier for any molecule
against the 35 photocatalysts of our library. It is hosted at
https://entdecker.uni-muenster.de. To run it locally:

```bash
uv sync --extra webapp
uv run uvicorn webapp.app:app --port 5000           # then open http://127.0.0.1:5000
```

## Reproducing the paper

The data-processing pipeline and benchmark analyses are in `data/` and `benchmark/`;
`data/README.md` and `benchmark/README.md` describe them.

The Zenodo archive includes the code, models, processed data and both raw-data folders:
`data/experimental_data_raw/` and `data/computational_data_raw/`. The GitHub checkout
excludes these raw folders; download them from the Zenodo deposit to run the full pipeline.

```bash
uv run reproduce.py              # all stages: data, benchmark, further_analysis, webapp
uv run reproduce.py benchmark    # one stage
```

After extracting the Zenodo archive, run the commands above from its repository folder.
The raw inputs are already in `data/`. In a GitHub checkout without the raw inputs,
`reproduce.py` skips extraction and rebuilds the remaining stages from the supplied tables.

Tests: `uv run --extra webapp --extra train --group dev pytest`.

## Publication

- Current manuscript: publication link to follow
- Data and archived code: [Zenodo](https://doi.org/10.5281/zenodo.23505512)
- DFT calculations: [ioChem-BD](https://doi.org/10.19061/iochem-bd-6-716)
- Web application: [EnTdecker](https://entdecker.uni-muenster.de)

If you use this code or data, please cite our manuscript and the original EnTdecker
publication listed above.

## Credits

The model code is [pyrates](https://github.com/le-schlo/pyrates) by Leon Schlosser, carried
here as the `entdecker` and `ml` packages; `ml/README.md` records its origin.

## License

Code: MIT (`LICENSE`). The pyrates model code: MIT (`LICENSE-pyrates`).
