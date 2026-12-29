# webapp — EnTdecker

EnTdecker serves the model in a browser: for a drawn or pasted quencher, the predicted
triplet energy and reorganization energies (λS0-T1, the S0 surface at the T1 geometry,
and λT1-S0, the T1 surface at the S0 geometry) with uncertainties, the predicted
distributions and the spin-population map; for a photocatalyst of the library, the
driving force ΔG_EnT, the asymmetric Marcus barriers and the parabolas of the pair. No
lifetime input.

Predictions come from the ensemble of the five full-data models (`entdecker.ensemble`): per
target the mean, σale, σepi and a green, yellow or red flag from σepi; the molecule's flag
(worst target) and warnings (unseen or rare element, size outside the training range, no
close training analogue) and the nearest training molecule with its Tanimoto similarity.
The page shows warnings and nearest molecule in a box per molecule, each behind a toggle
(off by default). The Marcus analysis uses the
ensemble means. `GET /api/reliability` serves the flag limits of
`entdecker/data/uncertainty_thresholds.csv` and the Tanimoto limit of
`entdecker/data/uncertainty_tc_limit.csv`.

## The photocatalyst library

`entdecker/data/photocatalysts.csv`: the screened photocatalysts (PC<n>, new ids) and the organic
photocatalysts (OPC<n>). Generated, not edited by hand:

```
uv run webapp/scripts/build_photocatalysts.py
```

Sources (from the repository's `data/`): E_T, λS0-T1 and λT1-S0 from DFT; the
excited-state potentials E(PC⁺/PC*) and E(PC*/PC⁻) from DFT (V vs SCE), displayed only.
The organic photocatalysts have no potentials. `tests/test_photocatalyst_library.py`
checks the library table against `data/` and the app's driving force and barrier against
every benchmark pair.

Structures: `data/pc_structures/<id>.png` where present (no rerun needed); otherwise an
organic photocatalyst is drawn from its SMILES (from its DFT geometry) and a metal
complex is shown by name. The library generator is in `scripts/`.

λ names: the API uses `lambda_S0_T1`, `lambda_T1_S0`. `entdecker` keeps its own names: the
prediction keys `lamda_S_T` (S0 surface) and `lamda_T_S` (T1 surface) and the arguments
of `entdecker.energy.marcus_ent`, which pairs them into λforward = λT1-S0(PC) + λS0-T1(Q) and
λreverse = λS0-T1(PC) + λT1-S0(Q).

## Layout

This directory is the `webapp` package. It imports `entdecker` (`entdecker.ensemble`,
`entdecker.reliability`, `entdecker.energy`, `entdecker.library`); `entdecker` never imports
`webapp`.

```
app.py              the FastAPI application, served as `webapp.app:app`
mcp_server.py       the MCP server, mounted at /mcp
photocatalysts.py   the photocatalyst library (entdecker.library) with structure drawings
smiles_utils.py     SMILES validation and canonicalization
plots/              Marcus, mode-distribution and spin-population figures
templates/          index.html, the single page
static/ketcher/     the EPAM Ketcher structure editor, as built for the browser
data/               the structure drawings, by photocatalyst id
scripts/            build_photocatalysts.py, the generator of entdecker/data/photocatalysts.csv
tests/              a smoke test, the library against data/ and the benchmark, and the
                    dependency direction
```

Not part of the `entdecker` wheel. The `webapp` group of the root `pyproject.toml` adds
its dependencies.

## Running it locally

```
uv sync --group webapp
uv run uvicorn webapp.app:app --reload --port 5000
```

Without a browser: the `entdecker` Python API or the `entdecker` command.

## MCP server

`mcp_server.py` serves two tools at `/mcp` (streamable HTTP, stateless):
`entdecker_predict_triplet_properties` (at most 50 SMILES) and
`entdecker_screen_photocatalysts` (one quencher SMILES,
all library photocatalysts ranked by barrier). Connector URL: `https://entdecker.uni-muenster.de/mcp`.

The deployment (container image and cluster manifests) is not part of this repository.
