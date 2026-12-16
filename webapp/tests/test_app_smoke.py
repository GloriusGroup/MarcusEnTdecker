"""Smoke test of webapp.app with the model stubbed out (no forward pass).

Needs the `webapp` group (fastapi) and the dev group (httpx); skips otherwise.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi", reason="needs the webapp group: uv sync --group webapp")
pytest.importorskip("httpx", reason="fastapi.testclient is built on httpx")

# `client` and `stub` fixtures: conftest.py.


def test_index_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "EnTdecker" in response.text


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_photocatalyst_api_answers(client):
    """The packaged photocatalyst table, served without the model."""
    response = client.get("/api/photocatalysts")
    assert response.status_code == 200

    photocatalysts = response.json()["photocatalysts"]
    assert photocatalysts, "the packaged photocatalysts.csv came back empty"
    first = photocatalysts[0]
    assert {"id", "name", "E_T", "lambda_S0_T1", "lambda_T1_S0"} <= set(first)
    assert isinstance(first["E_T"], float)
    assert not any("lamda" in key for key in first), "the old lambda names are back"


def test_the_library_is_the_screened_photocatalysts_and_the_organic_ones(client):
    """PC1-PC27 (screened), then OPC1-OPC8."""
    ids = [pc["id"] for pc in client.get("/api/photocatalysts").json()["photocatalysts"]]
    assert ids == [f"PC{n}" for n in range(1, 28)] + [f"OPC{n}" for n in range(1, 9)]


def test_only_the_screened_photocatalysts_carry_potentials(client):
    """Excited-state potentials for PC<n> only; SMILES for OPC<n> only."""
    for pc in client.get("/api/photocatalysts").json()["photocatalysts"]:
        values = (pc["E_PCplus_PCstar"], pc["E_PCstar_PCminus"])
        if pc["id"].startswith("OPC"):
            assert values == (None, None), pc["id"]
            assert pc["smiles"], f"{pc['id']} has no SMILES to draw it from"
        else:
            assert all(isinstance(v, float) for v in values), pc["id"]
            assert pc["E_PCplus_PCstar"] < pc["E_PCstar_PCminus"], pc["id"]
            assert pc["smiles"] == "", f"{pc['id']}: the metal complexes carry no SMILES"


def test_every_photocatalyst_is_drawn_or_named(client):
    """<id>.png if present, else SVG from the SMILES, else 404 (never 500)."""
    import importlib.resources as ir

    drawings = ir.files("webapp.data").joinpath("pc_structures")
    for pc in client.get("/api/photocatalysts").json()["photocatalysts"]:
        response = client.post("/api/structure", json={"smiles": pc["smiles"], "name": pc["id"]})
        if drawings.joinpath(f"{pc['id']}.png").is_file():
            assert response.headers["content-type"] == "image/png", pc["id"]
        elif pc["smiles"]:
            assert response.headers["content-type"].startswith("image/svg"), pc["id"]
        else:
            assert response.status_code == 404, pc["id"]


def test_the_structure_name_is_an_id_not_a_path(client):
    response = client.post("/api/structure", json={"smiles": "", "name": "../photocatalysts"})
    assert response.status_code == 404


PAIR = {"pc_adiabatic_E_T": 65.7, "pc_lambda_S0_T1": 10.3, "pc_lambda_T1_S0": 8.3,
        "quencher_E_T": 58.0, "quencher_lambda_S0_T1": 9.0, "quencher_lambda_T1_S0": 7.0}


def test_marcus_pairs_the_lambdas_as_ml_energy_does(client):
    """lambda_forward = lambda_T1_S0(PC) + lambda_S0_T1(Q), as in entdecker.energy."""
    from entdecker.energy.marcus_ent import _compute_marcus_core

    expected = _compute_marcus_core(65.7, 10.3, 8.3, 58.0, 9.0, 7.0)
    result = client.post("/api/marcus/compute", json=PAIR).json()
    assert result["dG_activation"] == pytest.approx(expected[1])
    swapped = {**PAIR, "pc_lambda_S0_T1": 8.3, "pc_lambda_T1_S0": 10.3}
    assert client.post("/api/marcus/compute", json=swapped).json()["dG_activation"] != (
        pytest.approx(expected[1]))


def test_marcus_refuses_the_old_lambda_names(client):
    old = {"pc_adiabatic_E_T": 65.7, "pc_lambda_S_T": 10.3, "pc_lambda_T_S": 8.3,
           "quencher_E_T": 58.0, "quencher_lambda_S_T": 9.0, "quencher_lambda_T_S": 7.0}
    assert client.post("/api/marcus/compute", json=old).status_code == 422


def test_marcus_gives_the_driving_force_and_the_barriers_only(client):
    """No lifetime input; no threshold or verdict output."""
    result = client.post("/api/marcus/compute", json=PAIR).json()
    assert set(result) == {"dG", "dG_activation", "dG_activation_backEnT", "symmetric_fallback"}
    assert result["dG"] < 0 and result["dG_activation"] > 0
    assert client.post("/api/marcus/compute",
                       json={**PAIR, "pc_tau0_ns": 2000.0}).status_code == 422


def test_marcus_flags_the_symmetric_fallback(client):
    """lambda_forward = 2, lambda_reverse = 20, dG = +10: the parabolas do not cross."""
    crossing = {**PAIR, "quencher_lambda_T1_S0": 5.0}
    assert client.post("/api/marcus/compute", json=crossing).json()["symmetric_fallback"] is False

    no_crossing = {"pc_adiabatic_E_T": 50.0, "pc_lambda_S0_T1": 10.0, "pc_lambda_T1_S0": 1.0,
                   "quencher_E_T": 60.0, "quencher_lambda_S0_T1": 1.0, "quencher_lambda_T1_S0": 10.0}
    result = client.post("/api/marcus/compute", json=no_crossing).json()
    assert result["symmetric_fallback"] is True
    plot = client.post("/api/marcus/plot", json=no_crossing)
    assert plot.headers["X-Symmetric-Approx"] == "true"


def test_one_unencodable_molecule_does_not_fail_the_batch(client, monkeypatch):
    """Ge is outside the vocabulary: an entry in `errors`, the rest predicted, 200."""
    import sys

    import pandas as pd

    seen = []

    def fake_predict(smiles_list, nearest=False):
        seen.extend(smiles_list)
        return pd.DataFrame({"smiles": list(smiles_list),
                             "triplet_energy_adiabatic": [60.0] * len(smiles_list)})

    monkeypatch.setattr(sys.modules["webapp.app"], "predict", fake_predict)
    response = client.post("/api/predict", json={"smiles": ["CCO", "C[Ge](C)(C)C", "c1ccccc1"]})
    assert response.status_code == 200
    body = response.json()
    assert [r["smiles"] for r in body["results"]] == ["CCO", "c1ccccc1"]
    assert seen == ["CCO", "c1ccccc1"]
    assert body["errors"] == [{"smiles": "C[Ge](C)(C)C",
                               "error": "contains an element outside the model's vocabulary: Ge"}]

    only_bad = client.post("/api/predict", json={"smiles": ["C[Ge](C)(C)C"]})
    assert only_bad.status_code == 200
    assert only_bad.json()["results"] == [] and len(only_bad.json()["errors"]) == 1


def test_the_flag_limits_come_from_the_thresholds_file(client):
    from entdecker.reliability import thresholds

    limits = client.get("/api/reliability").json()["thresholds"]
    expected = thresholds()
    assert [t["target"] for t in limits] == list(expected["target"])
    assert [t["green_max"] for t in limits] == list(expected["green_max"])
    assert [t["yellow_max"] for t in limits] == list(expected["yellow_max"])


def test_the_tc_limit_comes_from_its_file(client):
    from entdecker.reliability import tc_limit

    assert client.get("/api/reliability").json()["tc_limit"] == tc_limit()


def test_the_warning_limits_come_from_the_code_and_the_training_set(client):
    from entdecker.reliability import RARE_ELEMENT, training_set

    body = client.get("/api/reliability").json()
    assert body["rare_element"] == RARE_ELEMENT
    assert body["heavy_atoms"] == list(training_set().heavy_range)


def test_predictions_carry_the_reliability_columns(client, monkeypatch):
    """The ensemble table is passed through: sigma_ale, sigma_epi, flags, warnings, neighbour."""
    import sys

    import pandas as pd

    row = {"smiles": "C=C", "triplet_energy_adiabatic": 63.4,
           "triplet_energy_adiabatic_sigma_ale": 7.3, "triplet_energy_adiabatic_sigma_epi": 2.3,
           "triplet_energy_adiabatic_flag": "yellow", "flag": "yellow",
           "warnings": "2 heavy atoms", "nearest_smiles": "C=CC=C", "nearest_tanimoto": 0.17}
    asked = []

    def fake_predict(smiles_list, nearest=False):
        asked.append(nearest)
        return pd.DataFrame([row])

    monkeypatch.setattr(sys.modules["webapp.app"], "predict", fake_predict)
    result, = client.post("/api/predict", json={"smiles": ["C=C"]}).json()["results"]
    assert result == row
    assert asked == [True], "the page toggles the nearest molecule without a new request"


def test_the_page_explains_the_flags_without_sigma_pred(client):
    page = client.get("/").text
    assert "Uncertainty and reliability flags" in page
    assert "#5A9E78" in page and "#D9A43A" in page and "#B8473A" in page
    assert "σpred" not in page and "sigma_pred" not in page
    assert "no close training analogue" in page


def test_the_reliability_box_is_toggled_off_by_default(client):
    """Two toggles, unticked; the explanation at the bottom, a link to it at the top."""
    page = client.get("/").text
    for toggle in ("toggle-warnings", "toggle-nearest"):
        assert f'id="{toggle}"' in page and f'id="{toggle}" checked' not in page
    assert "Show warnings" in page and "Show closest training molecule" in page
    assert 'href="#about-reliability"' in page
    assert page.index('href="#about-reliability"') < page.index('id="publications"') < (
        page.index('id="about-reliability"'))
    assert ".rel-box-inner { display: none; }" in page
    assert "nearest-check" not in page


def test_the_model_was_never_called(client, stub):
    assert stub.calls == 0, "a route ran a forward pass -- the stub was bypassed"
