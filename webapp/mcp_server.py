"""MCP server of the web app (streamable HTTP at /mcp), two tools on the entdecker API."""

import json
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

import entdecker

MAX_SMILES = 50

mcp = MCPServer(
    "EnTdecker",
    website_url="https://entdecker.uni-muenster.de",
    instructions=(
        "EnTdecker predicts triplet energy transfer (EnT) from a photocatalyst to an organic "
        "quencher. A graph neural network ensemble gives the quencher's triplet energy E_T and "
        "reorganization energies (kcal/mol) with uncertainties and a reliability flag. A Marcus "
        "model turns these into the EnT barrier and rate constant against a library of 35 "
        "photocatalysts (DFT values). The barrier, not the driving force, decides feasibility. "
        "Use entdecker_predict_triplet_properties for properties and "
        "entdecker_screen_photocatalysts to rank photocatalysts for one quencher. "
        "Web app: https://entdecker.uni-muenster.de"
    ),
)

_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                             open_world_hint=False)


def _rows(call) -> list[dict]:
    """The DataFrame of `call()` as JSON objects (NaN as null), invalid input as a tool error."""
    try:
        frame = call()
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return json.loads(frame.to_json(orient="records"))


def _round(value, digits: int = 2):
    return round(value, digits) if isinstance(value, float) else value


@mcp.tool(name="entdecker_predict_triplet_properties", title="Predict triplet properties",
          annotations=_READ_ONLY)
def predict_triplet_properties(smiles: list[str]) -> list[dict]:
    """Predict triplet properties of organic quenchers (EnT acceptors), one row per SMILES.

    Input: at most 50 SMILES, each a single closed-shell organic molecule (no salts,
    mixtures or metal complexes). Output in kcal/mol from an ensemble of five graph neural
    networks: E_T (triplet energy), lambda_S_T (reorganization energy on the S0 surface, S0
    at the T1 geometry) and lambda_T_S (on the T1 surface, T1 at the S0 geometry). Per
    target: <target>_sigma (total SD), _sigma_ale (aleatoric), _sigma_epi (epistemic, the
    ensemble spread) and _flag. flag: green, yellow or red, the worst target; red means an
    unusually large ensemble spread, so treat the values with caution. warnings: unseen or
    rare elements, size outside the training range, no close training analogue. spin: T1
    spin population per heavy atom, in the atom order of the SMILES.
    """
    if len(smiles) > MAX_SMILES:
        raise ToolError(f"at most {MAX_SMILES} SMILES per call, got {len(smiles)}")
    rows = _rows(lambda: entdecker.predict(smiles))
    for row in rows:
        row.update({key: _round(value) for key, value in row.items()})
        row["spin"] = [_round(value, 3) for value in row["spin"]]
    return rows


@mcp.tool(name="entdecker_screen_photocatalysts", title="Rank photocatalysts",
          annotations=_READ_ONLY)
def screen_photocatalysts(quencher: str) -> dict[str, Any]:
    """Rank all 35 library photocatalysts (metal complexes PC1-PC27, organic photocatalysts
    OPC1-OPC8) for triplet energy transfer to one quencher SMILES.

    The quencher is predicted as in entdecker_predict_triplet_properties (its flag and
    warnings are returned once), the photocatalysts are DFT values. Per photocatalyst: id,
    name, E_T_pc (kcal/mol), dG_kcal (driving force, negative = exergonic), dG_barrier_kcal
    (Marcus EnT barrier) and k_ent (rate constant in M^-1 s^-1 at 298 K, capped by
    diffusion in acetonitrile). Sorted by barrier, lowest (fastest) first. The barrier, not
    the driving force, decides feasibility. No feasibility verdict without the
    photocatalyst's excited-state lifetime.
    """
    rows = _rows(lambda: entdecker.screen(quencher).sort_values("dG_barrier_kcal"))
    library = {pc["id"]: pc for pc in _rows(entdecker.photocatalysts)}
    ranked = [{"id": r["photocatalyst"], "name": library[r["photocatalyst"]]["name"],
               "E_T_pc": _round(library[r["photocatalyst"]]["E_T"]),
               "dG_kcal": _round(r["dG_kcal"]), "dG_barrier_kcal": _round(r["dG_barrier_kcal"]),
               "k_ent": float(f"{r['k_ent']:.3g}")} for r in rows]
    return {"quencher": quencher, "flag": rows[0]["flag"], "warnings": rows[0]["warnings"],
            "photocatalysts": ranked}


# Host and origin checks: left to the deployment (ingress).
routes = mcp.streamable_http_app(
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
).routes
