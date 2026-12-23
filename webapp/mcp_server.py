"""MCP server of the web app (streamable HTTP at /mcp), two tools on the entdecker API."""

import json

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings

import entdecker

mcp = MCPServer("EnTdecker")
MAX_SMILES = 50


def _rows(call) -> list[dict]:
    """The DataFrame of `call()` as JSON objects (NaN as null), invalid input as a tool error."""
    try:
        frame = call()
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return json.loads(frame.to_json(orient="records"))


@mcp.tool()
def predict_triplet_properties(smiles: list[str]) -> list[dict]:
    """Triplet energy E_T and reorganization energies lambda_S_T (S0 surface) and
    lambda_T_S (T1 surface) in kcal/mol, per SMILES, from the ensemble of five models:
    mean, uncertainties, reliability flag (green, yellow, red) and warnings.
    At most 50 SMILES per call."""
    if len(smiles) > MAX_SMILES:
        raise ToolError(f"at most {MAX_SMILES} SMILES per call, got {len(smiles)}")
    return _rows(lambda: entdecker.predict(smiles))


@mcp.tool()
def screen_photocatalysts(quencher: str) -> list[dict]:
    """Every photocatalyst of the library (PC1-PC27, OPC1-OPC8) for one quencher SMILES,
    ranked by the Marcus energy transfer barrier dG_barrier_kcal (lowest first). The
    barrier, not the driving force dG_kcal, decides feasibility. k_ent in M^-1 s^-1."""
    return _rows(lambda: entdecker.screen(quencher).sort_values("dG_barrier_kcal"))


# Host and origin checks: left to the deployment (ingress).
routes = mcp.streamable_http_app(
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
).routes
