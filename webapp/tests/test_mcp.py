"""The MCP endpoint of the web app, served by uvicorn and called with the MCP client.

Needs the `webapp` group and the model weights; runs the ensemble.
"""

from __future__ import annotations

import asyncio
import csv
import socket
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the webapp group: uv sync --group webapp")
uvicorn = pytest.importorskip("uvicorn", reason="needs the webapp group: uv sync --group webapp")

REFERENCE = Path(__file__).resolve().parents[2] / "tests" / "reference_predictions.csv"
QUENCHER = "C=CC(=O)OC"
PREDICT = "entdecker_predict_triplet_properties"
SCREEN = "entdecker_screen_photocatalysts"


@pytest.fixture(scope="module")
def url():
    import sys

    sys.modules.pop("webapp.app", None)
    from webapp.app import app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 300
    while not server.started:
        assert time.time() < deadline, "uvicorn did not start"
        time.sleep(0.2)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=30)


def _call(url: str, name: str, arguments: dict):
    from mcp import Client

    async def run():
        async with Client(url) as client:
            tools = (await client.list_tools()).tools
            result = await client.call_tool(name, arguments)
            return tools, result

    tools, result = asyncio.run(run())
    assert {t.name for t in tools} == {PREDICT, SCREEN}
    assert all(t.annotations.read_only_hint for t in tools)
    assert not result.is_error, result.content
    return result.structured_content


def test_predict_matches_the_reference(url):
    with REFERENCE.open(newline="") as f:
        reference = next(r for r in csv.DictReader(f) if r["smiles"] == QUENCHER)
    [row] = _call(url, PREDICT, {"smiles": [QUENCHER]})["result"]
    for target in ("E_T", "lambda_S_T", "lambda_T_S"):
        assert row[target] == round(float(reference[target]), 2), target
    assert row["flag"] == reference["flag"]


def test_screen_ranks_every_photocatalyst_by_barrier(url):
    result = _call(url, SCREEN, {"quencher": QUENCHER})
    assert (result["quencher"], result["flag"]) == (QUENCHER, "green")
    rows = result["photocatalysts"]
    assert all(r["name"] for r in rows)
    ids = [r["id"] for r in rows]
    assert sorted(ids) == sorted([f"PC{n}" for n in range(1, 28)] + [f"OPC{n}" for n in range(1, 9)])
    barriers = [r["dG_barrier_kcal"] for r in rows]
    assert barriers == sorted(barriers)


def test_an_invalid_smiles_is_reported(url):
    from mcp import Client

    async def run():
        async with Client(url) as client:
            return await client.call_tool(PREDICT, {"smiles": ["not a smiles"]})

    result = asyncio.run(run())
    assert result.is_error
    assert "not a valid SMILES" in result.content[0].text


def test_more_than_50_smiles_are_refused(url):
    from mcp import Client

    async def run():
        async with Client(url) as client:
            return await client.call_tool(PREDICT, {"smiles": ["C"] * 51})

    result = asyncio.run(run())
    assert result.is_error
    assert "at most 50 SMILES" in result.content[0].text


def test_the_server_describes_itself(url):
    from mcp import Client

    async def run():
        async with Client(url) as client:
            return client.instructions

    instructions = asyncio.run(run())
    assert "triplet energy transfer" in instructions
