"""The `entdecker` command: assess, photocatalysts, download, info."""

import json

import pytest

from entdecker import cli

ACRYLATE = "C=CC(=O)OC"


def test_assess_one_photocatalyst(capsys):
    cli.main(["assess", ACRYLATE, "--photocatalyst", "PC1", "--tau0", "1000",
              "--format", "json"])
    row, = json.loads(capsys.readouterr().out)
    assert row["photocatalyst"] == "PC1" and row["quencher"] == ACRYLATE
    assert {"dG_kcal", "dG_barrier_kcal", "k_ent", "t_pc_kcal", "two_gate", "flag",
            "warnings"} <= set(row)


def test_assess_defaults_to_the_whole_library(capsys):
    cli.main(["assess", ACRYLATE, "--format", "csv", "--single"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "photocatalyst,quencher,dG_kcal,dG_barrier_kcal,k_ent"
    assert len(lines) == 1 + 35


def test_assess_names_an_unknown_photocatalyst():
    with pytest.raises(SystemExit) as exited:
        cli.main(["assess", ACRYLATE, "--photocatalyst", "PC99"])
    assert str(exited.value) == "entdecker: no photocatalyst PC99 in the library"


def test_photocatalysts_lists_the_library(capsys):
    cli.main(["photocatalysts", "--format", "csv"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("id,name,smiles,E_T,lambda_S0_T1,lambda_T1_S0")
    assert len(lines) == 1 + 35


def test_download_reports_the_files(capsys, monkeypatch, tmp_path):
    from entdecker import weights

    monkeypatch.setenv("ENTDECKER_MODEL_DIR", str(tmp_path))
    (tmp_path / weights.MODEL_FINAL).write_bytes(b"x")
    cli.main(["download", "--single"])
    assert capsys.readouterr().out.split() == [weights.MODEL_FINAL,
                                               str(tmp_path / weights.MODEL_FINAL)]


def test_info_without_weights_names_the_cache(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("ENTDECKER_MODEL_DIR", str(tmp_path))
    cli.main(["info"])
    out = capsys.readouterr().out
    assert "cache" in out and out.count("(not downloaded)") == 5
