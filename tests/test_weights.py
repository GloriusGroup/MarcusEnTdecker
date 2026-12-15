"""entdecker.weights: lookup order, download, sha256 check and cache."""

import hashlib

import pytest

from entdecker import weights

NAME = "model_seed999.pt"
PAYLOAD = b"not a checkpoint, only bytes to download"


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    """A file:// mirror holding NAME, an empty cache and no other lookup."""
    served = tmp_path / "mirror"
    served.mkdir()
    (served / NAME).write_bytes(PAYLOAD)
    monkeypatch.setitem(weights.FILES, NAME, hashlib.sha256(PAYLOAD).hexdigest())
    monkeypatch.setenv("ENTDECKER_WEIGHTS_URL", served.as_uri())
    monkeypatch.setenv("ENTDECKER_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("ENTDECKER_MODEL_DIR", raising=False)
    monkeypatch.delenv("ENTDECKER_OFFLINE", raising=False)
    return tmp_path


def test_a_missing_file_is_downloaded_into_the_cache(mirror):
    assert weights.locate(NAME) is None
    path = weights.path(NAME)
    assert path == mirror / "cache" / weights.WEIGHTS_VERSION / NAME
    assert path.read_bytes() == PAYLOAD
    assert weights.locate(NAME) == path


def test_a_wrong_checksum_keeps_nothing(mirror, monkeypatch):
    monkeypatch.setitem(weights.FILES, NAME, "0" * 64)
    with pytest.raises(OSError, match="sha256"):
        weights.path(NAME)
    assert list((mirror / "cache" / weights.WEIGHTS_VERSION).iterdir()) == []


def test_offline_refuses_to_download(mirror, monkeypatch):
    monkeypatch.setenv("ENTDECKER_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="ENTDECKER_OFFLINE"):
        weights.path(NAME)


def test_the_model_directory_comes_first(mirror, monkeypatch):
    local = mirror / "local"
    local.mkdir()
    (local / NAME).write_bytes(b"local copy")
    monkeypatch.setenv("ENTDECKER_MODEL_DIR", str(local))
    assert weights.path(NAME) == local / NAME
    (local / NAME).unlink()
    with pytest.raises(FileNotFoundError, match="ENTDECKER_MODEL_DIR"):
        weights.path(NAME)


def test_an_unknown_name_is_refused():
    with pytest.raises(KeyError):
        weights.locate("model.pt")


def test_the_ensemble_is_model_final_and_four_seeds():
    assert weights.ENSEMBLE == ("model_final.pt", "model_seed101.pt", "model_seed143.pt",
                                "model_seed404.pt", "model_seed666.pt")
    assert set(weights.FILES) == set(weights.ENSEMBLE)
    assert all(len(h) == 64 for h in weights.FILES.values())
    assert weights.WEIGHTS_URL.startswith("https://")
