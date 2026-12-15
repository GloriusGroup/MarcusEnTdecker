"""
Model checkpoints: lookup, download and cache.

Order per file:
    1. $ENTDECKER_MODEL_DIR/<file>           local copy, used as is
    2. ml/data/model_final.pt,               source checkout of the repository
       ml/results/full_seed<seed>/model.pt
    3. <cache>/<WEIGHTS_VERSION>/<file>      earlier download
    4. download from $ENTDECKER_WEIGHTS_URL or WEIGHTS_URL, sha256-checked, into the cache

Cache: $ENTDECKER_CACHE, else the platform cache directory (Windows %LOCALAPPDATA%,
macOS ~/Library/Caches, otherwise $XDG_CACHE_HOME or ~/.cache), subfolder entdecker.
ENTDECKER_OFFLINE=1 disables step 4.
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

WEIGHTS_VERSION = "1.0.0"

# PLACEHOLDER: release assets of v1.0.0, to be uploaded before the first PyPI release.
WEIGHTS_URL = ("https://github.com/GloriusGroup/MarcusEnTdecker/releases/download/"
               f"v{WEIGHTS_VERSION}/")

SEEDS = (101, 143, 404, 666)

#: Asset name -> sha256. model_final.pt is the seed-42 model, the others the ensemble seeds.
FILES = {
    "model_final.pt": "e9221403ddc116f0001e2f974c025ea79e262fcd2f7c70d45582aa5bdf827583",
    "model_seed101.pt": "6abcca8815040c70ae8f085a58dd6bb0113e5fed8dacbde745fa47435e9acfed",
    "model_seed143.pt": "9570a2164452633059ca64865ec6c7a1c260390b656aca61edf4d7cd12cb3f0f",
    "model_seed404.pt": "604993d030b2c3b5e15ae46f113d8f318893b167c4299db6d982f64dad205302",
    "model_seed666.pt": "cfa573c530f9848e4957f3161906099225238785573615b5367696f6f0044763",
}

MODEL_FINAL = "model_final.pt"
ENSEMBLE = (MODEL_FINAL, *(f"model_seed{seed}.pt" for seed in SEEDS))

_CHUNK = 1 << 20


def cache_dir() -> Path:
    """Download cache for this weights version."""
    root = os.environ.get("ENTDECKER_CACHE")
    if root:
        return Path(root) / WEIGHTS_VERSION
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "entdecker" / "Cache" / WEIGHTS_VERSION
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "entdecker" / WEIGHTS_VERSION
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "entdecker" / WEIGHTS_VERSION


def _checkout(name: str) -> Path | None:
    """The file in a source checkout of the repository, if entdecker runs from one."""
    root = Path(__file__).resolve().parents[1]
    if name == MODEL_FINAL:
        path = root / "ml/data/model_final.pt"
    else:
        path = root / f"ml/results/full_seed{name[len('model_seed'):-len('.pt')]}/model.pt"
    return path if path.is_file() else None


def locate(name: str) -> Path | None:
    """Path of a checkpoint already on disk, or None. Never downloads."""
    if name not in FILES:
        raise KeyError(f"unknown checkpoint {name}; known: {', '.join(FILES)}")
    local = os.environ.get("ENTDECKER_MODEL_DIR")
    if local:
        path = Path(local) / name
        return path if path.is_file() else None
    found = _checkout(name)
    if found is not None:
        return found
    cached = cache_dir() / name
    return cached if cached.is_file() else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, quiet: bool = False) -> Path:
    """Download one checkpoint into the cache and check its sha256."""
    url = os.environ.get("ENTDECKER_WEIGHTS_URL", WEIGHTS_URL).rstrip("/") + "/" + name
    target = cache_dir() / name
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, partial = tempfile.mkstemp(prefix=name + ".", suffix=".part", dir=target.parent)
    live = not quiet and sys.stderr.isatty()
    if not quiet:
        print(f"entdecker: downloading {url}", file=sys.stderr)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url) as response:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            for chunk in iter(lambda: response.read(_CHUNK), b""):
                out.write(chunk)
                done += len(chunk)
                if live:
                    size = f"/{total >> 20} MB" if total else " MB"
                    print(f"\r  {done >> 20}{size}", end="", file=sys.stderr)
        if live:
            print(file=sys.stderr)
        found = sha256(Path(partial))
        if found != FILES[name]:
            raise OSError(f"{name} from {url}: sha256 {found}, expected {FILES[name]}")
        os.replace(partial, target)
    except BaseException:
        Path(partial).unlink(missing_ok=True)
        raise
    return target


def path(name: str = MODEL_FINAL) -> Path:
    """Path of a checkpoint, downloaded on first use."""
    found = locate(name)
    if found is not None:
        return found
    local = os.environ.get("ENTDECKER_MODEL_DIR")
    if local:
        raise FileNotFoundError(f"{name} not in ENTDECKER_MODEL_DIR={local}")
    if os.environ.get("ENTDECKER_OFFLINE", "") not in ("", "0"):
        raise FileNotFoundError(f"{name} not in {cache_dir()} and ENTDECKER_OFFLINE is set; "
                                f"run `entdecker download` once with network access")
    try:
        return download(name)
    except OSError as exc:
        raise OSError(f"could not download {name}: {exc}. Download the files listed in "
                      f"entdecker.weights.FILES by hand and set ENTDECKER_MODEL_DIR") from exc


def ensemble_paths() -> list[Path]:
    """model_final.pt and the four seed models, downloaded on first use."""
    return [path(name) for name in ENSEMBLE]
