"""Install the public AI Twin weights without mixing versions or replacing local training outputs."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .paths import output_root

TAG = "ai-twin-v3"
ARCHIVE = "graphic-ai-twin-v3.zip"
URL = f"https://github.com/terrorproforma/GraPHIC/releases/download/{TAG}/{ARCHIVE}"
SHA256 = "f06788093ccf15d53d98f1c159cdaf850f0592aa2efaff40883edc61dbe1d4af"
FT = "surrogate_s4a_clean_log10_ft"
SCRATCH = "surrogate_s4a_clean_log10_scratch"
FILES = tuple(
    f"{d}/{f}"
    for d in (FT, SCRATCH)
    for f in (
        "norm_stats.npz",
        "ufno-2d.pt",
        "transolver.pt",
        "stability_classifier.pt" if d == FT else "transolver-xl.pt",
    )
)


def model_root(repo: Path) -> Path:
    download = output_root(repo) / TAG
    return download if download.is_dir() else output_root(repo)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def download(repo: Path) -> Path:
    if not (repo / "surrogate-models/graphic_foundation_loader.py").is_file():
        raise ValueError(
            "Studio helpers are missing. Reinstall graphic-pic[studio] from PyPI or the repository root."
        )
    dest = output_root(repo) / TAG
    if dest.exists():
        record = dest / "checksums.json"
        if record.is_file():
            hashes = json.loads(record.read_text())
            if hashes.get("archive") == SHA256 and all(
                (dest / f).is_file() and digest(dest / f) == hashes.get(f) for f in FILES
            ):
                return dest
        raise ValueError(f"Existing files failed verification. Move {dest} aside and retry.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
        tmp = Path(directory)
        archive = tmp / ARCHIVE
        print(f"Downloading {ARCHIVE} from GitHub (~159 MiB)…", flush=True)
        with urllib.request.urlopen(URL, timeout=90) as response, archive.open("wb") as dst:
            shutil.copyfileobj(response, dst, 1024**2)
        if digest(archive) != SHA256:
            raise ValueError("Model archive SHA-256 mismatch. Nothing installed.")
        stage = tmp / "verified"
        with zipfile.ZipFile(archive) as bundle:
            if sorted(bundle.namelist()) != sorted(FILES):
                raise ValueError("Unexpected model archive contents")
            for name in FILES:
                path = stage / name
                path.parent.mkdir(exist_ok=True, parents=True)
                with bundle.open(name) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        hashes = {f: digest(stage / f) for f in FILES}
        (stage / "checksums.json").write_text(json.dumps({"archive": SHA256, **hashes}))
        stage.rename(dest)
    return dest
