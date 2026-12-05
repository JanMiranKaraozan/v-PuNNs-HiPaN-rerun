"""Collect hardware, software, git, and source notebook provenance metadata."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import importlib.metadata

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parents[1] / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_cmd(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unavailable"


def pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def main() -> None:
    notebooks = sorted(ROOT.glob("*.ipynb"))
    nb_hashes = {}
    for nb in notebooks:
        nb_hashes[nb.name] = {
            "bytes": nb.stat().st_size,
            "sha256": sha256_file(nb),
        }

    pkgs = [
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "nltk",
        "lightgbm",
        "matplotlib",
        "seaborn",
        "tabulate",
        "tqdm",
        "pypdf",
    ]
    pkg_versions = {p: pkg_version(p) for p in pkgs}

    provenance = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": {
            "head_commit": git_cmd("rev-parse", "HEAD"),
            "head_subject": git_cmd("log", "-1", "--pretty=%s"),
            "branch": git_cmd("rev-parse", "--abbrev-ref", "HEAD"),
            "remote_origin": git_cmd("config", "--get", "remote.origin.url"),
        },
        "system": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
            "python_version": sys.version,
        },
        "packages": pkg_versions,
        "source_notebooks": nb_hashes,
    }

    out_path = OUT_DIR / "environment_provenance.json"
    out_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    # Also write pinned requirements.txt
    req_lines = [
        f"{p}=={v}"
        for p, v in pkg_versions.items()
        if v != "not-installed" and p != "pypdf"
    ]
    (Path(__file__).resolve().parents[1] / "requirements.txt").write_text(
        "\n".join(req_lines) + "\n", encoding="utf-8"
    )

    print(f"Saved provenance to {out_path}")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
