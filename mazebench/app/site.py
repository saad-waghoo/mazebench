"""Build the static web app: the same page, with Python running in the visitor's browser (Pyodide).

    mazebench site                # writes site/ ; serve it from any static host (Vercel, GitHub Pages, ...)

The folder holds the page (index.html, app.css, app.js), local.js + py-worker.js (which stand in for the
server), mazebench.zip (this package plus configs/, examples/ and results/tuning/best_params.yaml) and
the gymnasium wheels, which Pyodide does not ship. Pyodide itself loads from the jsDelivr CDN.
DQN and Double DQN are left out: PyTorch does not run in the browser.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

from ..experiments.common import ROOT

STATIC = Path(__file__).parent / "static"
MARKER = ".mazebench-site"            # only a folder carrying this marker is ever emptied
KEEP = {".vercel", ".gitignore"}      # what `vercel deploy` adds to the folder: kept across rebuilds
WHEELS = ("gymnasium", "farama-notifications")


def bundle(dest: Path) -> int:
    """mazebench.zip: the package's Python files, configs, examples and the tuned settings."""
    files = [p for p in (ROOT / "mazebench").rglob("*.py") if "__pycache__" not in p.parts]
    files += sorted((ROOT / "configs").glob("*.yaml")) + sorted((ROOT / "examples").glob("*.*"))
    tuned = ROOT / "results" / "tuning" / "best_params.yaml"
    files += [tuned] if tuned.exists() else []
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(ROOT).as_posix())
    return len(files)


def fetch_wheels(dest: Path) -> list[str]:
    """Download the pure-Python wheels of the installed gymnasium (and its notifier) from PyPI."""
    dest.mkdir(parents=True, exist_ok=True)
    pins = [f"{name}=={version(name)}" for name in WHEELS]
    subprocess.run([sys.executable, "-m", "pip", "download", "--quiet", "--no-deps", "--only-binary=:all:",
                    "--dest", str(dest), *pins], check=True)
    return sorted(p.name for p in dest.glob("*.whl"))


def build(out: Path) -> Path:
    out = Path(out).resolve()
    if out.exists():
        if not (out / MARKER).exists():
            raise SystemExit(f"{out} exists and was not made by `mazebench site`; choose another --out")
        for p in out.iterdir():          # rebuild, but keep a host's link to its project (vercel deploy writes .vercel/)
            if p.name not in KEEP:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("made by `mazebench site`; safe to delete\n")
    for name in ("app.css", "app.js", "local.js", "py-worker.js"):
        shutil.copy2(STATIC / name, out / name)
    n = bundle(out / "mazebench.zip")
    wheels = [f"wheels/{w}" for w in fetch_wheels(out / "wheels")]
    html = (STATIC / "index.html").read_text()
    for a, b in (('href="/static/app.css"', 'href="app.css"'), ('<a class="brand" href="/"', '<a class="brand" href="./"'),
                 ('<script src="/static/app.js"></script>',
                  f'<script>window.MB_WHEELS = {json.dumps(wheels)};</script>\n'
                  '<script src="local.js"></script>\n<script src="app.js"></script>')):
        if a not in html:
            raise RuntimeError(f"index.html changed: can't find {a!r}")
        html = html.replace(a, b)
    (out / "index.html").write_text(html)
    print(f"site: {out}  ({n} files in mazebench.zip, {len(wheels)} wheels)")
    return out
