"""Build the static web app: the same page, with Python running in the visitor's browser (Pyodide).

    mazebench site                        # writes site/ ; serve it from any static host
    python3 -m mazebench.app.site [out]   # the same, with nothing installed (how Vercel builds it on push)

The folder holds the landing page (index.html, with the design kit in assets/), the app (app.html, app.css,
app.js), local.js + py-worker.js (which stand in for the server), mazebench.zip (this package plus configs/, examples/ and results/tuning/best_params.yaml) and
the gymnasium wheels from vendor/wheels/, which Pyodide does not ship. Pyodide itself loads from the
jsDelivr CDN. DQN and Double DQN are left out: PyTorch does not run in the browser.

This module uses only the standard library, so the build needs no install. To update the vendored wheels:
    pip download --no-deps --only-binary=:all: gymnasium==<version> farama-notifications==<version> -d vendor/wheels
"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).parent / "static"
VENDOR = ROOT / "vendor" / "wheels"
MARKER = ".mazebench-site"            # only a folder carrying this marker is ever emptied
KEEP = {".vercel", ".gitignore"}      # what `vercel deploy` adds to the folder: kept across rebuilds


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


def copy_wheels(dest: Path) -> list[str]:
    wheels = sorted(VENDOR.glob("*.whl"))
    if not wheels:
        raise SystemExit(f"no wheels in {VENDOR}; see the note at the top of {Path(__file__).name}")
    dest.mkdir(parents=True, exist_ok=True)
    for w in wheels:
        shutil.copy2(w, dest / w.name)
    return [w.name for w in wheels]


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
    for name in ("app.css", "app.js", "local.js", "py-worker.js", "favicon.svg", "share.jpg"):
        shutil.copy2(STATIC / name, out / name)
    shutil.copytree(STATIC / "assets", out / "assets")
    n = bundle(out / "mazebench.zip")
    wheels = [f"wheels/{w}" for w in copy_wheels(out / "wheels")]
    # the landing page: its links to the kit and the app become relative, so any static host serves it
    landing = (STATIC / "index.html").read_text()
    for a, b in (('"/static/', '"'), ('href="/app"', 'href="app.html"')):
        if a not in landing:
            raise RuntimeError(f"index.html changed: can't find {a!r}")
        landing = landing.replace(a, b)
    (out / "index.html").write_text(landing)
    html = (STATIC / "app.html").read_text()
    for a, b in (('href="/static/app.css"', 'href="app.css"'), ('<a class="brand" href="/app"', '<a class="brand" href="app.html"'),
                 ('<script src="/static/app.js"></script>',
                  f'<script>window.MB_WHEELS = {json.dumps(wheels)};</script>\n'
                  '<script src="local.js"></script>\n<script src="app.js"></script>')):
        if a not in html:
            raise RuntimeError(f"app.html changed: can't find {a!r}")
        html = html.replace(a, b)
    (out / "app.html").write_text(html)
    print(f"site: {out}  ({n} files in mazebench.zip, {len(wheels)} wheels)")
    return out


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "site"))
