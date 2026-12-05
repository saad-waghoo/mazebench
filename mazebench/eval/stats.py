"""Summary statistics over seeds: mean, std and percentile-bootstrap 95% CI of the mean."""
from __future__ import annotations

import numpy as np

N_BOOT = 10_000


def bootstrap_ci(values, level: float = 0.95, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan)
    if len(x) == 1 or np.all(x == x[0]):
        return (float(x[0]), float(x[0]))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def summarize(values) -> dict:
    """mean, std (population, like the original report), 95% bootstrap CI, n, and n_missing."""
    raw = list(values)
    x = np.asarray([v for v in raw if v is not None and np.isfinite(v)], dtype=float)
    lo, hi = bootstrap_ci(x)
    return {"mean": float(x.mean()) if len(x) else np.nan, "std": float(x.std()) if len(x) else np.nan,
            "ci_low": lo, "ci_high": hi, "n": int(len(x)), "n_missing": len(raw) - int(len(x))}


def fmt_ci(s: dict, digits: int = 2) -> str:
    if s["n"] == 0:
        return "n/a"
    f = f"{{:.{digits}f}}"
    out = f"{f.format(s['mean'])} ± {f.format(s['std'])} [{f.format(s['ci_low'])}, {f.format(s['ci_high'])}]"
    if s.get("n_missing"):
        out += f" ({s['n_missing']} n/a)"
    return out
