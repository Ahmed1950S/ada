"""Chunk 6: walk-forward forecasts of every model at every horizon.

Usage (from the project root):
    python scripts/06_run_forecasts.py --dry-run            # synthetic target, safe at any time
    python scripts/06_run_forecasts.py                      # REAL run, main specification
    python scripts/06_run_forecasts.py --variant placebo    # robustness (see VARIANTS in config.py)

The real run needs the staff projections and a clean git state for src/ and
scripts/: what is pre-registered is what is committed.

--dry-run replaces the true decisions with artificial ones, so the code can be
tested without seeing any real out-of-sample result. The artificial decisions
depend on headline inflation only; a working pipeline must find that.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import dataset, meetings, models, walkforward  # noqa: E402


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def committed_state() -> str:
    dirty = git("status", "--porcelain", "--", "src", "scripts", "data/manual")
    if dirty:
        raise SystemExit("Refusing the real run: commit src/, scripts/ and data/manual/ first (pre-registration).\n" + dirty)
    return git("rev-parse", "HEAD")


def load(rate: str) -> pd.DataFrame:
    dates = ["decision_date", "rtd_vintage"] + [f"end_{h}" for h in C.HORIZONS]
    df = pd.read_csv(ROOT / "data/processed/meetings.csv", parse_dates=dates).set_index("decision_date")
    df = dataset.select_rate(df, rate)
    eur = ROOT / "data/private/euribor_signals.csv"
    if eur.exists():
        df = df.join(pd.read_csv(eur, parse_dates=["decision_date"]).set_index("decision_date"))
    return df


def synthetic(df: pd.DataFrame) -> pd.DataFrame:
    """Artificial +-25bp decisions driven by headline inflation plus noise."""
    rng = np.random.default_rng(C.SEED)
    z = (df["hicp_yoy"] - df["hicp_yoy"].mean()) / df["hicp_yoy"].std()
    s = 2.0 * z.to_numpy() + rng.standard_normal(len(df))
    lo, hi = np.quantile(s, [0.12, 0.88])
    change = pd.Series(np.where(s <= lo, -0.25, np.where(s > hi, 0.25, 0.0)), index=df.index)
    out = df.copy()
    t = meetings.add_targets(df, change, C.HORIZONS, df.index[-1])
    out[t.columns] = t
    out[C.PERSISTENCE] = meetings.persistence(df, change)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--variant", default="main", choices=list(C.VARIANTS))
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    v = C.VARIANTS[args.variant]
    k = v.get("k", C.N_CLASSES)
    rate = v.get("rate", C.TARGET_RATE)
    df = load(rate)
    names = v.get("models", models.MODELS)
    if args.dry_run:
        sha = None
        for c in ("proj_hicp", "proj_gdp", "proj_hicp_above"):      # stand-ins when script 04 has not run
            if c not in df:
                df[c] = {"proj_hicp": 0.5 * df["hicp_yoy"] + 1.0, "proj_gdp": df["gdp_yoy"],
                         "proj_hicp_above": (0.5 * df["hicp_yoy"] - 1.0).clip(lower=0)}[c]
        df = synthetic(df)
    else:
        if "proj_hicp" not in df:
            raise SystemExit("No staff projections: run scripts/04 and scripts/05 first.")
        sha = committed_state()
    if "eur_next" not in df:
        names = [n for n in names if n not in ("r6b_euribor", "r6d_euribor_level")]
    features = [f for f in C.FEATURES if f not in v.get("drop", [])]

    t0 = time.time()
    jobs = [(n, h) for h in C.HORIZONS for n in names]
    jobs.sort(key=lambda j: not j[0].startswith("ml_"))           # slow ones first
    parts = Parallel(n_jobs=args.jobs)(
        delayed(walkforward.run_one)(df, n, h, k, features, v.get("placebo", False)) for n, h in jobs)
    out = pd.concat([p for p in parts if len(p)], ignore_index=True)
    out = out.sort_values(["horizon", "model", "decision_date"])

    folder = ROOT / "results" / ("dry_run" if args.dry_run else "forecasts")
    folder.mkdir(parents=True, exist_ok=True)
    out.to_csv(folder / f"{args.variant}.csv", index=False, float_format="%.6f")
    info = {"variant": args.variant, "dry_run": args.dry_run, "commit": sha, "classes": k, "target_rate": rate,
            "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - t0),
            "data_sha256": hashlib.sha256((ROOT / "data/processed/meetings.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    (folder / f"{args.variant}.json").write_text(json.dumps(info, indent=2))
    print(f"{len(out)} forecasts in {info['seconds']}s -> {folder.relative_to(ROOT)}/{args.variant}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
