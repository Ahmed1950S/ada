"""Pre-registered choices for the forecasting race (Part A).

COMMIT THIS FILE BEFORE THE FIRST REAL RUN of scripts/06_run_forecasts.py.
The script refuses to run on the true target while src/ or scripts/ has
uncommitted changes, and writes the commit SHA next to the forecasts.
Any later change is a new, dated commit that the paper has to mention.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

SEED = 20261227

# ---------------------------------------------------------------- sample ---
# Real-time vintages start on 3 Jan 2001, so no strictly real-time information
# set exists for the 1999-2000 meetings. They are left out.
SAMPLE_START = "2001-01-01"
FIRST_FORECAST = "2007-01-01"

# ---------------------------------------------------------------- target ---
# "dfr"        change in the deposit facility rate (the action plan)
# "operative"  MRO up to and including the 8 Oct 2008 decision, DFR afterwards
# "any"        DFR change if there was one, otherwise the MRO change
# They differ because the 8 Oct 2008 emergency cut moved the MRO by -50bp but
# left the DFR unchanged (the corridor was narrowed at the same time), and the
# MRO cuts of May 2009, May 2013 and Nov 2013 also left the DFR unchanged.
TARGET_RATE = "dfr"

HORIZONS = {"next": None, "3m": 3, "6m": 6, "12m": 12}  # calendar months

# Upper edges of the classes, in pp. A change x is in the first class with x <= edge.
EPS = 1e-9
CLASS_EDGES = {
    3: [-EPS, EPS],                     # cut / hold / hike
    5: [-0.375, -EPS, EPS, 0.375],      # <=-50, -25, 0, +25, >=+50 (10bp cuts go to -25)
}
CLASS_NAMES = {3: ["cut", "hold", "hike"], 5: ["<=-50", "-25", "0", "+25", ">=+50"]}
# Expected change of a class that never occurred in the training window.
CLASS_FALLBACK = {3: [-0.25, 0.0, 0.25], 5: [-0.50, -0.25, 0.0, 0.25, 0.50]}
N_CLASSES = 3

# -------------------------------------------------------------- features ---
TAYLOR = ["hicp_yoy", "d_unemp_12m", "dfr"]
PROJECTION = ["proj_hicp", "proj_gdp", "dfr"]
KINK_AT = 2.0                           # one kink, at the target; not searched over

FEATURES = [
    "hicp_yoy", "d_unemp_12m",                             # Taylor variables
    "proj_hicp", "proj_gdp",                               # last PUBLIC staff round
    "services_yoy", "neig_yoy", "energy_yoy", "wages_yoy", # core parts, energy, wages
    "gdp_yoy", "esi", "m3_yoy",
    "eurusd_3m", "brent_3m",                               # % change over 91 days
    "fed_rate", "fed_chg_3m",
    "slope", "ciss",                                       # AAA 10y-1y, systemic stress
    "dfr", "months_since_move", "last_move_sign",          # persistence
]
PERSISTENCE = ["months_since_move", "last_move_sign"]      # dropped in a robustness run

# ---------------------------------------------------------------- models ---
RETUNE_EVERY = 8          # hyperparameters: every 8 meetings; refit at EVERY meeting
CV_BLOCKS = 3             # expanding, purged validation blocks at the end of the window
CV_MIN_TRAIN = 0.4        # first validation block starts after 40% of the window
PROB_FLOOR = 0.005        # applied to every model alike, then renormalised

GRID_ENET = [{"lam": l, "alpha": a} for l in (0.003, 0.01, 0.03, 0.1, 0.3) for a in (0.5, 1.0)]
GRID_RF = [{"min_samples_leaf": m, "max_features": f} for m in (3, 8, 15) for f in ("sqrt", 0.5)]
GRID_GB = [{"max_depth": d, "n_estimators": n} for d in (2, 3) for n in (30, 80, 150)]
RF_TREES = 300
GB_FIXED = {"learning_rate": 0.05, "subsample": 0.7, "min_samples_leaf": 5}

# ----------------------------------------------------------------- tests ---
MCS_SIZE = 0.10
MCS_REPS = 5000
MCS_BLOCK = {"next": 8, "3m": 8, "6m": 8, "12m": 12}       # meetings
BENCHMARK = "r1_frequency"

# ------------------------------------------------------------- comparisons ---
# (label, model A, model B): Diebold-Mariano on RPS, negative = A better.
COMPARISONS = [
    ("1. ML vs textbook rules", ["ml_enet", "ml_rf", "ml_gb"], ["r2_classic_taylor", "r3_estimated_taylor"]),
    ("2. ML vs projections and one kink", ["ml_enet", "ml_rf", "ml_gb"], ["r4_projection_taylor", "r5_threshold_taylor"]),
    ("3. ML vs market", ["ml_enet", "ml_rf", "ml_gb"], ["r6_market"]),
]
SUBPERIODS = [("2007-09 crisis", 2007, 2009), ("2010-13 euro crisis", 2010, 2013), ("2014-21 lower bound", 2014, 2021),
              ("2022-23 hikes", 2022, 2023), ("2024-25 cuts", 2024, 2025), ("2026 hikes", 2026, 2026)]

# --------------------------------------------------------------- run list ---
ML = ["ml_enet", "ml_rf", "ml_gb"]
VARIANTS = {
    "main": {},
    "five_class": {"k": 5},
    "no_persistence": {"drop": PERSISTENCE, "models": ML},
    "placebo": {"placebo": True, "models": ML},
    "operative_rate": {"rate": "operative"},
    "any_rate": {"rate": "any"},
}

# ================= ADDED ON 23 DEC 2026, AFTER THE FIRST REAL RUN =================
# Nothing above this line was changed. See docs/decisions.md.
#
# Headline variant of the paper: the operative policy rate. It was a registered
# variant (commit c8c0888) but became the headline after the "main" run had been
# seen, so the paper reports both.
HEADLINE = "operative_rate"
# Corrected market benchmarks: post hoc, reported as such.
VARIANTS["posthoc_market"] = {"rate": "operative", "models": ["r6c_market_level", "r6d_euribor_level"]}

# Part C (reaction function): break dates from the action plan.
BREAKS = {"2008-10-08": "full allotment, crisis", "2014-06-05": "negative rates", "2021-07-08": "strategy review"}
C_RULE = ["projc_hicp", "projc_gdp", "dfr"]
BOOT_REPS = 499
BOOT_BLOCK = 12          # meetings
SHAP_GROUPS = {
    "projected inflation": ["projc_hicp"],
    "current headline and energy": ["hicp_yoy", "energy_yoy"],
    "core inflation and wages": ["services_yoy", "neig_yoy", "wages_yoy"],
    "activity and slack": ["projc_gdp", "gdp_yoy", "d_unemp_12m", "esi", "m3_yoy"],
    "Fed, markets, oil, euro": ["fed_rate", "fed_chg_3m", "slope", "ciss", "brent_3m", "eurusd_3m"],
    "level of the policy rate": ["dfr"],
    "own recent moves": ["months_since_move", "last_move_sign"],
}
