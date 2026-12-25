"""Chunk 10: every figure of the paper, from saved results only.

Usage (from the project root):
    python scripts/10_figures.py          # -> figures/*.pdf and *.png

Needs the outputs of scripts 05, 06 (headline variant and posthoc_market),
07 (with --add posthoc_market --public), 09 and 12.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402

FIG, TAB, FOR = ROOT / "figures", ROOT / "results/tables", ROOT / "results/forecasts"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
# one colour per model, the same in every figure
STYLE = {"r6c_market_level": ("Market, corrected", BLUE), "ml_gb": ("Gradient boosting", ORANGE),
         "r5_threshold_taylor": ("Threshold Taylor rule", AQUA)}
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 1.8,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("figures/" + name)


def legend_top(fig, ax, n):
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=n)


def rate_history(m):
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    after = m["dfr"] + m["d_dfr"]
    ax.step(m.index, after, where="post", color=MUTED, lw=1.4)
    for sign, col, lab, mk in ((1, ORANGE, "Hike", "^"), (-1, BLUE, "Cut", "v")):
        k = np.sign(m["delta_next__operative"]) == sign
        ax.scatter(m.index[k], after[k], s=30, color=col, marker=mk, edgecolor="white", lw=0.7, zorder=3, label=lab)
    first = pd.Timestamp(C.FIRST_FORECAST)
    ax.axvline(first, color=MUTED, lw=1, ls=(0, (6, 4)))
    ax.text(first, ax.get_ylim()[1], " first forecast, 2007", color=MUTED, va="top", fontsize=8)
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_ylabel("Deposit facility rate (%)")
    ax.legend(loc="upper right", ncol=2)
    save(fig, "fig1_policy_rate")


def cumulative_gain():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharex=True)
    for ax, (h, title) in zip(axes, (("next", "Next meeting"), ("3m", "Over the next 3 months"))):
        L = pd.read_csv(TAB / f"{C.HEADLINE}_with_posthoc_market_public_rps_{h}.csv", index_col=0, parse_dates=True)
        for model, (lab, col) in STYLE.items():
            ax.plot((L[C.BENCHMARK] - L[model]).cumsum(), color=col, label=lab)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_title(title)
    axes[0].set_ylabel("Cumulative RPS gain over\nclass frequencies")
    legend_top(fig, axes[0], 3)
    fig.tight_layout()
    save(fig, "fig2_cumulative_gain")


def load_forecasts():
    return pd.concat([pd.read_csv(FOR / f"{v}.csv", parse_dates=["decision_date"]) for v in (C.HEADLINE, "posthoc_market")])


def reliability(f):
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.4), sharex=True, sharey=True)
    for ax, (model, (lab, col)) in zip(axes, STYLE.items()):
        g = f[(f["model"] == model) & (f["horizon"] == "next") & (f["y"] >= 0) & f["p1"].notna()]
        p, hit = 1 - g["p1"], (g["y"] != 1).astype(float)
        b = pd.qcut(p.rank(method="first"), 6, labels=False)
        x, y, n = p.groupby(b).mean(), hit.groupby(b).mean(), hit.groupby(b).size()
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls=(0, (6, 4)))
        ax.errorbar(x, y, yerr=1.645 * np.sqrt(y * (1 - y) / n), color=col, marker="o", ms=5, mec="white", mew=0.8, lw=1.4)
        ax.set(title=lab, xlim=(0, 1), ylim=(0, 1))
    axes[1].set_xlabel("Forecast probability of a move")
    axes[0].set_ylabel("Observed frequency")
    fig.tight_layout()
    save(fig, "fig3_reliability")


def real_time_balance(f):
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    g = f[(f["horizon"] == "next") & (f["decision_date"] >= "2021-12-01")]
    for model, (lab, col) in STYLE.items():
        d = g[g["model"] == model].set_index("decision_date")
        ax.plot(d["p2"] - d["p0"], color=col, marker="o", ms=3.5, label=lab)
    d = g[g["model"] == "ml_gb"].set_index("decision_date")
    for cls, mk, y in ((2, "^", 1.09), (0, "v", 1.09)):
        k = d.index[d["y"] == cls]
        ax.scatter(k, np.full(len(k), y), marker=mk, s=20, color=INK, clip_on=False)
    ax.text(pd.Timestamp("2021-10-15"), 1.09, "Decisions", ha="right", va="center", fontsize=8, color=MUTED, clip_on=False)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set(ylim=(-0.6, 1.02), ylabel="P(hike) − P(cut) before the meeting")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    save(fig, "fig4_real_time_2022_2026")


def ale():
    t = pd.read_csv(TAB / "c_ale.csv")
    names = {"projc_hicp": "Projected inflation (%)", "hicp_yoy": "Current inflation (%)",
             "d_unemp_12m": "Change in unemployment (pp)"}
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)
    for ax, (v, lab) in zip(axes, names.items()):
        d = t[t["variable"] == v]
        ax.fill_between(d["x"], d["lo"], d["hi"], color=BLUE, alpha=0.13, lw=0)
        ax.plot(d["x"], d["forest"], color=BLUE, label="Random forest, 90% band")
        if d["threshold_probit"].notna().any():
            ax.plot(d["x"], d["threshold_probit"], color=AQUA, label="Threshold Taylor rule")
            ax.axvline(C.KINK_AT, color=MUTED, lw=1, ls=(0, (6, 4)))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlabel(lab, fontsize=8)
    axes[0].set_ylabel("Effect on P(hike) − P(cut)")
    legend_top(fig, axes[0], 2)
    fig.tight_layout()
    save(fig, "fig5_ale")


def two_shocks():
    s = pd.read_csv(TAB / "c_shapley.csv", index_col=0, parse_dates=True)
    t = pd.read_csv(TAB / "c_2022_2026.csv", index_col=0, parse_dates=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.7, 3.0), gridspec_kw={"width_ratios": [1.05, 1]})
    hikes = s[s["decision_pp"] > 0]
    m = hikes.groupby(hikes.index.year)[list(C.SHAP_GROUPS)].mean()
    y = np.arange(m.shape[1])[::-1]
    for year, col, off in ((2022, BLUE, 0.19), (2026, ORANGE, -0.19)):
        a.barh(y + off, m.loc[year], height=0.34, color=col, label=f"{year} hikes")
    a.set_yticks(y, [c[0].upper() + c[1:] for c in m.columns])
    a.axvline(0, color=MUTED, lw=1)
    a.grid(axis="y", visible=False)
    a.set_xlabel("Contribution to P(hike) − P(cut)")
    a.set_title("What pushed towards a hike")
    a.legend(loc="lower right")
    for year, col in ((2022, BLUE), (2026, ORANGE)):
        d = t[t.index.year == year]
        up = d["delta_next"] > 0
        b.scatter(d.loc[up, "projc_hicp"], d.loc[up, "p_hike_threshold"], s=42, color=col, edgecolor="white", lw=0.8, label=f"{year}, hike")
        b.scatter(d.loc[~up, "projc_hicp"], d.loc[~up, "p_hike_threshold"], s=36, facecolor="white", edgecolor=col, lw=1.5, label=f"{year}, hold")
    b.set(xlabel="Projected inflation (%)", ylabel="P(hike)", ylim=(-0.03, 1.05))
    b.set_title("Rule fitted to data up to 2025")
    b.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig6_2022_vs_2026")


def rule_against_ecb():
    t = pd.read_csv(TAB / "c_surprise_by_year.csv").set_index("year")
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 3.3), sharex=True)
    for ax, (what, col) in zip(axes, (("hikes", ORANGE), ("cuts", BLUE))):
        ax.vlines(t.index, t[what], t[f"{what}_implied"], color="#bbbbbb", lw=1.6, zorder=2)
        ax.scatter(t.index, t[f"{what}_implied"], s=34, facecolor="white", edgecolor=col, lw=1.5, zorder=3, label=f"{what.capitalize()} implied by the rule")
        ax.scatter(t.index, t[what], s=34, color=col, edgecolor="white", lw=0.7, zorder=4, label=f"{what.capitalize()} decided")
        ax.set_ylabel(f"{what.capitalize()} per year")
        ax.set_ylim(-0.7, 1.15 * t[[what, f"{what}_implied"]].max().max())
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2)
    axes[1].set_xticks(range(2006, 2027, 4))
    fig.tight_layout()
    save(fig, "fig7_rule_against_ecb")


def main() -> int:
    m = pd.read_csv(ROOT / "data/processed/meetings.csv", parse_dates=["decision_date"]).set_index("decision_date")
    f = load_forecasts()
    rate_history(m)
    cumulative_gain()
    reliability(f)
    real_time_balance(f)
    ale()
    two_shocks()
    rule_against_ecb()
    return 0


if __name__ == "__main__":
    sys.exit(main())
