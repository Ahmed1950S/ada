"""Chunk 13: LaTeX tables and quoted numbers of the paper, from saved results.

Usage: python scripts/13_paper_tables.py    -> paper/tables/*.tex

numbers.tex defines one command per number quoted in the text, so a rerun
updates the text as well. Needs scripts 06, 07 (--public), 09, 11 and 12.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import dataset  # noqa: E402

TAB, OUT = ROOT / "results/tables", ROOT / "paper/tables"
HEAD = f"{C.HEADLINE}_with_posthoc_market_public"
NAMES = {"r1_frequency": "Class frequencies", "r2_classic_taylor": "Classic Taylor rule", "r3_estimated_taylor": "Estimated Taylor rule",
         "r4_projection_taylor": "Projection rule", "r5_threshold_taylor": "Threshold rule", "r6_market": "Market, as registered",
         "r6c_market_level": "Market, corrected (post hoc)", "ml_enet": "Elastic-net ordered logit", "ml_rf": "Random forest",
         "ml_gb": "Gradient boosting"}
HOR = {"next": "Next", "3m": "3 m", "6m": "6 m", "12m": "12 m"}
NUM: dict[str, str] = {}


def write(name, cols, head, rows):
    body = [r"\begin{tabular}{" + cols + "}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    body += [r if r.startswith("\\") else r + r" \\" for r in rows]
    (OUT / f"{name}.tex").write_text("\n".join(body + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8", newline="\n")
    print("paper/tables/" + name + ".tex")


def pval(p):
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def mean_rps(label: str) -> pd.DataFrame:
    """Mean RPS from the per-meeting file (the scores file is already rounded)."""
    return pd.DataFrame({h: pd.read_csv(TAB / f"{label}_rps_{h}.csv", index_col=0).mean() for h in HOR})


def counts():
    m = pd.read_csv(ROOT / "data/processed/meetings.csv", parse_dates=["decision_date"]).set_index("decision_date")
    y = dataset.to_class(m["delta_next__operative"], 3)
    rows, oos = [], m.index >= C.FIRST_FORECAST
    for name, a, b in [("2001--06 (training only)", 2001, 2006), *[(n.replace("-", "--", 1), a, b) for n, a, b in C.SUBPERIODS]]:
        k = (m.index.year >= a) & (m.index.year <= b)
        rows.append(f"{name} & {k.sum()} & " + " & ".join(str(int((y[k] == c).sum())) for c in range(3)))
    rows += [r"\midrule", f"Forecast sample & {oos.sum()} & " + " & ".join(str(int((y[oos] == c).sum())) for c in range(3))]
    write("counts", "lrrrr", ["Period", "Decisions", "Cuts", "Holds", "Hikes"], rows)
    NUM.update(nAll=str(len(m)), nOos=str(int(oos.sum())), nMoves=str(int((y != 1).sum())), nCuts=str(int((y[oos] == 0).sum())), nHikes=str(int((y[oos] == 2).sum())))


def scores():
    s = pd.read_csv(TAB / f"{HEAD}_scores.csv")
    r = mean_rps(HEAD)
    rows = []
    for m, lab in NAMES.items():
        if m in ("ml_enet", "r2_classic_taylor"):
            rows.append(r"\midrule")
        cells = [(rf"\textbf{{{r.loc[m, h]:.3f}}}" if r.loc[m, h] == r[h].min() else f"{r.loc[m, h]:.3f}") for h in HOR]
        rows.append(f"{lab} & " + " & ".join(cells))
    n = s.groupby("horizon")["n"].first()
    rows += [r"\midrule", "Meetings scored & " + " & ".join(str(n[h]) for h in HOR)]
    write("scores", "lrrrr", ["Model", *HOR.values()], rows)
    mcs = s.pivot(index="model", columns="horizon", values="mcs_p")
    NUM.update(minMcs=f"{mcs.min().min():.2f}", gbNext=f"{r.loc['ml_gb', 'next']:.3f}", mktNext=f"{r.loc['r6c_market_level', 'next']:.3f}",
               freqNext=f"{r.loc['r1_frequency', 'next']:.3f}", mktThree=f"{r.loc['r6c_market_level', '3m']:.3f}",
               freqThree=f"{r.loc['r1_frequency', '3m']:.3f}", bestMlThree=f"{r.loc[C.ML, '3m'].min():.3f}",
               skillGbNext=f"{100 * (1 - r.loc['ml_gb', 'next'] / r.loc['r1_frequency', 'next']):.0f}",
               skillMktThree=f"{100 * (1 - r.loc['r6c_market_level', '3m'] / r.loc['r1_frequency', '3m']):.0f}")
    acc = s.pivot(index="model", columns="horizon", values="accuracy_on_moves")
    NUM.update(gbMoves=f"{100 * acc.loc['ml_gb', 'next']:.0f}", mktMoves=f"{100 * acc.loc['r6c_market_level', 'next']:.0f}")
    L = pd.read_csv(TAB / f"{HEAD}_rps_next.csv", index_col=0, parse_dates=True)
    for m, key in (("ml_gb", "Gb"), ("ml_enet", "Enet")):
        d = L[C.BENCHMARK] - L[m]
        NUM[f"share{key}"] = f"{100 * d[d.index.year.isin([2022, 2023])].sum() / d.sum():.0f}"
    f = pd.read_csv(ROOT / f"results/forecasts/{C.HEADLINE}.csv")
    o = f[(f["model"] == "ml_gb") & (f["horizon"] == "next") & (f["decision_date"] == "2022-10-27")].iloc[0]
    NUM.update(gbCutOct=f"{100 * o['p0']:.0f}", gbHikeOct=f"{100 * o['p2']:.0f}")


def tests():
    t = pd.read_csv(TAB / f"{HEAD}_tests.csv")
    t = t[t["test"] == "DM on RPS"].drop_duplicates(["horizon", "a", "b"]).set_index(["horizon", "a", "b"])
    against = ["r1_frequency", "r5_threshold_taylor", "r6c_market_level"]
    rows = []
    for h, lab in (("next", "Next meeting"), ("3m", "3 months")):
        rows.append((r"\midrule " if rows else "") + rf"\multicolumn{{4}}{{l}}{{\emph{{{lab}}}}}\\")
        for a in (*C.ML, "r5_threshold_taylor"):
            cells = []
            for b in against:
                if (h, a, b) in t.index:
                    x = t.loc[(h, a, b)]
                    cells.append(f"${x['mean_diff']:+.3f}$ ({pval(x['p'])})")
                else:
                    cells.append("")
            rows.append(f"{NAMES[a]} & " + " & ".join(cells))
    rows = [r if not r.startswith("\\multicolumn") else r for r in rows]
    write("dm", "lrrr", ["", "Class frequencies", "Threshold rule", "Market, corrected"], rows)
    nxt = t.loc["next"]["p"]
    NUM.update(minPNext=f"{nxt.min():.2f}", pEnetMkt=pval(t.loc[("3m", "ml_enet", "r6c_market_level"), "p"]),
               pGbMkt=pval(t.loc[("3m", "ml_gb", "r6c_market_level"), "p"]), pRfMkt=pval(t.loc[("3m", "ml_rf", "r6c_market_level"), "p"]),
               pMktFreq=pval(t.loc[("3m", "r6c_market_level", "r1_frequency"), "p"]), dfDm=str(int(t.loc["next"]["df"].iloc[0])))


def real_time_2026():
    """P(hike) forecast before each 2026 decision."""
    f = pd.concat([pd.read_csv(ROOT / f"results/forecasts/{v}.csv", parse_dates=["decision_date"]) for v in (C.HEADLINE, "posthoc_market")])
    f = f[(f["horizon"] == "next") & (f["decision_date"].dt.year == 2026)]
    p = 100 * f.pivot(index="decision_date", columns="model", values="p2")
    y = f.drop_duplicates("decision_date").set_index("decision_date")["y"]
    cols = [*C.ML, "r5_threshold_taylor", "r6c_market_level"]
    rows = [f"{d.day} {d:%B} & {['cut', 'hold', 'hike'][y[d]]} & " + " & ".join(f"{p.loc[d, m]:.0f}" for m in cols) for d in p.index]
    write("rt2026", "llrrrrr", ["Decision", "Outcome", "Elastic net", "Forest", "Boosting", "Threshold", "Market"], rows)
    for d, k in (("2026-06-11", "Jun"), ("2026-09-10", "Sep"), ("2026-10-29", "Oct"), ("2026-12-17", "Dec")):
        ml = p.loc[pd.Timestamp(d), C.ML]
        NUM.update({f"mkt{k}": f"{p.loc[pd.Timestamp(d), 'r6c_market_level']:.0f}", f"mlLo{k}": f"{ml.min():.0f}", f"mlHi{k}": f"{ml.max():.0f}"})
    z = pd.read_csv(TAB / "c_surprise_by_year.csv").set_index("year").loc[[2022, 2023]]
    NUM.update(impliedTwoYears=f"{z['hikes_implied'].sum():.1f}", hikesTwoYears=str(int(z["hikes"].sum())))


def robustness():
    get = mean_rps
    main, plac, nop, five = get("main_public"), get("placebo"), get("no_persistence"), get("five_class_public")
    rows = []
    for m in (C.BENCHMARK, *C.ML):
        c = [f"{main.loc[m, h]:.3f}" for h in ("next", "3m")]
        for d in (nop, plac):
            c += [f"{d.loc[m, h]:.3f}" if m in d.index else "" for h in ("next", "3m")]
        c += [f"{five.loc[m, h]:.3f}" for h in ("next", "3m")]
        rows.append(f"{NAMES[m]} & " + " & ".join(c))
    body = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
            r" & \multicolumn{2}{c}{Registered} & \multicolumn{2}{c}{No persistence} & \multicolumn{2}{c}{Placebo} & \multicolumn{2}{c}{Five classes}\\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
            " & " + " & ".join(["Next", "3 m"] * 4) + r"\\", r"\midrule", *[r + r"\\" for r in rows], r"\bottomrule", r"\end{tabular}"]
    (OUT / "robustness.tex").write_text("\n".join(body) + "\n", encoding="utf-8", newline="\n")
    s = pd.read_csv(TAB / "boosting_seeds.csv")["next"]
    NUM.update(seedLo=f"{s.min():.3f}", seedHi=f"{s.max():.3f}")
    print("paper/tables/robustness.tex")


def part_c():
    b = pd.read_csv(TAB / "c_breaks.csv")
    rows = [f"{pd.Timestamp(r['break']):%B %Y} ({r['event'].split(',')[0]}) & {r['lr']:.1f} & {pval(r['p_boot'])} & {r['moves_before']} & {r['moves_after']}"
            for _, r in b.iterrows()]
    write("breaks", "lrrrr", ["Break date", "LR", "Bootstrap $p$", "Moves before", "Moves after"], rows)
    NUM.update({f"pBreak{k}": pval(p) for k, p in zip("ABC", b["p_boot"])})
    t = pd.read_csv(TAB / "c_taylor_principle.csv").set_index(["sample", "inflation"])
    rows = []
    for s in dict.fromkeys(t.index.get_level_values(0)):
        a, p = t.loc[(s, "hicp_yoy")], t.loc[(s, "projc_hicp")]
        rows.append(f"{s[0].upper() + s[1:]} & {int(a['n'])} & {a['long_run']:.2f} ({a['se_long_run']:.2f}) & {p['long_run']:.2f} ({p['se_long_run']:.2f})")
    write("taylor", "lrrr", ["Sample", "$n$", "Current inflation", "Projected inflation"], rows)
    lr, sub = t["long_run"].unstack(), [x for x in dict.fromkeys(t.index.get_level_values(0)) if x != "full sample"]
    full = t.loc["full sample"]
    NUM.update(lrProj=f"{lr.loc['full sample', 'projc_hicp']:.1f}", seProj=f"{full.loc['projc_hicp', 'se_long_run']:.1f}",
               lrProjLo=f"{lr.loc[sub, 'projc_hicp'].min():.1f}", lrProjHi=f"{lr.loc[sub, 'projc_hicp'].max():.1f}",
               lrCur=f"{lr.loc['full sample', 'hicp_yoy']:.1f}", seCur=f"{full.loc['hicp_yoy', 'se_long_run']:.1f}")
    v = pd.read_csv(TAB / "c_shapley.csv", parse_dates=["decision_date"]).set_index("decision_date")
    v = v.loc[v["decision_pp"] > 0, "projected inflation"]
    NUM.update(shapA=f"{v[v.index.year == 2022].mean():.2f}", shapB=f"{v[v.index.year == 2026].mean():.2f}")
    y = pd.read_csv(TAB / "c_surprise_by_year.csv")
    z = pd.read_csv(TAB / "c_surprise_2026.csv").set_index("rule")
    base = z.loc["Baseline rule"]
    NUM.update(yearsRejected=str(int(y["surprise"].sum())), yearsAll=str(len(y)), impliedTwentySix=f"{base['hikes_implied']:.1f}",
               pTwentySix=f"{base['p_at_least_as_many']:.2f}", pTwentySixBoot=f"{z.iloc[-1]['p_at_least_as_many']:.2f}",
               impliedTwentyTwo=f"{y.set_index('year').loc[2022, 'hikes_implied']:.1f}",
               hikesTwentyTwo=str(int(y.set_index("year").loc[2022, "hikes"])))
    d = pd.read_csv(TAB / "c_2022_2026.csv", parse_dates=["decision_date"]).set_index("decision_date")
    up = d[(d.index.year == 2026) & (d["delta_next"] > 0)]
    NUM.update(loHike=f"{100 * up[['p_hike_probit', 'p_hike_threshold', 'p_hike_forest']].min().min():.0f}",
               hiHike=f"{100 * up[['p_hike_probit', 'p_hike_threshold', 'p_hike_forest']].max().max():.0f}")
    q = pd.read_csv(TAB / "dm_size.csv")
    NUM.update(nwLo=f"{100 * q['newey_west'].iloc[1:].min():.0f}", nwHi=f"{100 * q['newey_west'].max():.0f}",
               ewcLo=f"{100 * q['ewc'].min():.0f}", ewcHi=f"{100 * q['ewc'].max():.0f}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    counts(), scores(), tests(), real_time_2026(), robustness(), part_c()
    lines = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in NUM.items()]
    (OUT / "numbers.tex").write_text("% written by scripts/13_paper_tables.py\n" + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
