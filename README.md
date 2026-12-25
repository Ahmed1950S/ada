# Taylor rules, machine learning and the ECB

Can machine learning forecast ECB rate decisions better than Taylor rules, staff
projections and market prices, using only what was public before each meeting?
277 decisions since 2001, 193 real-time forecasts from 2007 to 2026.

- Paper: `paper.pdf`
- Recording: LINK TO ADD

## Start here

Python 3.12. No GPU, no API key.

    pip install -r requirements.txt
    python -m pytest tests -q                 # about 20 seconds, offline

All data except one licensed series are in the repository. To rebuild every
table and figure of the paper from the saved forecasts (a few minutes):

    python scripts/07_evaluate.py --variant operative_rate --add posthoc_market --public
    python scripts/07_evaluate.py --variant main --public
    python scripts/07_evaluate.py --variant five_class --public
    python scripts/07_evaluate.py --variant placebo
    python scripts/07_evaluate.py --variant no_persistence
    python scripts/08_dm_size.py
    python scripts/09_reaction_function.py
    python scripts/12_rule_surprises.py
    python scripts/10_figures.py              # figures/
    python scripts/13_paper_tables.py         # paper/tables/

To repeat the forecasts themselves, run script 06 first (3 minutes per variant
on a desktop computer, about 8 on two cores; see chunk 6). To repeat the
downloads, run scripts 01 to 05; this replaces the data by today's versions.

Repeating script 06 for the headline variant gives the saved probabilities again
to within 0.001 for every model except gradient boosting. Even with the pinned
versions, boosting differs between machines: a repeat on Linux moved its average RPS by at most 0.003 (6 months)
and changed no conclusion. The paper uses the saved forecasts.

Which choices were fixed before the first run, and what changed afterwards:
`src/config.py` and `docs/decisions.md`. Tools used: `docs/ai_use.md`.

## Chunk 1: ECB policy rates and market data

    python scripts/01_fetch_ecb_market.py --check     # test every series key first
    python scripts/01_fetch_ecb_market.py             # download and build
    python scripts/01_fetch_ecb_market.py --offline   # rebuild from saved raw files

Downloads: DFR, MRO (fixed and variable-rate regimes), MLF, EONIA, EUR STR,
EUR/USD, ECB yield-curve Svensson parameters and spot rates (AAA and all
issuers, from 6 Sep 2004), euro area CISS.

| Output | Content |
| --- | --- |
| data/raw/ecb/*.csv | Untouched downloads, UTC timestamp in the name |
| data/raw/ecb/manifest.jsonl | URL, key used, time, SHA-256, period range per download |
| data/interim/key_rates_daily.csv | DFR, MRO, MLF on every calendar day |
| data/interim/rate_changes.csv | One row per EFFECTIVE date of a change (not decision dates) |
| data/interim/market_daily.csv | Market series on their own dates, no filling |
| data/interim/ecb_market_report.json | MRO cross-check, Svensson refit errors, sanity results |

The script exits with an error if a download fails or a sanity check fails.

## Chunk 2: FRED, Eurostat ESI, AMECO output-gap vintages

    python scripts/02_fetch_other_sources.py --list-archive   # AMECO archive vs our vintage table
    python scripts/02_fetch_other_sources.py --only fred esi  # quick part
    python scripts/02_fetch_other_sources.py --only ameco     # 36 zips, several hundred MB

Real-time rule (decided 4 Nov 2026): RTD meeting-dated vintages where a series
is in the RTD; otherwise a conservative publication lag, stored as an
`available_from` column in every output.

| Output | Content | available_from |
| --- | --- | --- |
| data/interim/fred_daily.csv | Brent, EFFR, Fed target (point to Dec 2008, range mid after) | day + 1 |
| data/interim/esi_monthly.csv | Economic Sentiment Indicator, euro area | 1st day of next month |
| data/interim/ameco_output_gap_vintages.csv | AVGDGP for EA aggregates, per vintage | release date + 1 |

AMECO vintages exist only from Spring 2011. Rerunning skips vintages already
extracted (data/raw/ameco/output_gap__<vintage>.csv). When the Autumn 2026
AMECO release comes out (mid-November), add it to `AMECO_VINTAGES` in
src/other_sources.py before the 14 December freeze.

Not scripted, by choice: Bundesbank backups (only if Datastream lacks the
series) and shadow rates (static files, manual download):
- Wu-Xia euro area, ends April 2021: https://sites.google.com/site/fandoraxia/wx-data
- Krippner, no longer updated: RBNZ "Measures of the stance of US and international monetary policy"
Put them in data/raw/manual/.

## Chunk 3: ECB Real-Time Database (RTD) vintages

    python scripts/03a_probe_rtd.py      # format probe (done 4 Nov 2026)
    python scripts/03b_build_rtd.py      # download histories, rebuild vintages
    python scripts/03b_build_rtd.py --offline

Every vintage (freeze day before each Governing Council meeting, from 2001)
is rebuilt from the API revision history; features are computed inside each
vintage because index bases change between vintages.

| Output | Content |
| --- | --- |
| data/interim/rtd_vintages_long.csv.gz | series, vintage, period, value |
| data/interim/rtd_features_by_vintage.csv | one row per vintage; each feature with its period and age |

Feature list changes forced by the data (catalogue of 4 Nov 2026):
- core HICP (ex energy and unprocessed food) stops in May 2025 -> services
  and non-energy industrial goods inflation used instead
- negotiated wages are not in the RTD -> labour cost index, wages and salaries
- ESI taken from the RTD (real-time); Eurostat ESI kept as a cross-check
- RTD Brent stops in Nov 2024 -> FRED Brent (never revised)

Decisions (4 Nov 2026):
- main slack measure: 12-month change in unemployment (`d_unemp_12m`);
  robustness: unemployment minus its 10-year mean (`unemp_gap_roll120`);
  benchmark 2 (classic Taylor) uses `og_okun = -2 x unemp_gap_roll120`;
  HP-filter gap dropped (no cyclical information in this data)
- stale vintages (unemployment June 2024 - June 2025, one vintage in June
  2022) are filled from the next non-stale vintage up to the series' normal
  publication lag; flagged `<series>_pseudo_rt`; log in
  data/interim/rtd_patch_log.csv. The long vintage table stays unpatched.

## Chunk 4: decision calendar and staff projections

    python scripts/04_fetch_calendar_projections.py

| Output | Content |
| --- | --- |
| data/manual/ecb_decision_dates.csv | 321 decision dates from 1999 (ECB website), checked again by the script |
| data/interim/mpd_annual.csv | all staff projection rounds, euro-area HICP and GDP growth |

March and September rounds were not published before 2 September 2004; they
are excluded from the forecasting data before that date (src/projections.py).

## Chunk 5: one row per meeting

    python scripts/05_build_dataset.py          # -> data/processed/meetings.csv

## Chunk 6: walk-forward forecasts

    python scripts/06_run_forecasts.py --dry-run          # artificial decisions, for testing
    python scripts/06_run_forecasts.py                    # real run: needs a clean git state
    python scripts/06_run_forecasts.py --variant placebo  # see VARIANTS in src/config.py

About 7 minutes on 2 cores per variant with all models, no GPU.

## Chunk 7: scores and tests

    python scripts/07_evaluate.py                         # registered first run -> results/tables/
    python scripts/08_dm_size.py                          # why the DM test uses EWC errors

## Headline results, reaction function, figures and tables

    python scripts/06_run_forecasts.py --variant operative_rate
    python scripts/06_run_forecasts.py --variant posthoc_market
    python scripts/06_run_forecasts.py --variant placebo          # also: no_persistence, five_class
    python scripts/07_evaluate.py --variant operative_rate --add posthoc_market --public
    python scripts/07_evaluate.py --variant main --public
    python scripts/07_evaluate.py --variant five_class --public
    python scripts/07_evaluate.py --variant placebo               # also: no_persistence
    python scripts/09_reaction_function.py
    python scripts/11_boosting_seeds.py
    python scripts/12_rule_surprises.py
    python scripts/10_figures.py                                  # figures/
    python scripts/13_paper_tables.py                             # paper/tables/

The saved forecasts are in results/forecasts/, so scripts 07 to 13 run without
repeating script 06. `--public` leaves out the two Euribor rules, which need
licensed data: these are the numbers in the paper.

`posthoc_market` was added after the first real run; see docs/decisions.md.

## Data licences

ECB, Eurostat, FRED and AMECO data are included with attribution. Two market
rules use daily Euribor from LSEG, which may not be redistributed. No table or
figure of the paper needs it. Series codes, file layout and licence statement:
`docs/licensed_data.md`.

## Layout

    src/ecb_api.py        ECB API client, raw archiving, manifest
    src/ecb_market.py     chunk 1: series list, cleaning, checks
    src/svensson.py       spot and forward rates from Svensson parameters
    src/raw_store.py      generic download with retries, raw archiving
    src/other_sources.py  chunk 2: FRED, ESI, AMECO
    src/rtd.py            chunk 3: RTD vintage rebuild, real-time features
    src/config.py         every pre-registered choice
    src/meetings.py       chunk 4: calendar, decisions, targets
    src/projections.py    chunk 4: staff projections, public vs presented
    src/licensed.py       optional Euribor signals (licensed data)
    src/dataset.py        chunk 5: information set before each meeting
    src/ordered.py        ordered probit / logit with elastic-net penalty
    src/models.py         chunk 6: benchmarks and ML models
    src/walkforward.py    chunk 6: expanding window with purge
    src/reaction.py       chunk 9: break tests, ALE, Shapley, inertial Taylor rule
    src/scoring.py        chunk 7: RPS, log score, Brier, DM, Clark-West, MCS
    scripts/              one runnable script per chunk
    tests/                offline tests with mock ECB responses

data/private/ is ignored by git. Never force-add it.
