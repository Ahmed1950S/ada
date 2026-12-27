# Taylor rules, machine learning and the ECB

Can machine learning forecast ECB rate decisions better than Taylor rules, staff
projections and market prices, using only what was public before each meeting?
277 decisions since 2001, 193 real-time forecasts from 2007 to 2026.

- Paper: [paper/Taylor_rules__machine_learning_and_the_ECB__forecasting_rate_decisions_in_real_time.pdf](paper/Taylor_rules__machine_learning_and_the_ECB__forecasting_rate_decisions_in_real_time.pdf)
- Recording: <https://youtu.be/YW5gXvnD01U>

## Rebuild the paper's results

Python 3.12. No GPU, no API key.

    pip install -r requirements.txt
    python -m pytest tests -q                 # about 20 seconds, offline

The forecasts are saved in `results/forecasts/`. These commands turn them into
every table and figure of the paper (a few minutes, offline):

    python scripts/07_evaluate.py --variant operative_rate --add posthoc_market --public
    python scripts/07_evaluate.py --variant main --public
    python scripts/07_evaluate.py --variant five_class --public
    python scripts/07_evaluate.py --variant placebo
    python scripts/07_evaluate.py --variant no_persistence
    python scripts/08_dm_size.py
    python scripts/09_reaction_function.py
    python scripts/12_rule_surprises.py
    python scripts/10_figures.py              # -> figures/
    python scripts/13_paper_tables.py         # -> paper/tables/

`--public` leaves out two market rules that need licensed data.

## Repeat every stage

| Stage | Script | Output |
| --- | --- | --- |
| Get data | `01_fetch_ecb_market.py` | policy rates, yield curve, EONIA, EUR STR, EUR/USD, CISS |
| | `02_fetch_other_sources.py --only fred esi` | oil price, federal funds target, sentiment indicator |
| | `03a_probe_rtd.py`, `03b_build_rtd.py` | real-time vintages of the macro series, and features computed inside each vintage |
| | `04_fetch_calendar_projections.py` | staff projections; check of the decision dates against the ECB website |
| Prepare | `05_build_dataset.py` | `data/processed/meetings.csv`, one row per decision |
| Forecast | `06_run_forecasts.py --variant ...` | `results/forecasts/` |
| Evaluate | `07_evaluate.py`, `08_dm_size.py`, `11_boosting_seeds.py` | `results/tables/`: scores, tests, size of the test, seed check |
| Reaction function | `09_reaction_function.py`, `12_rule_surprises.py` | `results/tables/c_*.csv` |
| Figures and tables | `10_figures.py`, `13_paper_tables.py` | `figures/`, `paper/tables/` |

- **Downloads** (01 to 04) replace the data in `data/interim/` by today's
  versions. 01 and 03b accept `--offline` to rebuild from the saved raw files.
- **Forecasts** (06) take about 3 minutes per variant on a desktop computer and
  8 on two cores. The variants are `main`, `operative_rate`, `posthoc_market`
  (seconds), `five_class`, `no_persistence` and `placebo`. The script refuses to
  run while `src/`, `scripts/` or `data/manual/` has uncommitted changes.
- **Script 11** takes about 7 minutes on two cores; its output is saved.

Repeating script 06 for the headline variant gives the saved probabilities to
within 0.001 for every model except gradient boosting. Boosting differs between
machines even with the pinned versions: a repeat on Linux moved its average RPS
by at most 0.003 (6 months) and changed no conclusion. The paper uses the saved
forecasts.

## Data

| Source | Used for | Real-time rule |
| --- | --- | --- |
| ECB Data Portal | rates, yield curve, EUR/USD, CISS | close of the day before the meeting |
| ECB Real-Time Database | inflation, GDP, unemployment, wages, M3, sentiment | last vintage before the meeting day |
| ECB Macroeconomic Projection Database | projected inflation and growth | last round published before the meeting |
| ECB website | 321 decision dates from March 1999 | |
| FRED | Brent, federal funds target | close of the day before the meeting |
| Eurostat | sentiment where the real-time database has none (29 meetings, flagged) | first day of the next month |

These data are included with attribution. Raw downloads are kept untouched in
`data/raw/`, each with a manifest (address, time, SHA-256). Two market rules use
daily Euribor from LSEG, which may not be redistributed; no table or figure of
the paper needs it. Licence statement and how to obtain it:
`docs/licensed_data.md`. `data/private/` is ignored by git.

Script 02 can also download AMECO output-gap vintages, which are stored in
`data/`. No result uses them.

## Where to find what

    src/config.py         every model and evaluation choice
    src/                  functions shared by the scripts
    scripts/              one script per stage, numbered
    tests/                offline tests
    paper/                the paper as PDF, its LaTeX source and tables
    docs/decisions.md     choices, reasons, and what was added after the first run
    docs/licensed_data.md licensed series and what depends on them
    docs/ai_use.md        tools used
