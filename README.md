# ECB rate forecasting: data pipeline

## Setup

    pip install -r requirements.txt
    python -m pytest tests -q          # offline tests, no network needed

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

## Layout

    src/ecb_api.py        ECB API client, raw archiving, manifest
    src/ecb_market.py     chunk 1: series list, cleaning, checks
    src/svensson.py       spot and forward rates from Svensson parameters
    src/raw_store.py      generic download with retries, raw archiving
    src/other_sources.py  chunk 2: FRED, ESI, AMECO
    src/rtd.py            chunk 3: RTD vintage rebuild, real-time features
    scripts/              one runnable script per chunk
    tests/                offline tests with mock ECB responses

Do not commit data/ to a shared repository if it contains licensed data
(Datastream). ECB data is free to reuse with attribution.
