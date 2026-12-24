# Licensed data: what it is, what depends on it, how to obtain it

(Requirement 4.15 of the course.)

**Statement of the licence.** Three daily Euribor series come from LSEG
Workspace (formerly Refinitiv), under a university licence for academic use.
The licence does not allow the data to be passed on to third parties or posted
publicly, so the workbook is not in this repository. Euribor itself is
administered by the European Money Markets Institute (EMMI).

**What depends on it.** Two of the market rules, `r6b_euribor` and
`r6d_euribor_level`, and one sentence of the paper (Section 6.1: RPS 0.170
against 0.165 at three months). No table and no figure of the paper uses them.
Everything else runs from the data in this repository; the scripts skip the two
rules when the file is missing. Their saved forecasts are in
`results/forecasts/`.

**How to obtain it** (needs access to LSEG Workspace):

| Column of the loader | RIC | Field | Frequency | Period used |
| --- | --- | --- | --- | --- |
| e1m | EURIBOR1MD= | CLOSE | daily | 4 Jan 1999 to 5 Nov 2026 |
| e3m | EURIBOR3MD= | CLOSE | daily | 4 Jan 1999 to 5 Nov 2026 |
| e6m | EURIBOR6MD= | CLOSE | daily | 4 Jan 1999 to 5 Nov 2026 |

Each series has 7,130 observations. Save them as `data/private/G8_Macros.xlsx`,
sheet `Euribor`, with dates and values in these columns (rows without a date are
skipped):

| Series | Date column | Value column |
| --- | --- | --- |
| 1 month | E | F |
| 3 months | J | K |
| 6 months | N | O |

Then:

    python scripts/05_build_dataset.py
    python scripts/06_run_forecasts.py --variant posthoc_market
    python scripts/07_evaluate.py --variant operative_rate --add posthoc_market

The other sheets of the original workbook (G8 macro series, bond yields, an
iBoxx index) are not used anywhere in the project.
