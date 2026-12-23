# Where the code departs from the action plan of 4 November 2026

Written on 23 December 2026, before any real out-of-sample run.

| Topic | Plan | Code | Reason |
| --- | --- | --- | --- |
| Sample | from January 1999 | from January 2001 | first real-time vintage is 3 January 2001 |
| Staff projections in Part A | previous round, full sample | previous round that was public | March/September rounds first published on 2 September 2004 |
| Projection horizon | about 1-2 years ahead | constant 12 months ahead, interpolated from annual averages | calendar-year projections change horizon during the year; most rounds before 2014 stop after next year |
| Neutral rate in rule 2 | pre-registered r* | not needed | a constant r* is absorbed by the estimated cutpoints |
| Market signal | 1-month forward | 3-month forward minus 3-month spot (AAA curve) | no published point below 3 months; forward minus DFR breaks by about 1pp in October 2008 |
| Market rule | implied probability | ordered probit with symmetric cutpoints, no intercept | the curve starts in September 2004 and has no cut before October 2008, so a cut cutpoint cannot be estimated |
| Elastic net in Python | multinomial logit | ordered logit, own implementation | keeps the ordering; checked against statsmodels |
| DM standard errors | Newey-West, horizon - 1 lags | EWC with t critical values | Newey-West rejects a true null 10-20% of the time under overlap or persistence (scripts/08_dm_size.py) |
| Live forecast of 17 December | frozen on 14 December | not available unless a dated record exists | the decision (+25bp) was known when the models were written: retrospective only |

Known limits
- `slope` is missing before September 2004 and is filled with the training median in the ML models.
- ESI for January 2001 to January 2002 and for February to June 2023 is the latest vintage, flagged `esi_from_eurostat`.
- CISS is the latest vintage.
- In the 5-class target, hikes of 50bp or more never occur in training before July 2022.
