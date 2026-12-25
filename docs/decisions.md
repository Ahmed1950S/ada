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

# Changes made after the first real run

The first real run ("main", deposit facility rate) was made at commit c8c0888 on
23 December 2026. Its results had been seen when the following was decided.
Nothing in the registered part of src/config.py was edited.

| Change | Reason | How the paper reports it |
| --- | --- | --- |
| Headline target is the operative rate, a variant registered in c8c0888 | the 8 October 2008 cut lowered the MRO by 50bp and left the DFR unchanged; recommended before the run, chosen after it | both targets; one next-meeting label and one 6-month label differ |
| Corrected market rules r6c and r6d | the registered market signal starts from the 3-month rate, which already contains the move priced for the next meeting | labelled post hoc; the registered rules stay in every table |
| One correction, applied once to each curve | no search over alternatives | r6d does worse than r6c at 3 and 6 months; both are shown |
| Part C uses the last round the Council had seen | meetings without new projections would otherwise be lost | stated in the text |
| Comparison across years (script 12) | the 2026 result invited the claim that the ECB had changed; the same rule fails in 10 of 21 years | post hoc; it weakens the 2026 claim |
| Script 12 starts in 2006, not 2005 (corrected 25 December) | the sample starts in 2001 and has no hike before December 2005, so the rule gave hikes probability zero and 2005 was rejected automatically | 10 of 21 years instead of 11 of 22; the estimate for 2006 still rests on one earlier hike in the sample |
| Tables on public data only (`07_evaluate.py --public`) | the Euribor rules need licensed data, and dropping them from the common sample adds one meeting (193 instead of 192) | main tables; the Euribor result is quoted in one sentence |
| Four-bank panel dropped | go/no-go date of 27 November passed; workbook macro data have no release dates | future work |
| Package versions pinned | boosting forecasts change between scikit-learn 1.9 and 1.10 | README |

Direction of the bias: the post-hoc market rule makes the benchmark stronger, so
it works against the ML models, not for them.
