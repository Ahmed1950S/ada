# Decisions: what was done, and why

Every choice behind the forecasts is in `src/config.py`. This file gives the
reasons, and separates what was fixed before the first real run from what was
added after its results had been seen.

## Fixed before the first real run

Committed on 23 December 2026 (commit c8c0888). The first real run started a few
minutes later. The decisions up to 17 December 2026 were already public by then:
the commit guards against tuning on results, not against hindsight, and all
forecasts are retrospective.

| Topic | Choice | Reason |
| --- | --- | --- |
| Sample | decisions from January 2001, forecasts from January 2007 | the first real-time vintage is 3 January 2001 |
| Real-time macro data | last vintage of the ECB Real-Time Database before the meeting day; growth rates computed inside one vintage | revised data were not known at the time; index bases change between vintages |
| Stale vintages | filled from the next good vintage up to the usual publication lag, and flagged | ten unemployment, two wage and one M3 vintage were out of date (`data/interim/rtd_patch_log.csv`) |
| Slack | 12-month change in unemployment; the classic Taylor rule uses -2 times unemployment minus its 10-year mean | the change needs no estimate of a natural rate; the classic rule needs a level |
| Core inflation and wages | services and non-energy goods inflation; labour cost index | the usual core series stops in May 2025 in the real-time database; negotiated wages are not in it |
| Staff projections (forecasts) | last round that was public before the meeting | March and September rounds were first published on 2 September 2004 |
| Projection horizon | constant 12 months ahead, interpolated from annual averages | calendar-year projections change horizon during the year; most rounds before 2014 stop after next year |
| Neutral rate in the classic rule | none | a constant is absorbed by the estimated cutpoints |
| Threshold rule | one kink, at 2% projected inflation | not searched over |
| Market signal | 3-month forward minus 3-month spot (AAA curve) | no published point below 3 months; forward minus deposit rate breaks by about 1pp in October 2008 |
| Market rule | ordered probit with symmetric cutpoints, no intercept | the curve starts in September 2004 and has no cut before October 2008, so a cutpoint for cuts cannot be estimated |
| Elastic net | ordered logit, own implementation | keeps the order of the classes; the unpenalised version is checked against statsmodels |
| Diebold-Mariano test | EWC standard errors with t critical values | Newey-West with horizon - 1 lags rejects a true null 10-20% of the time under overlap or persistence (`scripts/08_dm_size.py`) |

## Added after the first real run

The results of the first run ("main", deposit facility rate) had been seen when
the following was decided. Nothing in the registered part of `src/config.py` was
edited.

| Choice | Reason | How the paper reports it |
| --- | --- | --- |
| Headline target is the operative rate, a variant registered in c8c0888 | the 8 October 2008 cut lowered the MRO by 50bp and left the DFR unchanged; recommended before the run, chosen after it | both targets; one next-meeting label and one 6-month label differ |
| Corrected market rules r6c and r6d | the registered market signal starts from the 3-month rate, which already contains the move priced for the next meeting | labelled post hoc; the registered rule stays in the main table |
| One correction, applied once to each curve | no search over alternatives | r6d does worse than r6c at 3 and 6 months; the 3-month result is quoted in the text |
| Break dates October 2008, June 2014, July 2021 | set in the project plan of 4 November 2026; they entered the code after the first run | tested one at a time |
| The reaction function uses the last projection round the Council had seen | meetings without new projections would otherwise be lost | stated in the text |
| Comparison across years (script 12), from 2006 | the 2026 result invited the claim that the ECB had changed; the same rule fails in 10 of 21 years | post hoc; it weakens the 2026 claim |
| First year of that comparison corrected from 2005 to 2006 (25 December) | the sample has no hike before December 2005, so the rule gave hikes probability zero and 2005 was rejected automatically | 10 of 21 years instead of 11 of 22; 2006 still rests on one earlier hike in the sample |
| Tables on public data only (`07_evaluate.py --public`) | the Euribor rules need licensed data, and dropping them from the common sample adds one meeting (193 instead of 192) | main tables; the Euribor result is quoted in one sentence |
| Package versions pinned | boosting forecasts change between scikit-learn 1.9 and 1.10 | Section 5 and README |

Direction of the bias: the post-hoc market rule makes the benchmark stronger, so
it works against the ML models, not for them.

## Known limits

- `slope` is missing before September 2004 and is filled with the training median in the ML models.
- ESI for January 2001 to January 2002 and for February to June 2023 is the latest vintage, flagged `esi_from_eurostat`.
- CISS is the latest vintage.
- For the decisions of 23 July and 17 December 2026 the last real-time vintage is 43 and 50 days old.
- In the 5-class target, hikes of 50bp or more never occur in training before July 2022.
