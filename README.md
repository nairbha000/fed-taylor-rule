# Fed Policy vs. the Taylor Rule (1990–2026)

[![tests](https://github.com/nairbha000/fed-taylor-rule/actions/workflows/tests.yml/badge.svg)](https://github.com/nairbha000/fed-taylor-rule/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.11-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

How closely has the Federal Reserve followed a simple policy rule, how fast does it adjust, and what do Treasury yields say about where policy is going? This project answers those questions with FRED data through late 2026.

![Fed funds vs. rules](charts/ff_vs_rules.png)

## Key results

| Question | Result |
|---|---|
| How often was policy far looser than the rule? | 105 of 441 months (1990–Oct 2026) more than 2 pts below the Taylor (1993) rule |
| Largest gap | **9.9 pts** below the rule in March 2022 (fed funds 0.2% vs. a rule rate near 10%) |
| 2003–2005 ("too low for too long") | Fed funds averaged **1.5 pts** below the rule |
| Reaction function, 1990–2008 (74 quarters) | Long-run inflation response **1.32** (SE 0.46, 95% CI 0.42–2.21). The point estimate is above 1, but the data can't rule out a response of 1 or less (one-sided p = 0.25), so this does not prove the Taylor principle held. Smoothing ρ = 0.85, a half-life of about 4 quarters |
| Does the 2-year yield price the policy path? | Yes. The 2y–fed funds spread predicts the next 12 months' change in fed funds (β = 1.28, HAC SE 0.29, R² = 0.31, right direction in 66% of 431 months). The 12-month outcomes overlap, so standard errors use Newey-West with 12 lags, and R² from overlapping windows overstates the independent evidence. **Out of sample:** fit on 1990–2006 only, then tested on 2008–2026 (215 months), the spread still explains 16% of the variation in rate changes (OOS R² 0.16) and calls the direction right in 72% of months when rates moved. That beats always guessing the more common direction (56%, a baseline that even peeks at the test period) and a momentum rule that repeats the last 12 months' direction (49%). Training outcomes end 13 months before the test period, so no 12-month window spans both |
| Yield-curve inversions | All 4 inversions from 1978 to 2007 came 13–22 months before a recession. The 2022–24 inversion (26 months, as low as −0.93 pts) was the longest and deepest since the early 1980s |
| Latest reading (Oct 2026) | Fed funds 3.88% vs. a Taylor rate of 6.2% with r* = 2%, or 4.7% with r* = 0.5%. The verdict depends heavily on the neutral rate |

## Charts

**Policy stance vs. the rule.** Bars below zero mean the fed funds rate sat below the Taylor rule (looser than the rule). The 2003–05 and 2021–22 episodes stand out.

![Deviation from the Taylor rule](charts/deviation.png)

**The 2-year yield prices the policy path.** Each dot is a month: the 2-year yield minus fed funds against the change in fed funds over the next 12 months.

![2-year spread vs. next-12-month rate change](charts/two_year_path.png)

**The 2s10s curve and recessions.** Shaded bands are NBER recessions; orange marks inversions.

![2s10s slope](charts/yield_curve.png)

## Method

- **Inflation:** core PCE price index, year-over-year (`PCEPILFE`).
- **Slack:** unemployment (`UNRATE`) minus CBO's natural rate (`NROU`), converted to an output gap with Okun's law (gap ≈ −2 × unemployment gap).
- **Rules:** Taylor (1993), `i = r* + π + 0.5(π − 2) + 0.5·gap`, and the balanced-approach rule with a 1.0 weight on the gap. r* = 2% by default, with sensitivity at 0.5% and 1%.
- **Reaction function:** quarterly OLS of `i_t = c + ρ·i_{t−1} + b_π·π_t + b_y·gap_t` from 1990 to 2008Q3 (before the zero lower bound), Newey-West standard errors. Long-run responses are `b / (1 − ρ)`, with a delta-method standard error.
- **Yield curve:** monthly average 10y − 2y (`DGS10`, `DGS2`). An inversion is at least 2 negative months, and runs less than 12 months apart are merged. Recessions use NBER peak dates through 2020.
- **Policy path:** regress the 12-month-ahead change in fed funds on the current 2y − fed funds spread (HAC standard errors, 12 lags).

## Limitations

- A fixed r* of 2% overstates how loose policy was after 2015, when estimates of the neutral rate fell. The 2016–19 gap of −2.5 pts shrinks by about 1.5 pts at r* = 0.5%.
- Rule rates are unconstrained. During the zero lower bound (2009–15 and 2020–21), a negative rule rate can't be matched, so those gaps aren't policy choices in the usual sense.
- This uses current-vintage data, not the real-time data the FOMC actually saw.
- Okun's coefficient and the CBO natural rate are estimates.

## Run it

```bash
pip install -r requirements.txt
python run_analysis.py   # writes output/results.json and charts/
pytest -q                # 10 tests
```

Data: FRED, Federal Reserve Bank of St. Louis (FEDFUNDS, PCEPILFE, UNRATE, NROU, DGS2, DGS10), downloaded December 2026.
