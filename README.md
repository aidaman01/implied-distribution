# Implied Distribution

[![tests](https://github.com/aidaman01/implied-distribution/actions/workflows/tests.yml/badge.svg)](https://github.com/aidaman01/implied-distribution/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)

**What probability does the options market put on a sharp S&P 500 drop, and how far is that from the bell curve?**

This project recovers the full probability distribution of the S&P 500 at an expiry date from SPX option prices: a put-call parity forward, an arbitrage-free SVI volatility smile, and the Breeden-Litzenberger density.

- **Result.** On real Cboe quotes (26 June 2019, 30-day expiry) the market priced a **4.8%** chance of a drop of more than 7.8% (2 standard deviations); the lognormal (Black-Scholes) curve gives **2.4%**. Live Yahoo quotes on 14 October 2026 gave 4.7% vs 2.4% for a 33-day expiry.
- **Validation.** Against a Heston model whose density is known exactly, the recovered density is within 1.8–1.9% total variation over 5 noise seeds. On all 27 expiries of the 2019 chain, probabilities sum to 1 and the mean equals the forward within 0.6 bp.
- **Caveat.** These are risk-neutral probabilities. They include the premium investors pay for crash insurance, so they overstate how often crashes actually happen.

![SPX, real quotes](spx_2019.png)

*Left: implied volatility of real SPX quotes and the SVI fit. Right: the recovered density (blue), the lognormal at the same ATM volatility (dashed), and naive finite differences on the raw quotes (orange), which go negative at 29% of strikes. Shaded: the 2-sd drop region.*

```
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python tests/data/download.py && python -m rnd --csv tests/data/spxw_20190626.csv --expiry 2019-07-26
```

## Method

Option prices encode a probability distribution: Breeden & Litzenberger (1978) showed it is the second derivative of the call price with respect to strike. Taking that derivative on raw quotes fails (the orange points above), so the curve is smoothed in volatility space first, without allowing arbitrage.

| Step | What | Why |
|---|---|---|
| 1. Forward | Weighted regression of put-call parity, `C − P = DF·F − DF·K` | Forward `F` and discount factor `DF` from prices alone: no rate or dividend assumptions |
| 2. Implied vols | Invert Black-76 on out-of-the-money mids (vectorised bisection) | OTM options are the liquid side; parity makes call and put vols identical |
| 3. Smooth | Fit Gatheral's SVI smile, `w(k) = a + b(ρ(k−m) + √((k−m)² + σ²))`, robust loss, arbitrage-free | Smoothing in vol space keeps the second derivative stable |
| 4. Density | `q(K) = ∂²C/∂K²` on the SVI call curve | Breeden-Litzenberger |

The SVI fit has two no-arbitrage guards. Real data needed both: without them, expiries with few call quotes produced probability mass up to 1.41.
- **Wing slopes ≤ 2** (Roger Lee's moment formula), by reparametrising `b`.
- **Durrleman's condition g(k) ≥ 0** (no butterfly arbitrage, equivalent to no negative density), penalised over the whole density grid, including the extrapolated wings.

The density grid spans ±16 ATM standard deviations. SPX's left tail is fat: at ±8, a live 6-month expiry lost 0.56% of its probability off the left edge of the grid.

All of it is in [`rnd/core.py`](rnd/core.py), about 200 lines.

## Results

**Known truth.** Noisy, tick-rounded quotes generated from a Heston stochastic-volatility model, whose density is exact by Fourier inversion.

![demo](demo.png)

| Check | Result |
|---|---|
| Heston reference: martingale; Black-Scholes limit; pdf = ∂²C/∂K² | exact; 2e-8; 3e-6 (density peak 0.04) |
| Implied vol round trip | 7e-12 |
| Forward and discount factor from noisy parity | within 0.01% and 0.03% |
| Flat vol → recovers lognormal | total-variation distance 0.001% |
| Heston density from noisy quotes, 5 random seeds | total-variation distance 1.8–1.9%, no negative probabilities |
| Same, with stale wing quotes off by 50% | 1.5% |
| 2-σ crash probability | 6.69% recovered vs 6.81% true; lognormal says 2.65% |

**Real market.** Every SPXW expiry from 1 week to 1 year (27 expiries) in a Cboe 15:45 snapshot from 2019-06-26. There's no true density for real data, so the checks are what must hold:

| Check | Result on all 27 expiries |
|---|---|
| Probability mass | 0.9999–1.0000 |
| Negative probability mass | below 1.1e-6 |
| Mean of density vs forward (martingale) | within 0.6 bp |
| Implied interest rate from parity | 2.1–2.8%; Fed funds target was 2.25–2.50% |
| SVI fit error | 0.14–0.86 vol pts |
| ATM total variance rises with maturity (calendar no-arbitrage) | yes |
| Skew | negative on every expiry (−1.4 to −2.6); 2-σ crash probability 4.2–7.6% vs lognormal 2.3–2.7% |

### Live SPX result

Yahoo Finance ^SPX quotes, 14 October 2026, about 10:59 New York time (Yahoo delays quotes ~15 minutes; SPX was 7,754). `python -m rnd ^SPX --out spx_live.png`:

![SPX live](spx_live.png)

The market put **4.7% on a 2-standard-deviation drop** (below 7,220) by 16 November; the lognormal bell curve says 2.4%.

| Expiry | Days | Forward | ATM vol | Mass | Mean vs forward | SVI fit error | Implied rate | T-bill (13 Oct) | 2-σ crash: market / lognormal |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-16 | 33 | 7,778.8 | 12.4% | 0.9994 | 3 bp | 0.45 vol pts | 3.6% (12 strikes, ±2) | 4-wk 3.98% | 4.7% / 2.4% |
| 2026-12-18 | 65 | 7,801.9 | 13.4% | 0.9994 | 4 bp | 0.77 | 4.6% | 8-wk 4.05% | 5.0% / 2.4% |
| 2027-01-15 | 93 | 7,831.7 | 13.7% | 0.9991 | 6 bp | 0.77 | 4.8% | 13-wk 4.19% | 5.1% / 2.5% |
| 2027-04-16 | 184 | 7,908.6 | 15.0% | 0.9990 | 9 bp | 0.32 | 4.9% | 26-wk 4.35% | 5.5% / 2.6% |

T-bill: U.S. Treasury daily bill rates, coupon equivalent. Negative probability mass is below 3e-6 on every expiry, and ATM total variance rises with maturity (0.00139, 0.00319, 0.00477, 0.01134), so there is no calendar arbitrage. The implied rate comes from put-call parity alone and sits 0.5–0.65 points above T-bills at 2–6 months (continuously compounded vs coupon-equivalent; converting shifts it under 0.05). This is consistent with SPX box-spread rates usually running above Treasury yields, but only one day was measured here. The live chart was rendered on 14 October, before the density panel showed the crash probability in its title; live quotes cannot be re-fetched to redraw it.

### Implied volatility surface

`--surface` fits SVI to every expiry in order of maturity. A calendar penalty, built like the Durrleman one, stops total variance from falling below the previous expiry on the strikes both quote. Fitted independently, the 2019 surface had total variance falling by up to 2.9e-3 (at ln(K/F) = −0.89, September 2019 expiries), even though the bid/ask quotes contain no calendar arbitrage at any strike. With the penalty there is no fall anywhere, and SVI fit error rises by at most 0.11 vol pts. The penalty makes the fit slower: about 45 seconds for the 27 expiries. The chart shows expiries up to 1 year on the strike range quoted by all of them, with total variance linear in T between expiries.

![SPX implied vol surface, 2019](surface.png)

*2019 snapshot: 27 expiries fitted (3 under 7 days skipped); 26 up to 1 year shown over ln(K/F) −0.175 to 0.084.*

![SPX implied vol surface, live](surface_live.png)

*Live ^SPX, 14 October 2026, 11:43 New York: 46 expiries fitted (5 under 7 days skipped, plus 2030 and 2031, which failed the mass and mean checks); 40 up to 1 year shown over ln(K/F) −0.325 to 0.066.*

## Daily data

**Question.** Does the crash probability priced into SPX options predict real S&P 500 drops and volatility better than the VIX does? Answering it needs a daily series, so [`rnd/daily.py`](rnd/daily.py) takes one snapshot of live ^SPX options per US trading day, at about 15:45 New York, and appends one row to `data/daily_crash_prob.csv` (created by the first run). The comparison with VIX and realized returns comes later; VIX and SKEW history will come from Cboe's free historical files.

**Constant 30-day horizon, as in the VIX.** Listed expiries move closer every day, so a fixed expiry would give a different horizon each day. Each run takes Cboe's "30 Day Bracket" (the last expiry at most 30 days away and the first one after it, with time measured to the minute), fits SVI to both (the second with the calendar penalty against the first), and interpolates the smile to exactly 30 days: at each log-moneyness k = ln(K/F),

`w30(k) = a · w_near(k) + (1 − a) · w_next(k)`, with `a = (T_next − 30 days) / (T_next − T_near)`,

where `w = σ²T` is total implied variance, the quantity the VIX interpolates. The forward and the discount factor are interpolated the same way in logs. The 30-day density, its checks and the probabilities are then computed from that smile.

**What a row holds.** For the 30-day horizon: the market and lognormal probability of a drop of more than 2 standard deviations (below `F·exp(−2σ√T)`, from the forward, as elsewhere in this project) and of more than 10% (below 90% of the spot level at the snapshot), ATM vol, skew, excess kurtosis, probability mass, mean vs forward, negative mass. For each of the two expiries: the SVI parameters, forward, discount factor and time to expiry (enough to rebuild the 30-day density and any other threshold later, with `daily.rebuild_30d(row)`), the implied rate, SVI fit error, probability mass, mean vs forward, and the number of strikes used for the SVI fit and for put-call parity. Plus the time of the newest trade in the chain, the spot level and its time, a quality flag and the git commit of the code. No Yahoo quotes are stored.

**Read the probabilities as "on day 30".** They are probabilities for the index level 30 calendar days later, not for touching a level at some point along the way; a path that falls 12% and recovers by day 30 does not count. The fair real-world comparison is therefore the 30-calendar-day return from the snapshot, not the worst drawdown inside the month. They are also risk-neutral (see Limits).

**The first month (2026-11-24 to 2026-12-23).** 20 trading days, a row for each; four closed days skipped (Thanksgiving, the two early closes of 2026-11-27 and 2026-12-24, Christmas). The S&P 500 ranged from 6,940 to 7,422 and 30-day ATM vol from 12.6% to 22.3%.

| 30-day probability | Market | Lognormal, same ATM vol | Market / lognormal |
|---|---|---|---|
| Drop of more than 2 sd | 4.57–5.50% (median 4.88%) | 2.37–2.45% | 1.92–2.24 (median 2.01) |
| Drop of more than 10% | 1.90–7.13% | 0.13–4.92% | 14.3 at 12.6% vol, 1.5 at 22.3% |

- **The left tail is about twice the normal one, every day.** Measured in standard deviations, the market priced a 2-sd drop at 1.9–2.2 times the lognormal probability throughout; the ratio rose a little with vol (1.92 on the calmest day, 2.24 on the most volatile).
- **A fixed 10% drop is a different event at different vols.** At 12.6% vol it is about 2.9 sd away, where the skew dominates: the market priced it 14 times the lognormal. At 22.3% it is 1.6 sd away and the ratio was 1.5.
- **Over this month the 10% crash probability moved almost one for one with ATM vol** (correlation 0.997 across the 20 days). On its own it therefore adds little to a VIX-like vol so far; whether its skew part predicts anything needs a much longer series and the comparison with realized returns (Next steps).
- **Quality.** Under the checks now in the code, 6 of the 20 rows are flagged: 5 for an expiry with 5–18 parity strikes carrying 32–97% of the weight, and one (2026-12-09) for a parity rate of 50% on an expiry with 15 strikes and 3% of the weight; that row's probabilities are in line with the days around it. Stored rows keep the flags of the code that wrote them (9 rows flagged, including the rate-gap check described below).

One month of risk-neutral prices is a description, not a test of prediction.

**Timing, holidays and gaps.** GitHub Actions cron runs in UTC and often starts late, so the workflow ([`.github/workflows/daily.yml`](.github/workflows/daily.yml)) fires at 15:35, 15:50 and 16:05 New York in both summer (EDT, UTC−4) and winter (EST, UTC−5): six UTC times, three of which fall inside the window in any season. The script itself decides: outside 15:30–16:15 New York it does nothing; if the day already has a row it does nothing; otherwise it needs quotes and an SPX level less than an hour old. There is no holiday calendar: on a holiday the newest quote is from the previous session, and on an early-close day (13:00, options 13:15) it is more than two hours old at 15:35, so both are skipped by the same freshness test. Every in-window run that ends without a row (closed market, Yahoo failing three times, a fit that cannot be computed) is recorded with its reason in `data/skipped_days.csv`, one line per day; a later successful run that day removes the line. Rows that fail a quality check are still written, with `quality_ok = False` and the failed checks named in `quality_flags`: probability mass off by 0.5% or more, mean more than 30 bp from the forward, SVI error of 1 vol point or more, implied rate outside 2–7%, fewer than 20 strikes with both a call and a put on an expiry carrying at least a quarter of the 30-day weight, negative mass after interpolation, a 30-day point outside the two expiries (extrapolation; only when no expiry lies within 30 days), or any of these being NaN. Empty bid/ask quotes with fresh trade times count as a Yahoo failure and are retried, not as a closed market. Live data uses only PM-settled SPXW contracts, which settle at the 16:00 close that time to expiry is measured to; on third Fridays Yahoo's ^SPX chain also lists AM-settled SPX monthlies (on 2026-12-18: 676 SPX and 429 SPXW contracts), which settle at the open and are left out. If an expiry of the bracket lists no SPXW, the nearest SPXW expiry on the same side of 30 days is used instead and the row is flagged; SPX monthlies are never used in its place. On NYSE early-close days the market closes at 13:00 New York, so SPXW expiring then settle on the 13:00 close and time to expiry is measured to 13:00; the dates (2026-11-27, 2026-12-24, 2027-11-26, 2028-07-03, 2028-11-24) come from NYSE's calendar in `rnd/data.py` and must be extended when NYSE publishes later years. (The 2019 Cboe snapshot includes two such expiries, 2019-07-03 and 2019-11-29; its loader still measures them to 16:00, so the published 2019 numbers are unchanged.) The rate and strike-count limits were set on 2026-12-04 from the first six trading days (parity rates 4.0–6.3% with 1–2 month T-bills at 4.1–4.2%, rate gaps 26–91 bp, as few as 18 parity strikes); with that little data they are provisional. A third check, the two expiries' implied rates more than 100 bp apart, ran from 2026-12-04 to 2026-12-23 and was then removed: it flagged 7 of 14 rows and never caught a problem the 2–7% range missed (a 1-point rate error moves a 30-day discount factor by about 0.08%). Rows keep the checks of the code that wrote them (`code_sha`): before 2026-12-04, implied rate within 0–10% and no strike-count check.

**Run it yourself** (inside 15:30–16:15 New York on a trading day, otherwise it exits with a message): `python -m rnd.daily`. Tests, without network: `python tests/test_daily.py`.

## History: VIX and SKEW since 1990

**Why.** The daily series needs years and several crashes before it can test anything. Over its first 20 days, though, its 30-day crash probability was explained almost entirely by VIX, so VIX's history since 1990 can stand in for it. SKEW, Cboe's tail index computed from the same SPX options, is tested for what it adds beyond VIX. Code: [`rnd/history.py`](rnd/history.py); `python -m rnd.history download`, then `python -m rnd.history report`. The study window is fixed, 1990-01-02 to 2026-12-24: 9,273 days with a full 30-day window after them. Outcomes are defined as in the daily series: the S&P 500 close 30 calendar days later (the next close if that day is not a trading day), and the realized vol of daily log returns in between.

**Bridge: the daily series against VIX and SKEW** (20 days, VIX 15.7–28.3).

| Daily series | against | Result |
|---|---|---|
| 30-day ATM vol | VIX | correlation 0.98; VIX 4.3 points higher on average (it prices the whole smile) |
| P(drop > 10%) | VIX | R² 0.96; with SKEW added, 0.97 |
| P(drop > 2 sd) | VIX | R² 0.83 |
| Skewness of the density | skewness implied by SKEW (SKEW = 100 − 10·S) | correlation −0.13 |
| P(drop > 2 sd) | SKEW | correlation −0.75 |

The crash probability tracks VIX. SKEW is not a stand-in for the tail of the daily series and over these 20 days moved the other way: SKEW was high when VIX was low (correlation −0.74), while the daily tail, in standard deviations, was fatter when VIX was high. Both are risk-neutral and come from the same options; SKEW leans on the farthest puts, priced near the minimum tick, and the daily skewness on the SVI extrapolation (see Limits). Twenty days cannot say which is right. As the historical stand-in for the crash probability the study uses a lognormal with VIX as its vol: correlation 0.98 with the daily P(drop > 10%) and a median ratio of 0.96, but the daily series ran at 2.3 times the stand-in at VIX 15.7 and 0.72 times at VIX 28.3. VIX and SKEW are 16:15 closes; the daily snapshot is about an hour earlier.

**How often the S&P 500 really fell more than 10% in 30 days, by VIX on the first day.** Over all days: 1.81%, in 20 separate episodes (days more than 30 days apart start a new one; an episode spanning two buckets counts in each).

| VIX | Days | Fell > 10% | Episodes | Option-implied (stand-in) | Implied / real |
|---|---|---|---|---|---|
| < 15 | 2,960 | 0.20% | 1 | 0.28% | 1.4 |
| 15–20 | 2,884 | 1.14% | 11 | 1.87% | 1.6 |
| 20–25 | 1,822 | 3.13% | 13 | 5.31% | 1.7 |
| 25–30 | 870 | 2.41% | 7 | 9.44% | 3.9 |
| 30–40 | 529 | 5.10% | 4 | 14.60% | 2.9 |
| > 40 | 208 | 11.54% | 3 | 24.84% | 2.2 |

**Does SKEW add anything to VIX?** Regressions of the next 30 days on today's VIX, and on VIX and SKEW; Newey-West t-statistics with 21 lags, because windows starting on consecutive days share 29 days. "Without crises" drops every day whose window touches 2008-09-01 to 2009-03-31 or 2020-02-15 to 2020-04-30.

| Next 30 days | Sample | VIX coefficient (t) | R², VIX | R², VIX + SKEW | SKEW, per 10 points (t) |
|---|---|---|---|---|---|
| Realized vol, vol points | all, 9,273 days | 0.88 (15.9) | 0.516 | 0.516 | −0.02 (−0.09) |
| Realized vol, vol points | without crises, 9,032 | 0.76 (23.0) | 0.484 | 0.484 | −0.06 (−0.38) |
| Fell > 10% (0 or 1) | all | 0.0025 (3.2) | 0.021 | 0.022 | −0.0009 (−0.37) |
| Fell > 10% (0 or 1) | without crises | 0.0012 (2.4) | 0.005 | 0.005 | −0.0014 (−0.90) |

Out of sample, forecasting each day from 2000 with models refitted every 21 days on outcomes already known, adding SKEW made forecasts slightly worse: out-of-sample R² over VIX alone −0.0077 for realized vol and −0.0030 for the crash indicator (the Brier skill score).

**What this says.**
- **VIX predicts realized vol well** (R² 0.52) **and crashes weakly but significantly**: each VIX point adds 0.25 percentage points to the chance of a 10% fall (t 3.2), from 0.2% of days below VIX 15 to 11.5% above 40. Crashes are rare, so R² stays at 0.02.
- **Options overprice crashes**, by 2.2 times overall (95% interval 1.5–3.7) and by 1.4 to 3.9 times across VIX buckets on the stand-in. That is the crash-insurance premium (risk-neutral, not real-world). Bucket by bucket the evidence is weaker than the point estimates suggest: below VIX 20 the interval includes 1 (Robustness). Taken at face value, the bridge puts the daily series' own probability at roughly three times the real frequency at both ends (2.3 × 0.28% against 0.20% below VIX 15; 0.72 × 9.44% against 2.41% at 25–30), an extrapolation from 20 days.
- **SKEW adds nothing beyond VIX**: not for vol, not for crashes, not without the crises, not out of sample. Whatever SKEW measures about the far left tail, it did not help forecast the next 30 days in 1990–2026.

Caveats: 20 crash episodes in 35 years is a small number, and the bucket rates rest on a handful each; the stand-in is a lognormal on VIX, not the daily series' density; one month of the daily series is the whole bridge. The tables are summary statistics; the Cboe and Yahoo series themselves are not in this repository (Data sources and licences).

### Robustness

Code: [`rnd/robust.py`](rnd/robust.py); `python -m rnd.robust` after `python -m rnd.history download`. Same 9,273 days.

**Other thresholds, and a logit.** Crash = a 30-day fall of more than 5%, 10% or 15%, each against the stand-in at the same threshold; t-statistics of VIX and SKEW together for the crash indicator, in the linear model above and in a logit (Newey-West errors, 21 lags, in both).

| Fall of more than | Frequency | Episodes | Stand-in | Stand-in / frequency | VIX t, linear / logit | SKEW t, linear / logit |
|---|---|---|---|---|---|---|
| 5% | 8.71% | 66 | 16.99% | 1.9 | 4.04 / 4.91 | −0.01 / −0.09 |
| 10% | 1.81% | 20 | 3.99% | 2.2 | 3.20 / 6.03 | −0.37 / −0.60 |
| 15% | 0.68% | 7 | 0.95% | 1.4 | 2.29 / 5.92 | −0.00 / −0.22 |

**Intervals for the overpricing ratio** (10% falls), from a moving-block bootstrap with 10,000 resamples and a fixed seed: 21-day blocks as pre-registered for H1, and 126-day blocks because crashes cluster for months.

| VIX | Days | Stand-in / frequency | 95% interval, 21-day blocks | 95% interval, 126-day blocks |
|---|---|---|---|---|
| < 15 | 2,960 | 1.4 | 0.4 – ∞ | 0.4 – ∞ |
| 15–20 | 2,884 | 1.6 | 0.9 – 4.7 | 0.8 – 5.6 |
| 20–25 | 1,822 | 1.7 | 1.0 – 3.7 | 1.0 – 3.7 |
| 25–30 | 870 | 3.9 | 2.0 – 14.2 | 1.6 – 21.6 |
| 30–40 | 529 | 2.9 | 1.4 – 16.0 | 1.2 – 21.9 |
| > 40 | 208 | 2.2 | 1.1 – 11.7 | 1.4 – ∞ |
| All | 9,273 | 2.2 | 1.5 – 3.7 | 1.5 – 4.0 |

An upper bound of ∞ means some resamples held no crash in that bucket.

**By decade** (by the day the 30-day window starts):

| Period | Days | Frequency (> 10%) | Episodes | Stand-in / frequency | VIX t, realized vol | SKEW t, realized vol | SKEW t, crash |
|---|---|---|---|---|---|---|---|
| 1990s | 2,523 | 0.32% | 2 | 10.4 | 11.22 | −1.08 | 1.30 |
| 2000s | 2,505 | 4.07% | 10 | 1.4 | 10.16 | −1.43 | −0.11 |
| 2010s | 2,512 | 0.76% | 3 | 3.2 | 13.13 | 0.32 | −1.03 |
| 2020s | 1,733 | 2.25% | 5 | 2.0 | 5.37 | −2.06 | −1.66 |

**What holds and what does not.**
- **SKEW adds nothing, robustly:** not at 5%, 10% or 15%, not in a logit (|t| ≤ 0.60), and in no decade for crashes. Of the eight decade-level t-statistics one passes 1.96 (−2.06, realized vol in the 2020s), about what chance gives across eight tests, and with the sign opposite to a warning: a higher SKEW came before calmer markets.
- **VIX's signal holds** at every threshold, in the logit, and for realized vol in every decade.
- **Overpricing holds overall** (2.2, interval 1.5–3.7 or 1.5–4.0) and at every threshold, **but not bucket by bucket below VIX 20,** where the intervals include 1; it is clearest at VIX 25–40. It also moves a lot by decade, from 1.4 in the 2000s, the decade with half of all crash episodes, to 10.4 in the calm 1990s.

### A real density: the Minneapolis Fed's, 2007–2026

**Why.** The stand-in above is a lognormal on VIX, so it has no shape, and SKEW is an index, not a density. The Federal Reserve Bank of Minneapolis publishes weekly statistics of S&P 500 densities derived from option prices (a smile fitted to SPX option trades, then Breeden-Litzenberger), 6 and 12 months out, since January 2007: the mean, sd and skewness of the log return and the probability of a large decline. That allows the same two questions on a real density: does it overprice falls, and does its shape (skew) add anything beyond its variance? Code: [`rnd/fed.py`](rnd/fed.py); `python -m rnd.fed download`, then `python -m rnd.fed report`. Weeks up to 2026-11-18, outcomes up to 2026-12-24.

**What the Fed's probability means.** Its "large decline" (`prDec`, labelled −20) is a log return below −0.20, a price fall of 18.1%, not 20%: in all 1,667 weeks of the two series the 10th percentile lies below −0.20 exactly when that probability exceeds 10%, while against ln 0.8 (a 20% price fall) 200 weeks disagree. So a fall here is a log return below −0.20 from the week's close to the close 183 days (6 months) or 365 days later. One 12-month week labelled as 6 months (2013-03-07) is dropped.

| 6 months ahead, by tercile of the Fed's probability | Weeks | Fed probability | Fell | Episodes | Fed / fell |
|---|---|---|---|---|---|
| Low | 271 | 4.13% | 0.00% | 0 | – |
| Middle | 271 | 6.63% | 1.11% | 2 | 6.0 |
| High | 271 | 12.24% | 5.54% | 2 | 2.2 |
| All | 813 | 7.67% | 2.21% | 3 | 3.5 |

The three episodes are windows starting in April 2008, September 2019 (ending in the March 2020 fall) and December 2021. Twelve months ahead: 786 weeks, Fed probability 13.16% against 3.82% of weeks that fell, ratio 3.4, two episodes (2007–2008 and 2021–2022).

| Outcome | Base predictor | Coefficient (t) | R², base | R², base + skew | Skew (t) |
|---|---|---|---|---|---|
| Realized vol, next 6 months | Fed sd, annualized | 0.55 (3.4) | 0.131 | 0.152 | 6.4 (1.13) |
| Fell, next 6 months (0 or 1) | Lognormal probability from the Fed's mean and sd | 0.26 (1.4) | 0.010 | 0.028 | 0.10 (0.73) |
| Realized vol, next 12 months | Fed sd, annualized | 0.38 (1.9) | 0.058 | 0.132 | 12.0 (1.61) |
| Fell, next 12 months (0 or 1) | Lognormal probability from the Fed's mean and sd | 0.32 (1.4) | 0.012 | 0.079 | 0.28 (1.31) |

Newey-West errors with 26 (6 months) and 52 (12 months) weekly lags, as the windows overlap.

**What this says.**
- **Overpricing holds on a real density:** 3.5 times at 6 months and 3.4 at 12, the same order as the VIX stand-in at 30 days (2.2 overall), but resting on three and two episodes.
- **The density's sd carries what VIX carries:** at 6 months the two correlate at 0.94, and VIX alone explains 6-month realized vol about as well (R² 0.139 against 0.131).
- **Its skew adds nothing significant,** for vol or falls, at either horizon (|t| ≤ 1.61), as with SKEW at 30 days. Skew does change the probability itself: at 6 months the Fed's 7.67% compares with 6.50% for a lognormal with the same mean and sd.
- **Six months is too far to forecast much:** R² 0.13, against 0.52 for VIX over 30 days.

Caveats: the windows overlap and there are three episodes, so the falls column is close to anecdotal. The Fed's 6-month density uses the listed expiry nearest 6 months (5 to 7 months away for quarterly expiries, by its methodology note), while outcomes are measured at exactly 183 days. The tables are summary statistics; the Fed's file is not in this repository. What is known in the literature and what is new here: [`docs/literature.md`](docs/literature.md).

## Pre-registered test of the daily series

Written on 2026-12-27, before the data exist, so that the eventual test cannot be fitted to them. The analysis code does not exist yet; when it is written it must follow these definitions, and any departure will be reported as one.

**Data.** All rows of `data/daily_crash_prob.csv` from 2026-11-24 on; the same test on rows with `quality_ok = True` only is reported next to it. Outcomes as in History: the S&P 500 close 30 calendar days after the row's date (the next close if that is not a trading day), a fall of more than 10% as the crash, the realized vol of daily log returns in between; S&P 500 and VIX closes from the same sources. The stand-in is `lognormal_drop_prob` of that day's VIX close.

**When.** First at 500 rows with a full 30-day outcome (around the end of 2028) if they contain at least 3 crash episodes (defined as in History). With fewer, H1 and H4 are tested then, and H2 and H3 at every further 250 rows until there are 3 episodes.

**Hypotheses.**
- **H1, overpricing.** The mean of `p_drop10_market` exceeds the frequency of crashes. Ratio of the two with a 95% interval from a moving-block bootstrap (21-day blocks, 10,000 resamples); supported if the interval lies above 1. Expected from History: roughly 3.
- **H2, the question of this project.** The daily crash probability forecasts crashes at least as well as the stand-in. Both are raw probabilities, so nothing is fitted: Brier scores compared by a Diebold-Mariano test on the daily loss difference with Newey-West errors (21 lags). Better if t > 1.96, worse if t < −1.96, otherwise no difference.
- **H3, tail beyond VIX.** The part of `p_drop10_market` that VIX does not explain (the residual of a regression on VIX) adds nothing to forecasting realized vol or crashes: Newey-West t of the residual in a regression on VIX and the residual, |t| < 1.96. Expected from SKEW's result in History.
- **H4, volatility.** The daily `atm_vol_30d` forecasts realized vol as well as VIX: out-of-sample squared errors of the two one-variable regressions (refitted every 21 days on known outcomes, from row 250), compared by the same Diebold-Mariano test.

## How to run

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python tests/data/download.py                                           # 2019 Cboe snapshot for --csv
python -m rnd --demo                                                    # known truth
python -m rnd --csv tests/data/spxw_20190626.csv --expiry 2019-07-26    # real quotes, offline
python -m rnd --csv tests/data/spxw_20190626.csv --surface --out surface.png  # implied vol surface
python -m rnd ^SPX                                                      # live, first expiry ≥ 30 days
python -m rnd ^SPX --expiry 2026-12-18
python -m rnd ^SPX --surface --out surface_live.png
```

Output: forward, ATM vol, skew, excess kurtosis, the market's probability of a 2-standard-deviation drop versus the lognormal (Black-Scholes) answer, and the chart. `--csv` reads any file in Cboe's end-of-day format.

Live data comes from Yahoo Finance (free, via yfinance). Run it during US market hours: 9:30–16:00 New York, which is 18:30–01:00 Almaty, or 19:30–02:00 after US clocks change on Nov 1. Outside those hours Yahoo still shows the last session's quotes: on a Saturday, 97–99% of contracts were two-sided and put-call parity on them gave a discount factor of 1.018. So the loader times the quotes by the newest trade in the chain (which also accounts for Yahoo's ~15-minute delay) and stops with a clear message if that trade is more than an hour old.

**Reproduce.** `bash reproduce.sh` downloads the 2019 snapshot, runs the tests and regenerates `demo.png`, `spx_2019.png` and `surface.png` (the two live charts depend on the day's quotes).

## Tests

`python tests/test_rnd.py`: 18 tests, about 65 seconds on a MacBook Air (M-series); most of it is the 27-expiry surface fit. `python tests/test_daily.py`: 24 tests of the daily snapshot on simulated Yahoo data, without network, about 11 seconds. `python tests/test_history.py`: 11 tests of the VIX/SKEW study on synthetic data with known answers (outcome dates, realized vol, Newey-West errors, no look-ahead out of sample), under a second. `python tests/test_fed.py`: 7 tests of the Minneapolis Fed study (parsing, the −0.20 log threshold, outcome dates, calibration, a skew that should not matter), under a second. `python tests/test_robust.py`: 5 tests of the robustness checks (the logit against direct maximization, bootstrap blocks and intervals, thresholds, decades), under a second. Every test checks a known answer or a no-arbitrage fact: the Heston reference, parity, density recovery from noisy quotes, all 27 real expiries, the live loader on simulated Yahoo data (stale quotes, closed market), the surface's calendar no-arbitrage, and the CLI. GitHub Actions runs them on every push with Python 3.12 and 3.13.

## Limits

- **Risk-neutral, not real-world.** These probabilities include the price investors pay for crash insurance, so they overstate how often crashes actually happen.
- **SVI has one hump.** It can't represent a bimodal distribution, such as a single stock into earnings or a binary event.
- **Far wings at the minimum tick.** Options priced at $0.05–0.20 carry implied vol inflated by the tick floor. The arbitrage-free fit sits up to ~3 vol pts below them (right edge of the smile above); the density there is extrapolation.
- **Use ^SPX, not SPY.** SPX options are European; SPY options are American, which slightly biases parity and prices.
- **Yahoo data is delayed**, and Yahoo keeps showing the last bid/ask of contracts that stopped trading. On live SPX those were up to 1,549 points off put-call parity and pushed the implied rate to 38%, so the loader drops quotes not traded in 30 days.
- **Skew and kurtosis lean on the extrapolated tail.** They are moments of the whole density, including the far left wing beyond the last quote, so read them as model-dependent. The crash probability and the smile are better pinned by quotes.
- **Short expiries can have few strikes on Yahoo.** The 1-month live chain above had only 12 strikes with both a call and a put, so its implied rate is noisy (about ±2 points).
- **Each expiry gets its own discount factor.** It comes from that expiry's put-call parity, so few strikes can make it absurd: 50% on 2026-12-09, from 15 strikes. The two expiries of the 30-day bracket are 1–4 days apart, so one rate taken from the expiry with more strikes would be more robust. It is not done: in the first month no such outlier fell on an expiry with a quarter or more of the weight, and changing the method would break the series (quotes are not stored, so old rows cannot be recomputed). Outliers are flagged instead.
- **Short history.** The live result above is a single snapshot; the daily series covers one month so far.

## Data sources and licences

- **Cboe SPXW quotes, 2019-06-26 15:45 snapshot** (Cboe DataShop "Option EOD Summary" format), as published in the open-source [volkit](https://github.com/sitmo/volkit) project. volkit's code is BSD 3-Clause; the quotes are Cboe market data and volkit states no Cboe licence for them, so this repository does not include them: [`tests/data/download.py`](tests/data/download.py) fetches the file from volkit at a pinned commit and checks its SHA-256.
- **Yahoo Finance** option chains via [yfinance](https://github.com/ranaroussi/yfinance), fetched at run time and never stored here. yfinance's own README notes that the Yahoo Finance API is intended for personal use only and points to [Yahoo's terms of use](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html); only charts and summary numbers derived from it are in this repository, including the daily CSV files in `data/`.
- **U.S. Treasury daily bill rates** (public domain), quoted in the live result table.
- **Cboe VIX and SKEW daily closes** since 1990, from Cboe's historical data files, fetched by `python -m rnd.history download` into `data/external/` (git-ignored). Cboe's [terms](https://www.cboe.com/terms) allow one copy for personal non-commercial use and forbid republishing without Cboe's consent, so only summary statistics derived from them are here. The S&P 500 closes for the same study come from Yahoo Finance (`^GSPC`, via yfinance) on the same terms as above.
- **Federal Reserve Bank of Minneapolis, [market-based probabilities](https://www.minneapolisfed.org/banking/current-and-historical-market-based-probabilities)**: weekly statistics of S&P 500 option-implied densities since 2007, fetched by `python -m rnd.fed download` into `data/external/` (git-ignored). The Bank's [disclaimer](https://www.minneapolisfed.org/site-information/disclaimer) allows use "for research and informational purposes only" and does not mention redistribution, so only summary statistics derived from it are here.

## License

Code: [MIT](LICENSE), © 2026 Bliyev Aidan. The data sources above keep their own terms.

## References

- Breeden, D. T. and Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. *Journal of Business*, 51(4), 621–651.
- Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization with application to the valuation of volatility derivatives. Global Derivatives & Risk Management, Madrid.
- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance*, 14(1), 59–71.
- Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes. *Mathematical Finance*, 14(3), 469–480.
- Cboe. [*Volatility Index Methodology: Cboe Volatility Index*](https://cdn.cboe.com/resources/indices/governance/Volatility_Index_Methodology_Cboe_Volatility_Index.pdf) (30 Day Bracket, constant 30-day maturity).
- Bevilacqua, M. and Tunaru, R. (2021). The SKEW index: Extracting what has been left. *Journal of Financial Stability*, 53, 100816.
- Federal Reserve Bank of Minneapolis. [*Methodology for Estimating Market Probability Density Functions*](https://www.minneapolisfed.org/-/media/files/banking/mpd/methodology.pdf).
- Shimko, D. (1993). Bounds of probability. *Risk*, 6(4), 33–37.
- Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with applications to bond and currency options. *Review of Financial Studies*, 6(2), 327–343.

## Next steps

1. **Fear index:** daily collection has run since 2026-11-24 (first month in Daily data), and VIX and SKEW since 1990 stand in for it (History). Once the daily series is long enough, test it on its own against realized 30-day returns.
2. **Implied vs realized:** compare the density's vol with realized vol.
