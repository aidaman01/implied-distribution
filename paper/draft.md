---
title: "Tail Shape Beyond Volatility: SKEW, Option-Implied Densities and S&P 500 Crashes, 1990–2026"
author: "Aidan Bliyev, Independent researcher"
date: "Draft, 29 December 2026"
---

# Abstract

Index option prices put a fatter left tail on the S&P 500 than a lognormal with the same volatility. Does that extra tail, its shape beyond volatility, forecast real crashes or volatility? I answer in three ways. Over 1990–2026 Cboe's SKEW index adds nothing to VIX in forecasting 30-day realized volatility or falls of more than 10%: not in sample (SKEW t-statistic −0.09 and −0.37), not out of sample, not at 5% or 15% thresholds, not in a logit and not decade by decade. On weekly option-implied densities published by the Federal Reserve Bank of Minneapolis since 2007, the density's skewness adds nothing to its own standard deviation at 6- and 12-month horizons (|t| ≤ 1.61). The risk-neutral probability of a 10% fall exceeds its realized frequency 2.2 times (95% block-bootstrap interval 1.5–3.7), clearly above VIX 25 but not distinguishably from one below VIX 20. Finally, I describe an open, automatically collected daily series of 30-day arbitrage-free densities from free data, and pre-register the test it will allow.

**Keywords:** risk-neutral density, implied skewness, SKEW index, VIX, crash risk, pre-registration

**JEL:** G13, G14, G17

# 1. Introduction

The S&P 500 options market prices crashes. A 30-day put two standard deviations below the forward is regularly priced as if the fall were about twice as likely as a lognormal with the same at-the-money volatility would say. In the first month of the daily series described here the ratio was 1.9–2.2 on every day. That gap, the left-tail shape beyond volatility, is what option-implied skewness measures and what Cboe's SKEW index was designed to summarize. Whether the gap carries information about the future, rather than only the price of insurance against it, is the question of this paper.

The question has two parts. The first is calibration: do the risk-neutral crash probabilities overstate how often crashes happen, and by how much? A large literature documents a premium for crash risk in index options (Bollerslev and Todorov, 2011; Andersen, Fusari and Todorov, 2015), so a ratio above one is expected; its size and its stability across volatility regimes are less settled in a form that is easy to read. The second is incremental information: given volatility, does the shape of the tail help forecast what follows? Implied volatility forecasts realized volatility, if with a bias (Canina and Figlewski, 1993; Christensen and Prabhala, 1998). For implied skewness the evidence is mixed. Bevilacqua and Tunaru (2021) find that the put-only component of an implied-skewness index predicts downturns and recessions, while the total index loses its predictive power in their robustness checks; their controls are other tail-risk measures, not VIX.

This paper contributes three things.

1. **SKEW against VIX, directly, over 35 years.** On 9,273 days from 1990 to 2026, with 30-day outcomes defined exactly as the option horizon (the index close 30 calendar days later), SKEW adds nothing to VIX for realized volatility or for falls of more than 10%. The result holds out of sample, at 5% and 15% thresholds, in a logit, without the 2008 and 2020 crises, and within each decade.
2. **The same question on real densities.** The Federal Reserve Bank of Minneapolis publishes weekly statistics of S&P 500 option-implied densities since 2007. Their skewness adds nothing significant to their standard deviation for 6- and 12-month realized volatility or falls. Along the way, the published "20% decline" probability turns out to refer to a log return below −0.20, a price fall of 18.1%; the outcomes here are defined to match.
3. **An open daily series and a pre-registered test.** A pipeline builds an arbitrage-free 30-day density from free SPX option quotes once per trading day, interpolated to a constant 30-day maturity as the VIX is, and has collected since 24 November 2026. Its first month and its relation to VIX and SKEW are reported, and the hypotheses its future data will test were fixed and published before the data exist.

The main results are negative or qualified. The overpricing of crashes is clear on average, 2.2 times, but is not distinguishable from one below VIX 20 and varies from 1.4 to 10.4 across decades. Tail shape, measured either by SKEW or by a density's own skewness, did not forecast crashes or volatility beyond volatility itself. The daily series' 30-day crash probability tracked VIX almost one for one in its first month (R² 0.96), while SKEW moved in the opposite direction from its tail.

# 2. Related literature

**Densities from option prices.** Breeden and Litzenberger (1978) show that the risk-neutral density is the second derivative of the call price in the strike. Applied directly to quotes, finite differences give negative densities; practical estimators first fit a smooth implied-volatility curve. Shimko (1993) fits a quadratic in strike, the basis of the Minneapolis Fed's procedure. This paper uses the SVI parameterization (Gatheral, 2004) with the no-arbitrage conditions of Gatheral and Jacquier (2014) and Lee's (2004) moment bound on the wings. Figlewski (2010) discusses the choices involved, notably the treatment of the tails beyond the last traded strikes.

**Crash risk premia.** Bollerslev and Todorov (2011) estimate that compensation for rare events accounts for a large part of the equity and variance risk premia. Andersen, Fusari and Todorov (2015) find a left-tail factor in index options that is not spanned by volatility and that predicts future market returns, while volatility predicts future risk but not returns. Bliss and Panigirtzoglou (2004) evaluate option-implied densities against outcomes and use the gap to estimate risk aversion. The ratios reported here are a model-free description of the same premium at a 30-day horizon.

**Implied skewness and SKEW.** Bakshi, Kapadia and Madan (2003) give the model-free implied skewness on which SKEW is built. Bevilacqua and Tunaru (2021) split an implied-skewness index into call and put components over 1996–2017 and find that the put component predicts downturns (monthly returns of −5% or worse) and recessions up to a year ahead, controlling for TAIL (Kelly and Jiang, 2014) and other tail-risk measures; the total index loses its predictive power when principal components of many predictors are added. This paper complements theirs: it controls for VIX, uses 1990–2026, matches the outcome horizon to the option horizon, and tests out of sample.

**Pre-registration.** Pre-registration and pre-results review are established in medicine and psychology and have reached economics, for example at the *Journal of Development Economics*; they are rare in empirical finance. The daily series here is pre-registered because its test lies years ahead and its hypotheses can be fixed before any outcome is seen.

# 3. Data

**VIX and SKEW.** Daily closes from Cboe's historical files, 2 January 1990 to 24 December 2026. Cboe's terms allow a personal copy but not republication, so only summary statistics appear here; the code downloads the files.

**S&P 500.** Daily closes of the index (^GSPC) from Yahoo Finance over the same period.

**Minneapolis Fed densities.** Weekly statistics of S&P 500 option-implied densities 6 and 12 months out, 12 January 2007 to 18 November 2026, 834 weeks each: mean, standard deviation and skewness of the log return, the 10th, 50th and 90th percentiles, and the probability of a large decline. Per the Bank's methodology note, the densities are built from SPX option trades with positive volume over a five-day window, a curve fitted to implied volatility in the strike (a variation of Shimko, 1993) and Breeden–Litzenberger. One 12-month week labelled as 6 months (7 March 2013) is dropped.

The Fed's large-decline probability is labelled −20. In all 1,667 weeks of the two series, the 10th percentile lies below −0.20 exactly when that probability exceeds 10%; against ln 0.8 = −0.223, the log return of a 20% price fall, 200 weeks disagree. The probability therefore refers to a log return below −0.20, a price fall of 18.1%, and the outcomes below use that threshold.

**The daily series.** One snapshot per trading day of the ^SPX option chain on Yahoo Finance, at about 15:45 New York, PM-settled SPXW contracts only, from 24 November 2026. Section 4.3 describes its construction.

# 4. Method

## 4.1 Outcomes

For each day *t*, the outcome window ends at the index close 30 calendar days later, or at the next close if that day is not a trading day. A crash is a fall of the close-to-close return of more than 10% (5% and 15% as robustness); realized volatility is $100\sqrt{252 \cdot \overline{r^2}}$ over the daily log returns in the window. These are terminal outcomes, matching what an option with 30 days to expiry pays on; a path that falls 12% and recovers by day 30 is not a crash. For the Fed densities the horizons are 183 and 365 days, and a crash is a log return below −0.20.

Crash days cluster. An episode starts at a crash day more than one horizon after the previous one, and the number of episodes is reported beside every frequency.

## 4.2 The VIX stand-in

VIX has no density. As a stand-in for the 30-day risk-neutral crash probability, I use a lognormal with VIX as its volatility and the forward at spot: $p_t = \Phi\left(\ln 0.9 / (\sigma_t\sqrt{T}) + \sigma_t\sqrt{T}/2\right)$ with $\sigma_t = \mathrm{VIX}_t/100$ and $T = 30/365$. Because VIX prices the whole smile it exceeds at-the-money volatility; in the daily series it was 4.3 points higher on average and the stand-in had a median ratio of 0.96 to the series' own probability, with correlation 0.98 (Section 5.5).

## 4.3 The daily 30-day density

Each snapshot follows Cboe's 30-day bracket: the last expiry at most 30 days away and the first after it. For each, the forward and the discount factor come from put-call parity on strikes with both quotes; implied volatilities from Black-76 on out-of-the-money mid quotes; an SVI smile is fitted with a penalty on Durrleman's butterfly condition and Lee's wing bound, the second expiry also with a penalty against calendar arbitrage relative to the first. Total implied variance $w = \sigma^2 T$ is interpolated linearly in time to exactly 30 days at each log-moneyness, as in the VIX, and the forward and discount factor in logs. The density is the discounted second derivative of the call price on a grid 16 standard deviations wide.

On a Heston model with known density, the recovered density is within 1.8–1.9% total variation over five noise seeds. On all 27 expiries of a Cboe snapshot of 26 June 2019, the density integrates to one and its mean equals the forward within 0.6 basis points. Each daily row records quality checks (probability mass, mean against forward, SVI error, implied rate, number of parity strikes, negative mass, extrapolation) and the code version that wrote it; failed rows are kept and flagged.

## 4.4 Inference

Thirty-day windows overlap, so regressions use Newey and West (1987) errors with 21 lags (26 and 52 weekly lags for the Fed's 6- and 12-month horizons). Out-of-sample forecasts start in January 2000; every 21 days both models are refitted on the days whose outcome was already known, and the out-of-sample R² of the larger model over the smaller is reported (for the crash indicator this is the Brier skill score). Intervals for the overpricing ratio come from a moving-block bootstrap (Künsch, 1989) with 10,000 resamples and blocks of 21 and 126 trading days. Whole blocks of consecutive days are resampled before they are split by VIX bucket, so a crash stays with the days around it.

# 5. Results

## 5.1 How often crashes happen, against what options price

Across all 9,273 days, the S&P 500 fell more than 10% over the next 30 days on 1.81% of days, in 20 episodes; the stand-in averaged 3.99%. Table 1 splits the sample by VIX on the first day.

*Table 1. Falls of more than 10% over 30 days, by VIX, 1990–2026. Interval: 95%, moving-block bootstrap, 10,000 resamples.*

| VIX | Days | Fell > 10% | Episodes | Stand-in | Stand-in / frequency | Interval, 21-day blocks | Interval, 126-day blocks |
|---|---|---|---|---|---|---|---|
| < 15 | 2,960 | 0.20% | 1 | 0.28% | 1.4 | 0.4 – ∞ | 0.4 – ∞ |
| 15–20 | 2,884 | 1.14% | 11 | 1.87% | 1.6 | 0.9 – 4.7 | 0.8 – 5.6 |
| 20–25 | 1,822 | 3.13% | 13 | 5.31% | 1.7 | 1.0 – 3.7 | 1.0 – 3.7 |
| 25–30 | 870 | 2.41% | 7 | 9.44% | 3.9 | 2.0 – 14.2 | 1.6 – 21.6 |
| 30–40 | 529 | 5.10% | 4 | 14.60% | 2.9 | 1.4 – 16.0 | 1.2 – 21.9 |
| > 40 | 208 | 11.54% | 3 | 24.84% | 2.2 | 1.1 – 11.7 | 1.4 – ∞ |
| All | 9,273 | 1.81% | 20 | 3.99% | 2.2 | 1.5 – 3.7 | 1.5 – 4.0 |

*An episode spanning two buckets counts in each. An upper bound of ∞ means some resamples held no crash in the bucket.*

Crash frequency rises steeply with VIX, from 0.20% below 15 to 11.5% above 40. The stand-in exceeds the frequency in every bucket, but the interval excludes one under both block lengths only from VIX 25 up. At 20–25 the lower bound is 1.02 with monthly blocks and 0.99 with half-year blocks; below 20, where crashes are rare, the data cannot distinguish the stand-in from a fair forecast. Overall the ratio is 2.2 with an interval of 1.5–3.7, or 1.5–4.0 with half-year blocks.

## 5.2 Does SKEW add to VIX?

*Table 2. Next 30 days on VIX, and on VIX and SKEW. Newey-West t-statistics, 21 lags. "Without crises" drops every day whose window touches 1 September 2008 – 31 March 2009 or 15 February – 30 April 2020.*

| Outcome | Sample | Days | VIX coefficient (t) | R², VIX | R², VIX + SKEW | SKEW per 10 points (t) |
|---|---|---|---|---|---|---|
| Realized volatility | All | 9,273 | 0.88 (15.9) | 0.516 | 0.516 | −0.02 (−0.09) |
| Realized volatility | Without crises | 9,032 | 0.76 (23.0) | 0.484 | 0.484 | −0.06 (−0.38) |
| Fell > 10% (0/1) | All | 9,273 | 0.0025 (3.2) | 0.021 | 0.022 | −0.0009 (−0.37) |
| Fell > 10% (0/1) | Without crises | 9,032 | 0.0012 (2.4) | 0.005 | 0.005 | −0.0014 (−0.90) |

VIX explains half of the variation in the next month's realized volatility and forecasts crashes weakly but significantly: each VIX point adds 0.25 percentage points to the probability of a 10% fall. SKEW adds nothing to either. Out of sample, from January 2000, adding SKEW made forecasts slightly worse: out-of-sample R² over VIX alone of −0.0077 for realized volatility and −0.0030 for the crash indicator.

## 5.3 Robustness

*Table 3. Other thresholds and a logit. t-statistics of VIX and SKEW in the same regression for the crash indicator; Newey-West errors, 21 lags, in both models.*

| Fall of more than | Frequency | Episodes | Stand-in | Stand-in / frequency | VIX t, linear / logit | SKEW t, linear / logit |
|---|---|---|---|---|---|---|
| 5% | 8.71% | 66 | 16.99% | 1.9 | 4.04 / 4.91 | −0.01 / −0.09 |
| 10% | 1.81% | 20 | 3.99% | 2.2 | 3.20 / 6.03 | −0.37 / −0.60 |
| 15% | 0.68% | 7 | 0.95% | 1.4 | 2.29 / 5.92 | −0.00 / −0.22 |

*Table 4. By decade of the window's first day.*

| Period | Days | Fell > 10% | Episodes | Stand-in / frequency | VIX t, realized vol | SKEW t, realized vol | SKEW t, crash |
|---|---|---|---|---|---|---|---|
| 1990s | 2,523 | 0.32% | 2 | 10.4 | 11.22 | −1.08 | 1.30 |
| 2000s | 2,505 | 4.07% | 10 | 1.4 | 10.16 | −1.43 | −0.11 |
| 2010s | 2,512 | 0.76% | 3 | 3.2 | 13.13 | 0.32 | −1.03 |
| 2020s | 1,733 | 2.25% | 5 | 2.0 | 5.37 | −2.06 | −1.66 |

SKEW's irrelevance holds at every threshold and in the logit (|t| ≤ 0.60). Of the eight decade-level SKEW t-statistics one exceeds 1.96 in absolute value, about what chance gives across eight tests, and its sign is the opposite of a warning: a higher SKEW preceded calmer months in the 2020s. VIX remains significant for crashes at every threshold and for realized volatility in every decade. The overpricing ratio holds at every threshold but moves with the sample: 1.4 in the 2000s, the decade with half of all crash episodes, against 10.4 in the 1990s, which had two.

## 5.4 Real densities: the Minneapolis Fed, 2007–2026

The VIX stand-in has no shape by construction, and SKEW is an index rather than a density. The Fed's densities allow the shape question to be asked of a density directly.

*Table 5. Falls over the next 6 months (log return below −0.20), by tercile of the Fed's probability.*

| Tercile | Weeks | Fed probability | Fell | Episodes | Fed / fell |
|---|---|---|---|---|---|
| Low | 271 | 4.13% | 0.00% | 0 | – |
| Middle | 271 | 6.63% | 1.11% | 2 | 6.0 |
| High | 271 | 12.24% | 5.54% | 2 | 2.2 |
| All | 813 | 7.67% | 2.21% | 3 | 3.5 |

The three episodes are windows starting in April 2008, September 2019 (ending in the fall of March 2020) and December 2021. At 12 months, the Fed's probability averaged 13.16% against a frequency of 3.82% over 786 weeks, a ratio of 3.4, in two episodes (2007–2008 and 2021–2022).

*Table 6. Does the density's skewness add to its standard deviation? Newey-West errors, 26 and 52 weekly lags.*

| Outcome | Base predictor | Coefficient (t) | R², base | R², base + skewness | Skewness (t) |
|---|---|---|---|---|---|
| Realized vol, 6 months | Fed sd, annualized | 0.55 (3.4) | 0.131 | 0.152 | 6.4 (1.13) |
| Fell, 6 months | Lognormal probability from the Fed's mean and sd | 0.26 (1.4) | 0.010 | 0.028 | 0.10 (0.73) |
| Realized vol, 12 months | Fed sd, annualized | 0.38 (1.9) | 0.058 | 0.132 | 12.0 (1.61) |
| Fell, 12 months | Lognormal probability from the Fed's mean and sd | 0.32 (1.4) | 0.012 | 0.079 | 0.28 (1.31) |

The Fed's 6-month standard deviation correlates 0.94 with VIX, and VIX alone explains 6-month realized volatility about as well (R² 0.139 against 0.131). Skewness adds nothing significant at either horizon, for volatility or for falls. It does change the probability itself: at 6 months the Fed's probability averaged 7.67%, against 6.50% for a lognormal with the density's own mean and standard deviation. The shape is priced; it does not forecast.

## 5.5 The daily series: first month and bridge

Over its first 20 trading days (24 November – 23 December 2026, S&P 500 between 6,940 and 7,422, 30-day at-the-money volatility 12.6–22.3%), the series priced a 2-standard-deviation drop at 4.57–5.50% (median 4.88%) against 2.37–2.45% for the lognormal at the same volatility, a ratio of 1.92–2.24. A fixed 10% fall is a different event at different volatilities: at 12.6% volatility the market priced it 14.3 times the lognormal, at 22.3% 1.5 times.

*Table 7. The daily series against VIX and SKEW, 20 days, VIX 15.7–28.3.*

| Daily series | Against | Result |
|---|---|---|
| 30-day at-the-money volatility | VIX | Correlation 0.98; VIX 4.3 points higher on average |
| P(fall > 10%) | VIX | R² 0.96; with SKEW, 0.97 |
| P(fall > 2 sd) | VIX | R² 0.83 |
| Skewness of the density | Skewness implied by SKEW | Correlation −0.13 |
| P(fall > 2 sd) | SKEW | Correlation −0.75 |

The crash probability tracked VIX. SKEW moved against the daily tail: SKEW was high when VIX was low (correlation −0.74), while the daily tail, in standard deviations, was fatter when VIX was high. Both come from the same options; SKEW relies on the farthest puts, often priced near the minimum tick, the daily skewness on the SVI extrapolation beyond the last strikes. Twenty days cannot say which is closer to the truth, and this paper's results do not depend on the answer.

# 6. A pre-registered test

The daily series is too short to test anything. Its hypotheses were fixed and published on 27 December 2026, before any outcome exists, in the project's repository (with its commit history as the time stamp).

- **Data.** All rows from 24 November 2026, and separately the rows passing every quality check; outcomes as in Section 4.1; the stand-in from that day's VIX close.
- **Timing.** First at 500 rows with a full 30-day outcome, if they contain at least three crash episodes; otherwise H1 and H4 then, and H2 and H3 at every further 250 rows until there are three.
- **H1, overpricing.** The mean daily crash probability exceeds the crash frequency; ratio with a 95% moving-block bootstrap interval (21-day blocks, 10,000 resamples); supported if the interval lies above one.
- **H2.** The daily crash probability forecasts crashes at least as well as the stand-in: Brier scores compared by a Diebold and Mariano (1995) test with Newey-West errors (21 lags).
- **H3, tail beyond VIX.** The part of the daily crash probability not explained by VIX adds nothing to forecasting realized volatility or crashes (|t| < 1.96).
- **H4, volatility.** The series' at-the-money volatility forecasts realized volatility as well as VIX, out of sample from row 250, by the same Diebold-Mariano test.

Sections 5.2–5.4 lead to expecting H1 to be supported, H3 to hold, and H2 and H4 to show no difference. The pre-registration exists so that the series cannot be read selectively once its data arrive.

# 7. Limitations

The stand-in in Sections 5.1–5.3 is a lognormal on VIX, not a density; it has no shape by construction, which is why Section 5.4 matters. Twenty crash episodes in 35 years is a small number, and three in the Fed sample is close to anecdote; the bucket intervals in Table 1 show how much of the point estimates is noise. The Fed's 6-month density uses the listed expiry nearest 6 months (5 to 7 months for quarterly expiries per its methodology note), while outcomes are measured at exactly 183 days. All probabilities are risk-neutral: a ratio above one measures the premium for crash insurance together with any forecasting error, and the two are not separated here. The daily series relies on free quotes from Yahoo Finance, whose quality is checked but not guaranteed, and its first month is a description, not evidence.

# 8. Conclusion

Index options charge for crashes about twice what they turn out to cost on average, with the premium clearest when volatility is already high. The shape of the left tail beyond volatility, measured by SKEW over 35 years or by a density's own skewness over 20, did not forecast crashes or volatility beyond what volatility already said. Whether a carefully built daily density does better is an open question with a pre-registered answer due in about two years.

# Data and code availability

Code, tests and the daily series: https://github.com/aidaman01/implied-distribution (MIT licence). Cboe VIX and SKEW and the Minneapolis Fed statistics are not redistributed; scripts download them, and every table here is reproduced by `python -m rnd.history report`, `python -m rnd.robust` and `python -m rnd.fed report`.

# References

Andersen, T. G., Fusari, N. and Todorov, V. (2015). The risk premia embedded in index options. *Journal of Financial Economics*, 117(3), 558–584.

Bakshi, G., Kapadia, N. and Madan, D. (2003). Stock return characteristics, skew laws, and the differential pricing of individual equity options. *Review of Financial Studies*, 16(1), 101–143.

Bevilacqua, M. and Tunaru, R. (2021). The SKEW index: Extracting what has been left. *Journal of Financial Stability*, 53, 100816.

Bliss, R. R. and Panigirtzoglou, N. (2004). Option-implied risk aversion estimates. *Journal of Finance*, 59(1), 407–446.

Bollerslev, T. and Todorov, V. (2011). Tails, fears, and risk premia. *Journal of Finance*, 66(6), 2165–2211.

Breeden, D. T. and Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. *Journal of Business*, 51(4), 621–651.

Canina, L. and Figlewski, S. (1993). The informational content of implied volatility. *Review of Financial Studies*, 6(3), 659–681.

Cboe. *Cboe SKEW Index* white paper; *Volatility Index Methodology: Cboe Volatility Index*.

Christensen, B. J. and Prabhala, N. R. (1998). The relation between implied and realized volatility. *Journal of Financial Economics*, 50(2), 125–150.

Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.

Federal Reserve Bank of Minneapolis. *Methodology for Estimating Market Probability Density Functions*; market-based probabilities statistics file, accessed 29 December 2026.

Figlewski, S. (2010). Estimating the implied risk-neutral density for the US market portfolio. In T. Bollerslev, J. Russell and M. Watson (eds.), *Volatility and Time Series Econometrics: Essays in Honor of Robert F. Engle*. Oxford University Press.

Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization with application to the valuation of volatility derivatives. Global Derivatives & Risk Management, Madrid.

Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance*, 14(1), 59–71.

Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with applications to bond and currency options. *Review of Financial Studies*, 6(2), 327–343.

Kelly, B. and Jiang, H. (2014). Tail risk and asset prices. *Review of Financial Studies*, 27(10), 2841–2871.

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*, 17(3), 1217–1241.

Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes. *Mathematical Finance*, 14(3), 469–480.

Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.

Shimko, D. (1993). Bounds of probability. *Risk*, 6(4), 33–37.
