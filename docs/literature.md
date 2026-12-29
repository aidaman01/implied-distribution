# Literature notes

Working notes for a write-up of this project: what is already known, what is new here, and how well
each source has been checked. **Read** means the text itself was read; **abstract** means only the
abstract or the publisher's summary; **secondary** means a claim seen in another paper or a review,
to be checked against the original before it is cited.

Last updated 2026-12-29.

## Where this project stands

| Result here | Already known | What is new here |
|---|---|---|
| Density from option prices (Breeden-Litzenberger on an arbitrage-free SVI smile) | Standard method | An open implementation on free data, with tests against a known (Heston) density |
| Daily 30-day density series, collected automatically since 2026-11-24 | The Minneapolis Fed publishes weekly densities 6 and 12 months out since 2007 | Daily, constant 30-day maturity as in the VIX, free data, open code, pre-registered test |
| Options overprice 30-day falls of more than 10%: 2.2 times overall (95% block-bootstrap interval 1.5-3.7), also at 5% and 15%; bucket by bucket only clearly above VIX 20 | The crash-risk premium is well documented (Bollerslev and Todorov 2011 and later work) | Only a simple calibration table by VIX bucket |
| Cboe's SKEW adds nothing to VIX for 30-day realized vol or falls of more than 10%, 1990-2026, in and out of sample | Bevilacqua and Tunaru (2021): the total SKEW loses its predictive power in their robustness checks; its put-only part (SKEW-) keeps it. They control for other tail measures, not for VIX | The VIX control, 35 years, out-of-sample test, 10% / 30-day definition. SKEW- cannot be rebuilt here (needs historical option quotes) |
| On the Minneapolis Fed's real option-implied densities (weekly, 2007-2026): falls overpriced about 3.5 times at 6 months, and skew adds nothing beyond the density's sd (\|t\| <= 1.61 at 6 and 12 months) | The Fed publishes the series; no test of it against outcomes found so far | The same SKEW-beyond-VIX question on a real density, not an index. Only 3 episodes at 6 months |
| The daily tail and SKEW moved in opposite directions over 20 days | Not seen elsewhere so far | An observation only; needs a longer series |

## Sources

### Bevilacqua, M. and Tunaru, R. (2021). The SKEW index: Extracting what has been left. *Journal of Financial Stability*, 53, 100816. doi:10.1016/j.jfs.2020.100816 — **read** (accepted version, LSE Research Online)

- Builds a model-free implied skewness following Bakshi, Kapadia and Madan (2003) and splits it into SKEW+ (calls only) and SKEW- (puts only). Daily data, 1996-01-04 to 2017-12-29.
- SKEW+ tracks sentiment; SKEW- tracks tail risk and predicts recessions and market downturns up to one year ahead, also after controlling for other tail measures and out of sample.
- A "market downturn" is a monthly return of -5% or worse (following Hameed et al. 2010); logit regressions at 1, 3, 6 and 12 months, monthly frequency.
- Controls: TAIL (Kelly and Jiang 2014), HELLINGER (Almeida et al. 2017), CATFIN (Allen et al. 2012), CRASH, jointly; and principal components of many predictors. With the principal components, "the total SKEW loses its predictive power", while SKEW- keeps it. VIX itself is not among the controls.
- Relevance: the closest paper. This project's SKEW result agrees with their total-SKEW finding and adds the VIX control.

### Federal Reserve Bank of Minneapolis. Market-based probabilities. — **read** (web page, data dictionary, methodology note)

- Weekly market-based probability densities, including the S&P 500 6 months out (`sp6m`) and 12 months out (`sp12m`), from 2007-01-12; the file downloaded on 2026-12-29 ends on 2026-11-18 (834 weeks each).
- Fields: mean, sd, skewness and excess kurtosis of log returns, 10th/50th/90th percentiles, and the probabilities of a decline or an increase of 20% or more (`prDec`, `prInc`).
- Method (note dated 2014-2018, worked example 2010-09-30): a variation of Shimko (1993); option trades (volume > 0) over a five-day window, Bloomberg closing prices; Treasury curve for rates; puts turned into calls by parity; Black-Scholes implied vols; one option per strike; a curve fitted to the smile, then Breeden-Litzenberger. Expiry about six months out (five to seven months for quarterly expiries).
- Terms: the site's disclaimer says "The information provided on this site may be used for research and informational purposes only."
- Relevance: the nearest existing series, and a free 20-year history of a real option-implied density (not a VIX stand-in) to test against realized outcomes.

### Bollerslev, T. and Todorov, V. (2011). Tails, fears, and risk premia. *Journal of Finance*, 66(6). doi:10.1111/j.1540-6261.2011.01695.x — **abstract**

- Compensation for rare events accounts for a large share of the equity and variance risk premia; an "investor fears index" from the gap between risk-neutral (short-maturity out-of-the-money options) and statistical (high-frequency jumps) tails.
- Relevance: the standard reference for options overpricing crashes.

### Andersen, T. G., Fusari, N. and Todorov, V. (2015). The risk premia embedded in index options. *Journal of Financial Economics*, 117(3), 558-584. — **abstract**

- A left-tail factor from options is not spanned by volatility; it predicts future market returns, while volatility predicts future market risk but not returns.
- Relevance: tail measures can matter for returns even when they add nothing for volatility; this project tests volatility and crash frequency, not the equity premium.

### Canina, L. and Figlewski, S. (1993); Christensen, B. J. and Prabhala, N. R. (1998). Implied vs realized volatility. — **secondary**

- Canina and Figlewski reported little relation between implied and later realized volatility; Christensen and Prabhala attributed this to overlapping windows and the 1987 crash, and found implied volatility informative with non-overlapping data. The later consensus: implied vol is informative but biased upward.
- Relevance: the VIX-realized vol result here (R² 0.52, Newey-West errors for overlapping windows) is a check that the setup behaves as the literature expects. Read both before citing.

### To read before writing

- Bakshi, Kapadia and Madan (2003), the skewness formula behind SKEW.
- Kelly and Jiang (2014), TAIL index.
- Figlewski (2010), estimating the implied risk-neutral density.
- Bliss and Panigirtzoglou (2004), testing option-implied densities against outcomes; Chicago Fed working paper version located.
- Malz (2014), Federal Reserve Bank of New York Staff Report 677, density estimation (cited by the Minneapolis Fed).
- Cboe SKEW and VIX methodology white papers.
- Pre-registration in finance and economics: the Journal of Behavioral and Experimental Finance offers Registered Reports; the Journal of Development Economics runs pre-results review.
