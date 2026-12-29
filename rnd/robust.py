"""Robustness of the VIX/SKEW study (rnd/history.py): does its answer depend on the 10% threshold,
on the linear probability model, on chance, or on the decade?

    python -m rnd.robust      (after python -m rnd.history download)

- Thresholds: falls of more than 5%, 10% and 15% over 30 days, each against the lognormal stand-in
  at the same threshold.
- Logit: the crash regressions as a logit, with Newey-West errors, instead of a linear probability.
- Intervals: the overpricing ratio (stand-in / frequency) by VIX bucket with 95% intervals from a
  moving-block bootstrap: 21-day blocks as pre-registered for H1, and 126-day blocks, since crashes
  cluster for months.
- Decades: the main results in 1990-1999, 2000-2009, 2010-2019 and 2020 on, separately.
"""
import sys

import numpy as np
import pandas as pd

from .history import (BUCKET_LABELS, NW_LAGS, VIX_BUCKETS, _md, episodes, load, lognormal_drop_prob,
                      nw_meat, ols_nw, study)

DROPS = (0.05, 0.10, 0.15)
BLOCKS = (21, 126)          # trading days: a month (as pre-registered for H1) and half a year
N_BOOT = 10_000
SEED = 20261229             # fixed so the published intervals reproduce
PERIODS = (("1990s", "1990-01-01", "1999-12-31"), ("2000s", "2000-01-01", "2009-12-31"),
           ("2010s", "2010-01-01", "2019-12-31"), ("2020s", "2020-01-01", "2029-12-31"))
CHUNK = 250                 # resamples per batch, to bound memory
MAX_NEWTON = 100


def logit_nw(y, X, lags: int = NW_LAGS):
    """Logit of y on a constant and X by Newton's method, with Newey-West (Bartlett) sandwich
    standard errors. Returns (beta, se)."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    beta = np.zeros(X.shape[1])
    for _ in range(MAX_NEWTON):
        p = 1 / (1 + np.exp(-X @ beta))
        hessian = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(hessian, X.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    else:
        raise RuntimeError("logit did not converge (are the outcomes perfectly separated?)")
    p = 1 / (1 + np.exp(-X @ beta))
    bread = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    return beta, np.sqrt(np.diag(bread @ nw_meat(X * (y - p)[:, None], lags) @ bread))


def with_drop(df: pd.DataFrame, drop: float) -> pd.DataFrame:
    """The study frame with crash = a 30-day fall of more than `drop`, and the stand-in at that drop."""
    return df.assign(crash=(df["ret"] < -drop).astype(float), p_proxy=lognormal_drop_prob(df["vix"], drop))


def thresholds(df: pd.DataFrame, drops=DROPS) -> pd.DataFrame:
    """For each threshold: frequency, episodes, mean stand-in, their ratio; Newey-West t-statistics
    of VIX and SKEW for the crash indicator, in a linear probability model and in a logit."""
    rows = {}
    for drop in drops:
        d = with_drop(df, drop)
        y, X = d["crash"].to_numpy(), d[["vix", "skew"]].to_numpy()
        b, se, _ = ols_nw(y, X)
        bl, sel = logit_nw(y, X)
        freq = y.mean()
        rows[f"{drop:.0%}"] = {"days": len(d), "crash_freq": freq, "episodes": episodes(d["crash"]),
                               "proxy": d["p_proxy"].mean(), "ratio": d["p_proxy"].mean() / freq,
                               "t_vix": b[1] / se[1], "t_skew": b[2] / se[2],
                               "z_vix_logit": bl[1] / sel[1], "z_skew_logit": bl[2] / sel[2]}
    return pd.DataFrame(rows).T


def block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """One moving-block resample of positions 0..n-1: random contiguous runs of `block`, cut to n."""
    starts = rng.integers(0, n - block + 1, size=-(-n // block))
    return (starts[:, None] + np.arange(block)).ravel()[:n]


def _ratio(proxy_sum, crash_sum):
    """Stand-in over frequency for equal day counts: infinite with no crash, NaN with no days."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(crash_sum > 0, proxy_sum / np.where(crash_sum > 0, crash_sum, 1),
                        np.where(proxy_sum > 0, np.inf, np.nan))


def _quantile(x: np.ndarray, a: float) -> float:
    """Quantile of the resamples that had days in the bucket, without interpolating (ratios can be
    infinite); NaN for a bucket that never had any."""
    x = x[~np.isnan(x)]
    return float(np.quantile(x, a, method="inverted_cdf")) if len(x) else np.nan


def bootstrap_ratio(df: pd.DataFrame, block: int, n_boot: int = N_BOOT, seed: int = SEED,
                    proxy: str = "p10_proxy") -> pd.DataFrame:
    """The overpricing ratio by VIX bucket and overall, with a 95% moving-block bootstrap interval.
    Whole blocks of consecutive days are resampled and then split by bucket, so a crash and the days
    around it stay together."""
    codes = pd.cut(df["vix"], bins=VIX_BUCKETS, labels=False, right=False).to_numpy()
    k = len(BUCKET_LABELS) + 1
    codes = np.where(np.isnan(codes), -1, codes).astype(int)
    crash, p = df["crash"].to_numpy(float), df[proxy].to_numpy(float)

    def sums(rows):  # rows: (r, n) positions -> per resample and bucket (last column = all days)
        r = rows.shape[0]
        flat = (np.arange(r)[:, None] * k + codes[rows]).ravel()
        ok = codes[rows].ravel() >= 0
        total = lambda w: np.bincount(flat[ok], weights=w[rows].ravel()[ok], minlength=r * k).reshape(r, k)
        c, q = total(crash), total(p)
        c[:, -1], q[:, -1] = crash[rows].sum(1), p[rows].sum(1)
        return q, c

    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, n_boot, CHUNK):
        rows = np.stack([block_indices(len(df), block, rng) for _ in range(min(CHUNK, n_boot - start))])
        draws.append(_ratio(*sums(rows)))
    draws = np.concatenate(draws)
    q, c = sums(np.arange(len(df))[None, :])
    labels = [*BUCKET_LABELS, "all"]
    days = [int((codes == i).sum()) for i in range(k - 1)] + [len(df)]
    lo, hi = ([_quantile(draws[:, j], a) for j in range(k)] for a in (0.025, 0.975))
    return pd.DataFrame({"days": days, "ratio": _ratio(q, c)[0], "lo": lo, "hi": hi}, index=labels)


def by_period(df: pd.DataFrame, periods=PERIODS) -> pd.DataFrame:
    """The main results within each period (by the day the 30-day window starts)."""
    rows = {}
    for name, start, end in periods:
        d = df.loc[start:end]
        if d.empty:
            continue
        X = d[["vix", "skew"]].to_numpy()
        b, se, _ = ols_nw(d["realized_vol"].to_numpy(), X)
        freq = d["crash"].mean()
        row = {"days": len(d), "crash_freq": freq, "episodes": episodes(d["crash"]),
               "proxy": d["p10_proxy"].mean(), "ratio": d["p10_proxy"].mean() / freq if freq > 0 else np.inf,
               "t_vix_vol": b[1] / se[1], "t_skew_vol": b[2] / se[2], "t_skew_crash": np.nan}
        if freq > 0:
            bc, sec, _ = ols_nw(d["crash"].to_numpy(), X)
            row["t_skew_crash"] = bc[2] / sec[2]
        rows[name] = row
    return pd.DataFrame(rows).T


def report() -> str:
    df = study(load())
    fmt = {"days": ".0f", "episodes": ".0f", "crash_freq": ".2%", "proxy": ".2%", "ratio": ".1f",
           "lo": ".1f", "hi": ".1f"}
    tfmt = {c: ".2f" for c in ("t_vix", "t_skew", "z_vix_logit", "z_skew_logit", "t_vix_vol", "t_skew_vol",
                               "t_skew_crash")}
    lines = [f"Study: {len(df)} days {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}", "",
             "Thresholds (crash = 30-day fall of more than the threshold):", _md(thresholds(df), fmt | tfmt)]
    for block in BLOCKS:
        lines += [f"Overpricing ratio, 10%, 95% interval, {block}-day blocks, {N_BOOT} resamples:",
                  _md(bootstrap_ratio(df, block), fmt)]
    lines += ["By period:", _md(by_period(df), fmt | tfmt)]
    return "\n".join(lines)


def main(argv=None) -> int:
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
