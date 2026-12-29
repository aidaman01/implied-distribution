"""35 years of Cboe VIX and SKEW against the S&P 500's next 30 days, and the bridge to the daily series.

Question: does option-implied tail risk predict real 30-day crashes and volatility? The daily series
(rnd/daily.py) is too short to answer, but on its first 20 days its 30-day crash probability was
explained almost entirely by VIX, so VIX's history since 1990 can stand in for it; SKEW, Cboe's
tail index from the same SPX options, is tested for what it adds beyond VIX.

Data are not committed: Cboe's terms allow one personal copy, not republishing; Yahoo's are for
personal use. Fetch them, then print the tables:
    python -m rnd.history download
    python -m rnd.history report
"""
import os
import ssl
import sys
import urllib.request

import numpy as np
import pandas as pd

from .core import lognormal_cdf
from .daily import DATA_DIR, DATA_FILE, DROP, HORIZON_DAYS, T30

EXTERNAL_DIR = os.path.join(DATA_DIR, "external")
CBOE_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
VALUE_COLUMN = {"VIX": "CLOSE", "SKEW": "SKEW", "SPX": "SPX"}   # Cboe files; SPX is saved the same way
STUDY_START, STUDY_END = "1990-01-02", "2026-12-24"          # fixed so the published tables reproduce
TRADING_DAYS = 252
NW_LAGS = 21               # trading days in a 30-day window: overlapping outcomes are correlated this far
VIX_BUCKETS = (0, 15, 20, 25, 30, 40, np.inf)
BUCKET_LABELS = ("<15", "15-20", "20-25", "25-30", "30-40", ">40")
CRISES = (("2008-09-01", "2009-03-31"), ("2020-02-15", "2020-04-30"))
OOS_START = "2000-01-03"   # out-of-sample forecasts start here, fitted on what was known each day
REFIT_DAYS = 21
MIN_TRAIN_DAYS = 250


def parse_cboe(path: str, name: str) -> pd.Series:
    """One Cboe daily file (DATE as MM/DD/YYYY plus a value column) as a date-indexed series."""
    col = VALUE_COLUMN[name]
    d = pd.read_csv(path)
    if "DATE" not in d.columns or col not in d.columns:
        raise ValueError(f"{path}: expected columns DATE and {col} for {name}, got {list(d.columns)[:5]}")
    s = pd.Series(pd.to_numeric(d[col]).to_numpy(float),
                  index=pd.to_datetime(d["DATE"], format="%m/%d/%Y"), name=name.lower()).sort_index()
    if s.index.duplicated().any():
        raise ValueError(f"{path}: repeated dates, e.g. {s.index[s.index.duplicated()][0]:%Y-%m-%d}")
    s.index.name = "date"
    return s


def _fetch(url: str) -> bytes:
    try:  # python.org builds on macOS ship without CA certificates; certifi comes with yfinance
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = None
    return urllib.request.urlopen(url, timeout=60, context=context).read()


def _replace(path: str, data: bytes, name: str) -> pd.Series:
    """Write next to the target, check it parses, then move it in: a bad download never overwrites."""
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    s = parse_cboe(tmp, name)
    os.replace(tmp, path)
    return s


def download(out_dir: str = EXTERNAL_DIR) -> None:
    """VIX and SKEW daily closes from Cboe, S&P 500 closes from Yahoo, into out_dir (git-ignored)."""
    import yfinance as yf

    os.makedirs(out_dir, exist_ok=True)
    for name in ("VIX", "SKEW"):
        s = _replace(os.path.join(out_dir, f"{name}.csv"), _fetch(CBOE_URL.format(name)), name)
        print(f"{name}: {len(s)} days, {s.index[0]:%Y-%m-%d} to {s.index[-1]:%Y-%m-%d}")
    close = yf.Ticker("^GSPC").history(start=STUDY_START, auto_adjust=False)["Close"].dropna()
    if close.empty:
        raise RuntimeError("Yahoo returned no S&P 500 closes")
    csv = pd.DataFrame({"DATE": close.index.strftime("%m/%d/%Y"), "SPX": close.to_numpy()}).to_csv(index=False)
    s = _replace(os.path.join(out_dir, "SPX.csv"), csv.encode(), "SPX")
    print(f"SPX: {len(s)} days, {s.index[0]:%Y-%m-%d} to {s.index[-1]:%Y-%m-%d}")


def load(data_dir: str = EXTERNAL_DIR, start: str = STUDY_START, end: str = STUDY_END) -> pd.DataFrame:
    """vix, skew and spx on the days all three exist."""
    series = [parse_cboe(os.path.join(data_dir, f"{n}.csv"), n) for n in ("VIX", "SKEW", "SPX")]
    return pd.concat(series, axis=1, join="inner").loc[start:end]


def forward_outcomes(spx: pd.Series, horizon_days: int = HORIZON_DAYS) -> pd.DataFrame:
    """For each day t, the close on day t + 30 calendar days (the next close if that is not a trading
    day): its date (end), the return (ret), whether it fell more than 10% (crash), and the realized
    vol of daily log returns in between, in vol points. Days without a full window get NaN."""
    dates, px = spx.index, spx.to_numpy(float)
    j = dates.searchsorted(dates + pd.Timedelta(days=horizon_days), side="left")
    ok = j < len(dates)
    j = np.where(ok, j, 0)
    cum_r2 = np.cumsum(np.concatenate([[0.0], np.diff(np.log(px)) ** 2]))
    n = np.maximum(j - np.arange(len(dates)), 1)
    ret = np.where(ok, px[j] / px - 1, np.nan)
    mean_r2 = np.where(ok, (cum_r2[j] - cum_r2) / n, np.nan)
    return pd.DataFrame({
        "end": pd.DatetimeIndex(dates[j]).where(ok),
        "ret": ret,
        "crash": np.where(ok, (ret < -DROP).astype(float), np.nan),
        "realized_vol": 100 * np.sqrt(TRADING_DAYS * mean_r2),
    }, index=dates)


def lognormal_drop_prob(vol_pct, drop: float = DROP, T: float = T30):
    """Risk-neutral proxy for the daily series' crash probability: P(S_30 < (1 - drop) S_0) for a
    lognormal with VIX as its 30-day vol and the forward at spot (30 days of carry is ~0.3%)."""
    return lognormal_cdf(1 - drop, 1.0, np.asarray(vol_pct, float) / 100, T)


def ols_nw(y, X, lags: int = NW_LAGS):
    """OLS of y on a constant and X, with Newey-West (Bartlett) standard errors. Returns (beta, se, R^2)."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ y
    u = y - X @ beta
    variance = np.maximum(np.diag(bread @ nw_meat(X * u[:, None], lags) @ bread), 0)  # a perfect fit can round to -0
    return beta, np.sqrt(variance), 1 - u.var() / y.var()


def nw_meat(g: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West (Bartlett) long-run covariance of the rows of g, the per-observation scores."""
    meat = g.T @ g
    for lag in range(1, lags + 1):
        cross = g[lag:].T @ g[:-lag]
        meat += (1 - lag / (lags + 1)) * (cross + cross.T)
    return meat


def exclude(df: pd.DataFrame, windows=CRISES) -> pd.DataFrame:
    """Drops every day whose 30-day window touches a crisis (the crisis days and the month before)."""
    end = df["end"] if "end" in df else df.index.to_series()
    keep = np.ones(len(df), bool)
    for start, stop in windows:
        keep &= ~((df.index <= pd.Timestamp(stop)) & (end >= pd.Timestamp(start))).to_numpy()
    return df[keep]


def episodes(crash: pd.Series, gap_days: int = HORIZON_DAYS) -> int:
    """Crash days more than 30 calendar days apart start a new episode; overlapping windows do not."""
    days = crash.index[crash.astype(bool).to_numpy()]
    if len(days) == 0:
        return 0
    return int(1 + (np.diff(days.to_numpy()) > np.timedelta64(gap_days, "D")).sum())


def bucket_table(df: pd.DataFrame) -> pd.DataFrame:
    """By VIX bucket: days, how often the next 30 days fell >10%, in how many separate episodes, and
    the risk-neutral proxy probability on those days."""
    bucket = pd.cut(df["vix"], bins=VIX_BUCKETS, labels=BUCKET_LABELS, right=False)
    rows = {}
    for label in BUCKET_LABELS:
        part = df[(bucket == label).to_numpy()]
        freq = part["crash"].astype(float).mean() if len(part) else np.nan
        proxy = part["p10_proxy"].mean() if len(part) else np.nan
        rows[label] = {"days": len(part), "crash_freq": freq, "episodes": episodes(part["crash"]),
                       "proxy_p10": proxy, "proxy_over_freq": proxy / freq if freq > 0 else np.nan}
    return pd.DataFrame(rows).T


def predictive(df: pd.DataFrame) -> pd.DataFrame:
    """Does SKEW add to VIX? For each sample and outcome: VIX's coefficient and Newey-West t-statistic
    alone, R^2 with VIX alone and with VIX + SKEW, and SKEW's coefficient (per 10 points) and t-statistic."""
    rows = {}
    for sample, part in (("all", df), ("ex-crises", exclude(df))):
        for outcome in ("realized_vol", "crash"):
            d = part[["vix", "skew", outcome]].dropna()
            y = d[outcome].astype(float).to_numpy()
            b_vix, se_vix, r2_vix = ols_nw(y, d[["vix"]].to_numpy())
            beta, se, r2_both = ols_nw(y, d[["vix", "skew"]].to_numpy())
            rows[(sample, outcome)] = {"days": len(d), "b_vix": b_vix[1], "t_vix": b_vix[1] / se_vix[1],
                                       "r2_vix": r2_vix, "r2_both": r2_both,
                                       "b_skew_per_10": 10 * beta[2], "t_skew": beta[2] / se[2]}
    return pd.DataFrame(rows).T


def known_by(end, t: pd.Timestamp) -> np.ndarray:
    """Days whose 30-day outcome was known before day t (its end date is earlier than t)."""
    return np.asarray(pd.Series(end) < t)


def oos_r2(df: pd.DataFrame, outcome: str, start: str = OOS_START) -> float:
    """Out-of-sample R^2 of VIX + SKEW over VIX alone: 1 - SSE(both) / SSE(VIX). Every 21 days both
    models are refitted on the days whose outcome was already known. For the crash outcome this is
    the Brier skill score. Positive means SKEW improved real-time forecasts."""
    d = df[["vix", "skew", outcome, "end"]].dropna()
    y = d[outcome].astype(float).to_numpy()
    test = np.flatnonzero(d.index >= start)
    actual, small, big = [], [], []
    for k in range(0, len(test), REFIT_DAYS):
        block = test[k:k + REFIT_DAYS]
        train = known_by(d["end"], d.index[block[0]])
        if train.sum() < MIN_TRAIN_DAYS:
            continue
        for cols, store in ((["vix"], small), (["vix", "skew"], big)):
            beta, _, _ = ols_nw(y[train], d[cols].to_numpy()[train], lags=0)
            store.append(np.column_stack([np.ones(len(block)), d[cols].to_numpy()[block]]) @ beta)
        actual.append(y[block])
    a, s, b = (np.concatenate(x) for x in (actual, small, big))
    return float(1 - ((a - b) ** 2).sum() / ((a - s) ** 2).sum())


def bridge(ours: pd.DataFrame, ext: pd.DataFrame) -> dict:
    """How much of the daily series VIX and SKEW explain, on the days both exist."""
    o = ours.assign(date=pd.to_datetime(ours["date"])).set_index("date")
    d = o.join(ext[["vix", "skew"]], how="inner")
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    r2 = lambda y, cols: float(ols_nw(d[y], d[cols].to_numpy(), lags=0)[2])
    ratio = d["p_drop10_market"] / lognormal_cdf(1 - DROP, d["F_30d"] / d["spot"], d["vix"] / 100, T30)
    return {
        "days": len(d), "start": d.index[0], "end": d.index[-1],
        "vix_range": (float(d["vix"].min()), float(d["vix"].max())),
        "corr_vol_vix": corr(d["atm_vol_30d"], d["vix"]),
        "vix_minus_atm_vol": float((d["vix"] - 100 * d["atm_vol_30d"]).mean()),
        "r2_p10_vix": r2("p_drop10_market", ["vix"]), "r2_p10_vix_skew": r2("p_drop10_market", ["vix", "skew"]),
        "r2_p2sd_vix": r2("p_2sd_market", ["vix"]),
        "corr_skewness_vs_skew_index": corr(d["skew_30d"], (100 - d["skew"]) / 10),  # SKEW = 100 - 10 S
        "corr_p2sd_skew": corr(d["p_2sd_market"], d["skew"]), "corr_vix_skew": corr(d["vix"], d["skew"]),
        "p10_over_proxy_median": float(ratio.median()),
        "p10_over_proxy_at_low_high_vix": (float(ratio[d["vix"].idxmin()]), float(ratio[d["vix"].idxmax()])),
    }


def study(ext: pd.DataFrame) -> pd.DataFrame:
    """Each day with a full 30-day window: VIX, SKEW, the outcomes and the proxy crash probability."""
    df = ext.join(forward_outcomes(ext["spx"])).dropna(subset=["ret"])
    return df.assign(p10_proxy=lognormal_drop_prob(df["vix"]))


def _md(df: pd.DataFrame, fmt: dict) -> str:
    """A markdown table; fmt maps a column to a format string (default: as is)."""
    head = "| | " + " | ".join(df.columns) + " |\n|---|" + "---|" * len(df.columns) + "\n"
    cell = lambda c, v: "–" if pd.isna(v) else format(v, fmt.get(c, ""))
    return head + "".join(f"| {' '.join(map(str, i)) if isinstance(i, tuple) else i} | "
                          + " | ".join(cell(c, r[c]) for c in df.columns) + " |\n" for i, r in df.iterrows())


def report(data_dir: str = EXTERNAL_DIR, ours_path: str = os.path.join(DATA_DIR, DATA_FILE)) -> str:
    ext = load(data_dir)
    df = study(ext)
    b = bridge(pd.read_csv(ours_path), ext)
    buckets = bucket_table(df)
    pred = predictive(df)
    lines = [
        f"Bridge: {b['days']} days {b['start']:%Y-%m-%d} to {b['end']:%Y-%m-%d}, VIX {b['vix_range'][0]:.1f}-{b['vix_range'][1]:.1f}",
        *(f"  {k}: {v}" for k, v in b.items() if k not in ("days", "start", "end", "vix_range")),
        "",
        f"Study: {len(df)} days {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d} (outcomes to {df['end'].max():%Y-%m-%d}); "
        f"crash days {df['crash'].mean():.2%}, episodes {episodes(df['crash'])}; mean proxy {df['p10_proxy'].mean():.2%}",
        "",
        _md(buckets, {"days": ".0f", "episodes": ".0f", "crash_freq": ".2%", "proxy_p10": ".2%",
                      "proxy_over_freq": ".1f"}),
        _md(pred, {"days": ".0f", "b_vix": ".4f", "t_vix": ".1f", "r2_vix": ".3f", "r2_both": ".3f",
                   "b_skew_per_10": ".4f", "t_skew": ".2f"}),
        *(f"Out-of-sample R^2 of VIX+SKEW over VIX, {o}, from {OOS_START}: {oos_r2(df, o):+.4f}"
          for o in ("realized_vol", "crash")),
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["download"]:
        download()
    elif argv[:1] == ["report"]:
        print(report())
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
