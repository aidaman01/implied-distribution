"""The Minneapolis Fed's weekly S&P 500 option-implied densities, 6 and 12 months out, since 2007,
against what the index did next.

The VIX study (rnd/history.py) stands in a lognormal for the density. These are real densities from
the options themselves (a smile fitted to SPX option trades, then Breeden-Litzenberger), so they test
directly whether a density's shape - its skew beyond its variance - says anything about the outcome.

The file is not committed: the Fed's site allows use "for research and informational purposes only".
    python -m rnd.fed download     (also needs data/external/SPX.csv: python -m rnd.history download)
    python -m rnd.fed report
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from .history import EXTERNAL_DIR, _fetch, _md, episodes, forward_outcomes, ols_nw, parse_cboe

FED_URL = "https://www.minneapolisfed.org/-/media/files/banking/mpd/mpd_stats.csv"
FED_FILE = "MPD.csv"
MARKETS = {"sp6m": 6, "sp12m": 12}   # series name -> months to expiry
FED_END = "2026-11-18"               # last week in the file used for the published tables
LOG_DROP = 0.20      # prDec is P(log return < -0.20), a price fall of 18.1%; see threshold_contradictions
COLUMNS = {"idt": "date", "maturity_target": "months", "mu": "mu", "sd": "sd", "skew": "skew",
           "p10": "p10", "prDec": "p_dec"}
TERCILES = ("low", "mid", "high")


def parse_fed(path: str) -> dict:
    """The S&P 500 series of the Fed's statistics file, one date-indexed frame per market. Rows
    labelled with another maturity than the series' own are mistakes in the file and are dropped;
    rows with no label are kept."""
    with open(path) as f:
        lines = f.read().splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('"market"')), None)
    d = pd.read_csv(path, skiprows=start) if start is not None else pd.DataFrame(columns=["market"])
    missing = [c for c in ("market", *COLUMNS) if c not in d.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing} (expected the Fed's mpd_stats.csv)")
    out = {}
    for market, months in MARKETS.items():
        part = d[d["market"] == market].rename(columns=COLUMNS)
        part = part[part["months"].isna() | (part["months"] == months)]
        frame = part[list(COLUMNS.values())].assign(date=pd.to_datetime(part["date"], format="%m/%d/%Y"))
        frame = frame.set_index("date").drop(columns="months").sort_index()
        if frame.index.duplicated().any():
            raise ValueError(f"{path}: {market} has repeated weeks, e.g. "
                             f"{frame.index[frame.index.duplicated()][0]:%Y-%m-%d}")
        out[market] = frame.astype(float)
    return out


def download(out_dir: str = EXTERNAL_DIR) -> None:
    """The Fed's statistics file into out_dir (git-ignored); a file that does not parse is not kept."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, FED_FILE)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(_fetch(FED_URL))
    series = parse_fed(tmp)
    os.replace(tmp, path)
    for market, s in series.items():
        print(f"{market}: {len(s)} weeks, {s.index[0]:%Y-%m-%d} to {s.index[-1]:%Y-%m-%d}")


def threshold_contradictions(df: pd.DataFrame, log_drop: float) -> int:
    """Weeks where p10 and prDec disagree about a threshold of -log_drop: the 10th percentile is
    below it exactly when more than 10% of the mass is. Zero means prDec uses that threshold."""
    return int(((df["p10"] < -log_drop) != (df["p_dec"] > 0.10)).sum())


def lognormal_dec(mu, sd, log_drop: float = LOG_DROP):
    """P(log return < -log_drop) for a normal log return with the density's own mean and sd."""
    return norm.cdf((-log_drop - np.asarray(mu, float)) / np.asarray(sd, float))


def horizon_days(months: int) -> int:
    return round(months * 365.25 / 12)


def with_outcomes(weeks: pd.DataFrame, spx: pd.Series, months: int) -> pd.DataFrame:
    """Each week with what followed: the S&P 500 close on the week's date (the close before it if the
    market was shut), the close `months` later (the next one if that day is not a trading day), the
    log return, crash = a log fall of more than LOG_DROP, and the realized vol in between. Weeks
    without a full window are dropped."""
    fwd = forward_outcomes(spx, horizon_days(months))
    out = weeks.join(fwd.reindex(weeks.index, method="ffill"))
    out = out.dropna(subset=["ret"])
    log_ret = np.log1p(out["ret"])
    return out.assign(log_ret=log_ret, crash=(log_ret < -LOG_DROP).astype(float))


def calibration(df: pd.DataFrame, months: int) -> pd.DataFrame:
    """By tercile of the Fed's probability and overall: weeks, mean probability, how often the fall
    happened and in how many separate episodes."""
    tercile = pd.qcut(df["p_dec"], 3, labels=TERCILES)
    rows = {}
    for label, part in [*((t, df[(tercile == t).to_numpy()]) for t in TERCILES), ("all", df)]:
        freq = part["crash"].mean()
        rows[label] = {"weeks": len(part), "p_dec": part["p_dec"].mean(), "crash_freq": freq,
                       "episodes": episodes(part["crash"], horizon_days(months)),
                       "p_dec_over_freq": part["p_dec"].mean() / freq if freq > 0 else np.nan}
    return pd.DataFrame(rows).T


def predictive(df: pd.DataFrame, months: int) -> pd.DataFrame:
    """Does the density's skew add to its variance? Realized vol on the density's annualized sd, and
    crash on the lognormal probability from its mean and sd; then each with skew added. Newey-West
    errors with lags spanning the overlapping weeks. r2_p_dec: crash on the Fed's own probability."""
    lags = round(months * 52 / 12)
    d = df.assign(sd_ann=100 * df["sd"] / np.sqrt(months / 12), p_lognormal=lognormal_dec(df["mu"], df["sd"]))
    rows = {}
    for outcome, base in (("realized_vol", "sd_ann"), ("crash", "p_lognormal")):
        part = d[[outcome, base, "skew", "p_dec"]].dropna()
        y = part[outcome].to_numpy(float)
        b, se, r2_base = ols_nw(y, part[[base]].to_numpy(), lags)
        b2, se2, r2_both = ols_nw(y, part[[base, "skew"]].to_numpy(), lags)
        rows[outcome] = {"weeks": len(part), "b_base": b[1], "t_base": b[1] / se[1], "r2_base": r2_base,
                         "r2_with_skew": r2_both, "b_skew": b2[2], "t_skew": b2[2] / se2[2],
                         "r2_p_dec": ols_nw(y, part[["p_dec"]].to_numpy(), lags)[2]}
    return pd.DataFrame(rows).T


def report(data_dir: str = EXTERNAL_DIR, end: str = FED_END) -> str:
    series = parse_fed(os.path.join(data_dir, FED_FILE))
    spx = parse_cboe(os.path.join(data_dir, "SPX.csv"), "SPX")
    lines = []
    for market, months in MARKETS.items():
        weeks = series[market].loc[:end]
        df = with_outcomes(weeks, spx, months)
        lines += [
            f"{market}: {len(weeks)} weeks {weeks.index[0]:%Y-%m-%d} to {weeks.index[-1]:%Y-%m-%d}; "
            f"{len(df)} with a {months}-month outcome (to {df['end'].max():%Y-%m-%d})",
            f"  prDec vs p10 contradictions: threshold -0.20 {threshold_contradictions(weeks, LOG_DROP)}, "
            f"ln(0.8) {threshold_contradictions(weeks, -np.log(0.8))}",
            f"  mean prDec {df['p_dec'].mean():.2%}, lognormal from mu and sd "
            f"{lognormal_dec(df['mu'], df['sd']).mean():.2%}, crash weeks {df['crash'].mean():.2%}",
            "",
            _md(calibration(df, months), {"weeks": ".0f", "episodes": ".0f", "p_dec": ".2%",
                                          "crash_freq": ".2%", "p_dec_over_freq": ".1f"}),
            _md(predictive(df, months), {"weeks": ".0f", "b_base": ".4f", "t_base": ".1f", "r2_base": ".3f",
                                         "r2_with_skew": ".3f", "b_skew": ".4f", "t_skew": ".2f",
                                         "r2_p_dec": ".3f"}),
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
