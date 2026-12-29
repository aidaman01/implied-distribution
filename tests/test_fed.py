"""Tests for the Minneapolis Fed density study (rnd/fed.py). No network: data are synthetic.
Run: python tests/test_fed.py"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rnd import fed  # noqa: E402

HEADER = ('"market","idt","maturity_target","mu","sd","skew","kurt","p10","p50","p90",'
          '"lg_change_decr","prDec","lg_change_incr","prInc"\n')
PREAMBLE = '"The data below are statistics for ..."\n"Data Definitions ..."\n""\n'


def write(d, rows, header=HEADER):
    path = os.path.join(d, "MPD.csv")
    with open(path, "w") as f:
        f.write(PREAMBLE + header + "".join(rows))
    return path


def row(market, date, maturity, sd=0.12, p_dec=0.05, p10=-0.15):
    return f'"{market}","{date}",{maturity},-0.01,{sd},-1.2,3.0,{p10},0.01,0.12,-20,{p_dec},20,0.03\n'


def test_parse_keeps_the_sp500_series_and_drops_rows_labelled_with_the_wrong_maturity():
    """Other assets are dropped. A missing maturity label is kept (the file leaves it blank on
    some weeks); a 12-month row labelled 6 months is a mistake in the file and is dropped."""
    with tempfile.TemporaryDirectory() as d:
        path = write(d, [row("bac", "01/15/2010", 3), row("sp6m", "01/14/2015", 6), row("sp6m", "01/07/2015", ""),
                         row("sp12m", "01/14/2015", 12), row("sp12m", "01/07/2015", 6)])
        out = fed.parse_fed(path)
    assert sorted(out) == ["sp12m", "sp6m"]
    assert list(out["sp6m"].index) == [pd.Timestamp("2015-01-07"), pd.Timestamp("2015-01-14")]
    assert list(out["sp12m"].index) == [pd.Timestamp("2015-01-14")]
    assert {"mu", "sd", "skew", "p_dec", "p10"} <= set(out["sp6m"].columns)


def test_parse_rejects_a_file_without_the_expected_columns_or_with_repeated_weeks():
    with tempfile.TemporaryDirectory() as d:
        for rows, header, word in (([], '"market","idt"\n', "prDec"),
                                   ([row("sp6m", "01/14/2015", 6)] * 2, HEADER, "repeated")):
            try:
                fed.parse_fed(write(d, rows, header))
            except ValueError as e:
                assert word in str(e), e
            else:
                raise AssertionError(f"accepted a file that should fail with '{word}'")


def test_the_large_decline_is_a_log_return_below_minus_20_percent():
    """prDec must agree with p10 on the same threshold: if the 10th percentile is below the
    threshold, the probability below it exceeds 10%. Checked against the real file: with -0.20 there
    are no contradictions, with ln(0.8) = -0.223 (a 20% price fall) there are many."""
    assert fed.LOG_DROP == 0.20
    good = pd.DataFrame({"p10": [-0.25, -0.15], "p_dec": [0.12, 0.06]})
    assert fed.threshold_contradictions(good, 0.20) == 0
    assert fed.threshold_contradictions(good.assign(p10=[-0.21, -0.15]), np.log(1 / 0.8)) == 1


def test_lognormal_probability_uses_the_density_own_mean_and_sd():
    assert np.isclose(fed.lognormal_dec(0.0, 0.2), norm.cdf(-1.0))
    assert np.isclose(fed.lognormal_dec(-0.05, 0.15), norm.cdf((-0.20 + 0.05) / 0.15))


def test_outcome_is_the_log_return_to_the_close_6_months_later():
    """A week dated on a holiday uses the close before it; a log fall of more than 0.20 is a crash.
    Weeks whose horizon runs past the price data get no outcome."""
    dates = pd.bdate_range("2020-01-01", periods=400)
    level = np.where(np.arange(400) < 120, 100.0, 75.0)   # falls mid-June 2020; log(0.75) = -0.288
    spx = pd.Series(level, index=dates)
    weeks = pd.DataFrame({"mu": 0.0, "sd": 0.1, "skew": -1.0, "p_dec": 0.05, "p10": -0.12},
                         index=pd.DatetimeIndex(["2020-01-01", "2020-01-04", "2020-07-01", "2021-06-01"]))
    out = fed.with_outcomes(weeks, spx, months=6)
    assert out.loc["2020-01-01", "end"] == pd.Timestamp("2020-07-02")   # +183 days, a Thursday
    assert np.isclose(out.loc["2020-01-01", "log_ret"], np.log(0.75)) and out.loc["2020-01-01", "crash"] == 1
    assert out.loc["2020-01-04", "crash"] == 1                         # Saturday: Friday's close
    assert out.loc["2020-07-01", "crash"] == 0                         # after the fall
    assert "2021-06-01" not in out.index.strftime("%Y-%m-%d")


def test_calibration_counts_weeks_crashes_and_episodes():
    idx = pd.date_range("2010-01-06", periods=6, freq="7D")
    df = pd.DataFrame({"p_dec": [0.02, 0.03, 0.04, 0.10, 0.12, 0.14],
                       "crash": [0, 0, 0, 1, 1, 0.0]}, index=idx)
    t = fed.calibration(df, months=6)
    assert list(t["weeks"]) == [2, 2, 2, 6]
    assert np.isclose(t.loc["all", "crash_freq"], 2 / 6) and t.loc["all", "episodes"] == 1
    assert np.isclose(t.loc["all", "p_dec"], df["p_dec"].mean())


def test_shape_is_not_significant_when_only_the_variance_matters():
    """Realized vol follows the density's sd; skew is noise. Skew's t-stat stays small and adds no R^2."""
    rng = np.random.default_rng(1)
    n = 600
    sd = 0.08 + 0.06 * rng.random(n)
    df = pd.DataFrame({"mu": -0.01, "sd": sd, "skew": rng.normal(-1.2, 0.3, n),
                       "p_dec": norm.cdf((-0.2 + 0.01) / sd) * 1.5,
                       "realized_vol": 80 * sd / np.sqrt(0.5) + rng.normal(0, 1, n),
                       "crash": (rng.random(n) < norm.cdf((-0.2 + 0.01) / sd)).astype(float)},
                      index=pd.date_range("2008-01-02", periods=n, freq="7D"))
    p = fed.predictive(df, months=6)
    vol = p.loc["realized_vol"]
    assert vol["t_base"] > 10 and abs(vol["t_skew"]) < 2.5 and vol["r2_with_skew"] - vol["r2_base"] < 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
