"""Tests for the historical VIX/SKEW study (rnd/history.py). No network: data are synthetic.
Run: python tests/test_history.py"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rnd import history  # noqa: E402
from rnd.core import lognormal_cdf  # noqa: E402


def business_days(start, n):
    return pd.bdate_range(start, periods=n)


def test_cboe_files_parse_us_dates_and_reject_other_columns():
    """Cboe writes MM/DD/YYYY; a file without the expected column is refused, not misread."""
    with tempfile.TemporaryDirectory() as d:
        good = os.path.join(d, "SKEW_History.csv")
        with open(good, "w") as f:
            f.write("DATE,SKEW\n01/03/1990,123.34\n01/02/1990,126.09\n")
        s = history.parse_cboe(good, "SKEW")
        assert list(s.index) == [pd.Timestamp("1990-01-02"), pd.Timestamp("1990-01-03")], s
        assert list(s) == [126.09, 123.34] and s.name == "skew"
        bad = os.path.join(d, "bad.csv")
        with open(bad, "w") as f:
            f.write("<html>307 Temporary Redirect</html>\n")
        try:
            history.parse_cboe(bad, "SKEW")
        except ValueError as e:
            assert "SKEW" in str(e)
        else:
            raise AssertionError("a file without the SKEW column was accepted")


def test_outcome_is_the_close_30_calendar_days_later_or_the_next_trading_day():
    """Same definition as the daily series: the index level on day 30, not a touch along the way.
    When day 30 is not a trading day, the next close is used; the last 30 days have no outcome."""
    dates = business_days("2024-01-01", 60)
    spx = pd.Series(100.0 + np.arange(60), index=dates)
    out = history.forward_outcomes(spx)
    # 2024-01-01 (Mon) + 30 days = 2024-01-31 (Wed), a trading day: index 22
    assert out.loc["2024-01-01", "end"] == pd.Timestamp("2024-01-31")
    assert np.isclose(out.loc["2024-01-01", "ret"], spx.iloc[22] / spx.iloc[0] - 1)
    # 2024-01-05 (Fri) + 30 days = 2024-02-04 (Sun): next close is Mon 2024-02-05
    assert out.loc["2024-01-05", "end"] == pd.Timestamp("2024-02-05")
    has_outcome = dates + pd.Timedelta(days=30) <= dates[-1]
    assert out["ret"].notna().to_numpy().tolist() == has_outcome.tolist()


def test_crash_flag_and_realized_vol_of_a_known_path():
    """Daily log returns of exactly +/-1% give realized vol 1% x sqrt(252) over any window;
    a 30-day fall of more than 10% is a crash, of less is not."""
    dates = business_days("2024-01-01", 80)
    r = np.where(np.arange(80) % 2 == 0, 0.01, -0.01)
    r[0] = 0.0
    spx = pd.Series(100 * np.exp(np.cumsum(r)), index=dates)
    out = history.forward_outcomes(spx).dropna()
    assert np.allclose(out["realized_vol"], 100 * 0.01 * np.sqrt(252)), out["realized_vol"].describe()
    falling = pd.Series(100 * 0.994 ** np.arange(80), index=dates)  # -12% over 21 trading days (from a Friday)
    out = history.forward_outcomes(falling).dropna()
    assert out["crash"].all() and (out["ret"] < -0.10).all()
    gentle = pd.Series(100 * 0.999 ** np.arange(80), index=dates)
    assert not history.forward_outcomes(gentle).dropna()["crash"].any()


def test_lognormal_drop_probability_uses_vix_as_the_30_day_vol():
    """The risk-neutral proxy: P(S_30 < 0.9 S_0) for a lognormal with VIX as its vol (forward = spot)."""
    p = history.lognormal_drop_prob(np.array([15.68, 20.0, 80.0]))
    expected = lognormal_cdf(0.9, 1.0, np.array([0.1568, 0.20, 0.80]), history.T30)
    assert np.allclose(p, expected)
    assert np.all(np.diff(p) > 0)


def test_newey_west_without_lags_is_white_and_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2000)
    y = 1.0 + 2.0 * x + rng.standard_normal(2000) * (1 + 0.5 * np.abs(x))
    beta, se, r2 = history.ols_nw(y, x[:, None], lags=0)
    X = np.column_stack([np.ones_like(x), x])
    u = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    white = np.sqrt(np.diag(bread @ (X.T * u ** 2) @ X @ bread))
    assert np.allclose(se, white)
    assert abs(beta[1] - 2.0) < 0.1 and 0 < r2 < 1


def test_overlapping_outcomes_widen_the_standard_error():
    """30-day outcomes on consecutive days share 29 days: errors are autocorrelated, and Newey-West
    with ~21 lags must give a wider (honest) standard error than the naive one."""
    rng = np.random.default_rng(1)
    n = 3000
    x = np.convolve(rng.standard_normal(n + 20), np.ones(21), "valid")  # a persistent predictor
    e = np.convolve(rng.standard_normal(n + 20), np.ones(21), "valid")  # MA(20) noise
    y = 0.3 * x + e
    _, se0, _ = history.ols_nw(y, x[:, None], lags=0)
    _, se21, _ = history.ols_nw(y, x[:, None], lags=21)
    assert se21[1] > 2 * se0[1], (se0, se21)


def synthetic_study(skew_matters, n=6000, seed=2):
    """VIX drives future realized vol; SKEW adds to it only if skew_matters. Noise is MA(20)."""
    rng = np.random.default_rng(seed)
    dates = business_days("1995-01-02", n)
    vix = 20 + 6 * np.sin(np.arange(n) / 150) + rng.standard_normal(n)
    skew = 125 + 8 * rng.standard_normal(n)
    noise = np.convolve(rng.standard_normal(n + 20), np.ones(21) / 21 ** 0.5, "valid")
    rv = 0.8 * vix + (0.4 * (skew - 125) if skew_matters else 0) + 2 * noise
    return pd.DataFrame({"vix": vix, "skew": skew, "realized_vol": rv, "crash": rv > 26,
                         "end": dates + pd.Timedelta(days=30)}, index=dates)


def test_skew_that_adds_nothing_is_not_significant_and_skew_that_adds_is():
    none = history.predictive(synthetic_study(False)).loc[("all", "realized_vol")]
    t_some = history.predictive(synthetic_study(True)).loc[("all", "realized_vol"), "t_skew"]
    assert abs(none["t_skew"]) < 2.5, none
    assert t_some > 4, t_some
    assert none["t_vix"] > 10 and abs(none["b_vix"] - 0.8) < 0.05, none  # VIX alone: rv = 0.8 VIX + noise


def test_out_of_sample_fits_only_on_outcomes_known_at_the_time():
    """A day's 30-day outcome is known only after its end date: training must stop there."""
    end = pd.Series(pd.to_datetime(["2000-01-31", "2000-02-01", "2000-02-02"]))
    assert list(history.known_by(end, pd.Timestamp("2000-02-01"))) == [True, False, False]
    useless = history.oos_r2(synthetic_study(False), "realized_vol")
    useful = history.oos_r2(synthetic_study(True), "realized_vol")
    assert useless < 0.01, useless
    assert useful > 0.05, useful


def test_crisis_windows_can_be_left_out():
    df = synthetic_study(False, n=9000, seed=3)
    df.index = business_days("1990-01-02", 9000)
    kept = history.exclude(df)
    for start, stop in history.CRISES:
        assert not ((kept.index >= start) & (kept.index <= stop)).any()
    assert len(kept) < len(df)


def test_bucket_table_counts_days_crash_frequency_and_episodes():
    """Crash days in one run count as one episode; days are split by VIX bucket."""
    dates = business_days("2000-01-03", 200)
    vix = np.where(np.arange(200) < 100, 12.0, 35.0)
    crash = np.zeros(200, bool)
    crash[120:130] = True    # one episode
    crash[180:182] = True    # a second, more than 30 days later
    df = pd.DataFrame({"vix": vix, "crash": crash, "p10_proxy": history.lognormal_drop_prob(vix)}, index=dates)
    t = history.bucket_table(df)
    low, high = t.loc["<15"], t.loc["30-40"]
    assert low["days"] == 100 and low["crash_freq"] == 0 and low["episodes"] == 0
    assert high["days"] == 100 and np.isclose(high["crash_freq"], 0.12) and high["episodes"] == 2
    assert np.isclose(high["proxy_p10"], history.lognormal_drop_prob(np.array([35.0]))[0])


def test_bridge_recovers_a_known_relation_to_vix():
    dates = business_days("2026-11-24", 20)
    vix = np.linspace(15, 28, 20)
    skew = 150 - (vix - 15)
    ours = pd.DataFrame({"date": dates, "atm_vol_30d": (vix - 4) / 100, "skew_30d": -3.0 + 0.01 * np.sin(vix),
                         "p_2sd_market": 0.03 + 0.0007 * vix, "p_drop10_market": -0.05 + 0.0043 * vix,
                         "F_30d": 7000.0, "spot": 6980.0})
    ext = pd.DataFrame({"vix": vix, "skew": skew}, index=dates)
    b = history.bridge(ours, ext)
    assert b["days"] == 20
    assert np.isclose(b["corr_vol_vix"], 1.0) and np.isclose(b["r2_p10_vix"], 1.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
