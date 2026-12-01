import numpy as np
import pandas as pd

from src import features


def make_prices(n=80, tickers=("A", "B", "C"), seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for t in tickers:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        rows.append(pd.DataFrame({"date": dates, "ticker": t, "close": close,
                                  "volume": rng.lognormal(12, 0.2, n)}))
    return pd.concat(rows, ignore_index=True)


def test_label_is_sign_of_next_day_return():
    df = features.build_price_features(make_prices())
    a = df[df["ticker"] == "A"].reset_index(drop=True)
    expected = (np.log(a["close"].shift(-1) / a["close"]) > 0).astype(float)
    ok = a["y"].notna()
    assert (a.loc[ok, "y"] == expected[ok]).all()
    assert pd.isna(a["y"].iloc[-1])  # last day has no tomorrow


def test_features_do_not_use_future_prices():
    """Changing prices AFTER day t must not change any feature at day t."""
    prices = make_prices()
    cut = prices["date"].unique()[50]
    changed = prices.copy()
    changed.loc[changed["date"] > cut, "close"] *= 3.0
    changed.loc[changed["date"] > cut, "volume"] *= 5.0
    f1 = features.build_price_features(prices)
    f2 = features.build_price_features(changed)
    cols = [c for names in features.FEATURE_GROUPS.values() for c in names]
    a = f1[f1["date"] <= cut][cols].reset_index(drop=True)
    b = f2[f2["date"] <= cut][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_rank_is_between_0_and_1_and_per_day():
    df = features.build_price_features(make_prices())
    r = df["ret_rank"].dropna()
    assert r.between(0, 1).all()
    day = df[df["date"] == df["date"].unique()[10]]
    assert abs(day["ret_rank"].mean() - 0.667) < 0.01  # ranks 1/3, 2/3, 1 for 3 stocks


def test_macro_lags_only_use_past_values():
    dates = pd.bdate_range("2020-01-01", periods=30)
    macro = pd.DataFrame({"X": np.arange(30, dtype=float)}, index=dates)
    out = features.build_macro_features(macro, dates, {"X": 0}, [1, 2, 3]).set_index("date")
    # on trading day i the value is i, so lag k should equal i-k
    assert out["macro_X_lag1"].iloc[10] == 9
    assert out["macro_X_lag3"].iloc[10] == 7
    assert pd.isna(out["macro_X_lag1"].iloc[0])


def test_macro_publication_lag_delays_values():
    dates = pd.bdate_range("2020-01-01", periods=60)
    macro = pd.DataFrame({"M": np.nan}, index=dates)
    macro.loc[dates[0], "M"] = 5.0  # known "as of" day 0 but published 35 days later
    out = features.build_macro_features(macro, dates, {"M": 35}, [1]).set_index("date")
    release = dates[0] + pd.Timedelta(days=35)
    before = out.loc[out.index <= release, "macro_M_lag1"]
    assert before.isna().all()  # not visible before it was published
    assert out["macro_M_lag1"].iloc[-1] == 5.0


def test_logdiff_transform_is_lagged_and_uses_only_the_past():
    dates = pd.bdate_range("2020-01-01", periods=30)
    macro = pd.DataFrame({"X": 100 * np.exp(np.arange(30) * 0.01)}, index=dates)
    out = features.build_macro_features(macro, dates, {"X": 0}, [1], {"X": "logdiff"}).set_index("date")
    assert abs(out["macro_X_lag1"].iloc[10] - 0.01) < 1e-9
    changed = macro.copy()
    changed.iloc[20:] *= 5  # alter the future
    out2 = features.build_macro_features(changed, dates, {"X": 0}, [1], {"X": "logdiff"}).set_index("date")
    pd.testing.assert_series_equal(out["macro_X_lag1"].iloc[:20], out2["macro_X_lag1"].iloc[:20])
