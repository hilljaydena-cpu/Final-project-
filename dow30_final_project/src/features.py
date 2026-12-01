"""Feature + label building.

LEAKAGE RULE: every feature at day t only uses data from day t or earlier.
The label is the ONLY thing that looks at day t+1.
"""
import numpy as np
import pandas as pd

FEATURE_GROUPS = {
    "price": ["ret", "ret_mean_5", "ret_mean_20", "ret_vol_10", "ret_vol_20"],
    "volume": ["vol_dlog", "vol_z20"],
    "cross": ["ret_rank"],
    
}


def build_price_features(prices):
    """prices: long df with date, ticker, close, volume. Returns df with features + label."""
    df = prices.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    g = df.groupby("ticker")

    # daily log return r_t = log(P_t / P_{t-1})
    df["ret"] = np.log(df["close"] / g["close"].shift(1))
    g = df.groupby("ticker")  # regroup so the new column is available

    # rolling windows include day t and earlier only (pandas default)
    df["ret_mean_5"] = g["ret"].transform(lambda s: s.rolling(5).mean())
    df["ret_mean_20"] = g["ret"].transform(lambda s: s.rolling(20).mean())
    df["ret_vol_10"] = g["ret"].transform(lambda s: s.rolling(10).std())
    df["ret_vol_20"] = g["ret"].transform(lambda s: s.rolling(20).std())

    # volume features
    df["logv"] = np.log(df["volume"].where(df["volume"] > 0))
    g = df.groupby("ticker")
    df["vol_dlog"] = g["logv"].diff()
    df["vol_z20"] = g["logv"].transform(
        lambda s: (s - s.rolling(20).mean()) / s.rolling(20).std()
    )

    # cross-sectional feature: rank of r_t among stocks on the same day
    df["ret_rank"] = df.groupby("date")["ret"].rank(pct=True)

    # label: uses tomorrow's close (this is the target, never a feature)
    next_ret = np.log(g["close"].shift(-1) / df["close"])
    df["next_ret"] = next_ret
    df["y"] = (next_ret > 0).astype(int)
    df.loc[next_ret.isna(), "y"] = np.nan  # last day of each ticker has no tomorrow
    return df.drop(columns=["logv"])


def build_macro_features(macro, trading_dates, pub_lags, lags, transforms=None):
    """macro: wide df (date index, one column per series).

    Steps for each series (this is where leakage usually sneaks in):
      0. optional transform ("logdiff" = daily log change, uses only past/present values)
      1. shift the observation date by its publication lag (when it became known)
      2. forward-fill onto trading days
      3. shift by k trading days, k>=1, so day t only sees values from day t-k
    """
    transforms = transforms or {}
    trading_dates = pd.DatetimeIndex(sorted(trading_dates))
    out = pd.DataFrame(index=trading_dates)
    for s in macro.columns:
        ser = macro[s].dropna().copy()
        if transforms.get(s) == "logdiff":
            ser = np.log(ser).diff().dropna()
        ser.index = ser.index + pd.Timedelta(days=pub_lags.get(s, 0))
        ser = ser[~ser.index.duplicated(keep="last")]
        aligned = ser.reindex(ser.index.union(trading_dates)).ffill().reindex(trading_dates)
        for k in lags:
            out[f"macro_{s}_lag{k}"] = aligned.shift(k)
    out.index.name = "date"
    return out.reset_index()


def build_dataset(prices, macro, pub_lags, lags, transforms=None):
    feats = build_price_features(prices)
    mac = build_macro_features(macro, feats["date"].unique(), pub_lags, lags, transforms)
    df = feats.merge(mac, on="date", how="left")
    cols = get_feature_cols(df)
    df = df.dropna(subset=cols + ["y"]).reset_index(drop=True)
    df["y"] = df["y"].astype(int)
    return df


def get_feature_cols(df, exclude_group=None):
    cols = []
    for group, names in FEATURE_GROUPS.items():
        if group != exclude_group:
            cols += names
    if exclude_group != "macro":
        cols += [c for c in df.columns if c.startswith("macro_")]
    return cols
