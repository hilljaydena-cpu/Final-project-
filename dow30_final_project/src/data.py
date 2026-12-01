"""Download (with caching), clean, and fake-data helpers.

Raw downloads are cached to disk, so re-running does not hit the internet again.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import ROOT


# ---------- prices (yfinance) ----------
def download_prices(tickers, start, end, cache_dir):
    cache_dir = ROOT / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    for t in tickers:
        f = cache_dir / f"{t}.csv"
        if f.exists():
            continue  # cached
        import yfinance as yf  # imported here so tests don't need it
        print(f"downloading {t} ...")
        df = yf.download(t, start=start, end=end, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):  # newer yfinance versions
            df.columns = df.columns.get_level_values(0)
        if df.empty:
            print(f"  WARNING: no data for {t}")
            continue
        df.index.name = "date"
        df[["Open", "High", "Low", "Close", "Volume"]].to_csv(f)


def load_raw_prices(tickers, cache_dir):
    """Read cached csv files into one long dataframe (date, ticker, close, volume)."""
    frames = []
    for t in tickers:
        f = ROOT / cache_dir / f"{t}.csv"
        if not f.exists():
            print(f"  missing cache for {t}, skipping")
            continue
        df = pd.read_csv(f, parse_dates=["date"])
        df["ticker"] = t
        frames.append(df)
    if not frames:
        raise RuntimeError("No price data found. Did the download work?")
    raw = pd.concat(frames, ignore_index=True)
    return raw.rename(columns=str.lower)


def clean_prices(raw):
    df = raw[["date", "ticker", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    df = df.drop_duplicates(subset=["ticker", "date"], keep="last")
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


# ---------- macro (FRED) ----------
def download_fred(series_ids, start, end, cache_dir):
    cache_dir = ROOT / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("FRED_API_KEY")
    for s in series_ids:
        f = cache_dir / f"{s}.csv"
        if f.exists():
            continue
        if not key:
            raise RuntimeError("No FRED API key found. Create a .env file with "
                               "FRED_API_KEY=your_key (see README).")
        print(f"downloading FRED {s} ...")
        r = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={"series_id": s, "api_key": key, "file_type": "json",
                    "observation_start": start, "observation_end": end},
            timeout=30,
        )
        r.raise_for_status()
        obs = pd.DataFrame(r.json()["observations"])[["date", "value"]]
        obs["value"] = pd.to_numeric(obs["value"], errors="coerce")  # "." -> NaN
        obs.to_csv(f, index=False)


def load_raw_fred(series_ids, cache_dir):
    """Return a wide dataframe: index=date, one column per series."""
    cols = {}
    for s in series_ids:
        df = pd.read_csv(ROOT / cache_dir / f"{s}.csv")
        # first column = date, second = value, whatever the headers are called
        # (a file downloaded from the FRED website uses observation_date,<SERIES>)
        dates = pd.to_datetime(df.iloc[:, 0])
        vals = pd.to_numeric(df.iloc[:, 1], errors="coerce")  # blanks / "." -> NaN
        cols[s] = pd.Series(vals.values, index=dates).sort_index()
    return pd.DataFrame(cols).sort_index()


# ---------- fake data so the pipeline can be tested offline ----------
def make_synthetic(tickers, series_ids, start, end, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    rows = []
    for t in tickers:
        ret = rng.normal(0.0003, 0.015, len(dates))
        close = 100 * np.exp(np.cumsum(ret))
        vol = rng.lognormal(15, 0.3, len(dates))
        rows.append(pd.DataFrame({"date": dates, "ticker": t, "close": close, "volume": vol}))
    prices = pd.concat(rows, ignore_index=True)

    macro = {}
    for s in series_ids:
        macro[s] = pd.Series(np.cumsum(rng.normal(0, 1, len(dates))) + 50, index=dates)
    macro = pd.DataFrame(macro)
    if "UNRATE" in macro:  # make it monthly like the real one
        monthly = macro["UNRATE"].resample("MS").first()
        macro["UNRATE"] = monthly.reindex(macro.index)
    return prices, macro
