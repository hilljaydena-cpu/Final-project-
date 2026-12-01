import pandas as pd

from src import data
from src.config import ROOT, load_config, load_tickers


def test_ticker_file_has_the_assignment_list():
    tickers = load_tickers(load_config())
    assert len(tickers) == 31 and len(set(tickers)) == 31
    assert {"AAPL", "DOW", "VZ", "WMT", "NVDA", "SHW"} <= set(tickers)


def test_fred_loader_reads_website_export_format(tmp_path=None):
    """A csv downloaded from the FRED website has headers observation_date,<SERIES>."""
    folder = ROOT / "data" / "raw" / "fred_test_tmp"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        (folder / "ABC.csv").write_text("observation_date,ABC\n2020-01-02,1.5\n2020-01-03,\n2020-01-06,2.5\n")
        out = data.load_raw_fred(["ABC"], "data/raw/fred_test_tmp")
        assert list(out.columns) == ["ABC"]
        assert out["ABC"].isna().sum() == 1 and out["ABC"].iloc[-1] == 2.5
    finally:
        for f in folder.glob("*"):
            f.unlink()
        folder.rmdir()


def test_clean_prices_removes_bad_rows():
    raw = pd.DataFrame({"date": ["2020-01-02", "2020-01-02", "2020-01-03", "2020-01-06"],
                        "ticker": ["A", "A", "A", "A"],
                        "close": [10.0, 10.0, -1.0, None], "volume": [1, 1, 1, 1]})
    out = data.clean_prices(raw)
    assert len(out) == 1 and out["close"].iloc[0] == 10.0
