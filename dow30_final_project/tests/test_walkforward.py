import numpy as np
import pandas as pd

from src.evaluate import walk_forward_splits


def dates(n=1000):
    return pd.bdate_range("2015-01-01", periods=n).values


def test_train_is_always_before_test_with_gap():
    folds = walk_forward_splits(dates(), 300, 100, gap=1)
    assert len(folds) > 3
    for f in folds:
        assert f["train_dates"].max() < f["test_dates"].min()
        # at least one skipped trading day between them
        all_d = dates()
        gap_days = np.searchsorted(all_d, f["test_dates"].min()) - np.searchsorted(all_d, f["train_dates"].max()) - 1
        assert gap_days >= 1


def test_test_windows_do_not_overlap_and_move_forward():
    folds = walk_forward_splits(dates(), 300, 100, gap=1)
    for a, b in zip(folds[:-1], folds[1:]):
        assert a["test_dates"].max() < b["test_dates"].min()


def test_expanding_vs_rolling_window():
    exp = walk_forward_splits(dates(), 300, 100, expanding=True)
    roll = walk_forward_splits(dates(), 300, 100, expanding=False)
    assert len(exp[-1]["train_dates"]) > len(exp[0]["train_dates"])
    assert len(roll[-1]["train_dates"]) == len(roll[0]["train_dates"]) == 300
