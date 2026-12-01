"""Walk-forward evaluation, metrics, and error analysis."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

from .models import MODEL_FACTORIES


def walk_forward_splits(dates, initial_train, test_size, gap=1, step=None, expanding=True):
    """Split by UNIQUE DATES (not rows) because the data is 30 stocks per day.

    Layout:  [ train ... ][ gap ][ test ... ]  then everything moves forward by `step`.
    """
    dates = np.sort(pd.unique(dates))
    n = len(dates)
    step = step or test_size
    folds = []
    train_end = initial_train  # exclusive index
    while True:
        test_start = train_end + gap
        test_end = test_start + test_size
        if test_end > n:
            break
        train_start = 0 if expanding else train_end - initial_train
        folds.append({"train_dates": dates[train_start:train_end],
                      "test_dates": dates[test_start:test_end]})
        train_end += step
    return folds


def compute_metrics(y, pred, proba):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba) if len(np.unique(y)) > 1 else np.nan,
    }


def run_walk_forward(df, feature_cols, cfg):
    wf = cfg["walk_forward"]
    folds = walk_forward_splits(df["date"].values, wf["initial_train_days"], wf["test_days"],
                                wf["gap_days"], wf["step_days"], wf["expanding"])
    if not folds:
        raise ValueError("Not enough data for even one fold. Check walk_forward settings.")

    rows, preds, importances = [], [], []
    for i, fold in enumerate(folds):
        train = df[df["date"].isin(fold["train_dates"])]
        test = df[df["date"].isin(fold["test_dates"])]
        Xtr, ytr = train[feature_cols], train["y"]
        Xte, yte = test[feature_cols], test["y"]

        for name, factory in MODEL_FACTORIES.items():
            model = factory(cfg)
            model.fit(Xtr, ytr)
            proba = model.predict_proba(Xte)[:, 1]
            pred = (proba > 0.5).astype(int)
            m = compute_metrics(yte, pred, proba)
            rows.append({"fold": i, "model": name, "n_test": len(test),
                         "test_start": fold["test_dates"][0], "test_end": fold["test_dates"][-1], **m})
            preds.append(pd.DataFrame({"fold": i, "model": name, "date": test["date"].values,
                                       "ticker": test["ticker"].values, "y": yte.values,
                                       "proba": proba, "pred": pred}))
            if name == "random_forest":
                importances.append(pd.Series(model.feature_importances_, index=feature_cols, name=i))

        # baseline: always predict "up"
        rows.append({"fold": i, "model": "always_up", "n_test": len(test),
                     "test_start": fold["test_dates"][0], "test_end": fold["test_dates"][-1],
                     **compute_metrics(yte, np.ones(len(yte), dtype=int), np.full(len(yte), 0.5))})

    fold_metrics = pd.DataFrame(rows)
    preds = pd.concat(preds, ignore_index=True)
    return fold_metrics, preds, pd.concat(importances, axis=1)


def overall_metrics(preds, fold_metrics):
    """Pooled metrics over all test predictions + the always-up baseline."""
    out = []
    for name, p in preds.groupby("model"):
        out.append({"model": name, **compute_metrics(p["y"], p["pred"], p["proba"])})
    any_model = preds[preds["model"] == preds["model"].iloc[0]]
    y = any_model["y"]
    out.append({"model": "always_up", **compute_metrics(y, np.ones(len(y), dtype=int), np.full(len(y), 0.5))})
    return pd.DataFrame(out)


def error_analysis(preds, df):
    """Accuracy by ticker, by year, and by high/low volatility (using ret_vol_20)."""
    p = preds.merge(df[["date", "ticker", "ret_vol_20"]], on=["date", "ticker"], how="left")
    p["correct"] = (p["y"] == p["pred"]).astype(int)
    p["year"] = pd.to_datetime(p["date"]).dt.year
    cut = p["ret_vol_20"].median()
    p["vol_regime"] = np.where(p["ret_vol_20"] > cut, "high_vol", "low_vol")
    result = {}
    for key in ["ticker", "year", "vol_regime"]:
        result[key] = p.pivot_table(index=key, columns="model", values="correct", aggfunc="mean")
    return result
