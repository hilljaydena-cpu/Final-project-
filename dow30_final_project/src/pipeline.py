"""One function that runs everything: load -> clean -> features -> train -> evaluate -> plots."""
import random
from pathlib import Path

import numpy as np

from . import data, features, evaluate, plots
from .config import ROOT, load_tickers


def run(cfg, synthetic=False, skip_ablation=False):
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    paths = cfg["paths"]
    reports = ROOT / paths["reports"]
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    (reports / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / paths["processed"]).mkdir(parents=True, exist_ok=True)

    tickers = load_tickers(cfg)
    series = list(cfg["fred_series"].keys())

    # 1) data
    print("[1/5] loading data")
    if synthetic:
        prices, macro = data.make_synthetic(tickers, series, cfg["start_date"], cfg["end_date"], cfg["seed"])
    else:
        data.download_prices(tickers, cfg["start_date"], cfg["end_date"], paths["raw_prices"])
        data.download_fred(series, cfg["start_date"], cfg["end_date"], paths["raw_fred"])
        prices = data.clean_prices(data.load_raw_prices(tickers, paths["raw_prices"]))
        macro = data.load_raw_fred(series, paths["raw_fred"])

    # 2) features
    print("[2/5] building features")
    df = features.build_dataset(prices, macro, cfg["fred_series"], cfg["macro_lags"],
                                cfg.get("macro_transforms"))
    if not synthetic:
        df.to_csv(ROOT / paths["processed"] / "dataset.csv", index=False)
    all_cols = features.get_feature_cols(df)
    print(f"      {len(df):,} rows, {len(all_cols)} features, {df['ticker'].nunique()} tickers")

    # 3) walk-forward
    print("[3/5] walk-forward training/evaluation")
    fold_metrics, preds, importances = evaluate.run_walk_forward(df, all_cols, cfg)
    overall = evaluate.overall_metrics(preds, fold_metrics)

    tables = reports / "tables"
    fold_metrics.to_csv(tables / "metrics_by_fold.csv", index=False)
    overall.to_csv(tables / "metrics_overall.csv", index=False)
    importances.mean(axis=1).sort_values(ascending=False).to_csv(tables / "rf_importance.csv", header=["importance"])
    preds.to_csv(tables / "predictions.csv", index=False)

    # 4) analysis
    print("[4/5] error analysis + ablation")
    for key, table in evaluate.error_analysis(preds, df).items():
        table.to_csv(tables / f"error_by_{key}.csv")
    group = cfg["ablation_group"]
    if not skip_ablation:
        abl_cols = features.get_feature_cols(df, exclude_group=group)
        fm2, preds2, _ = evaluate.run_walk_forward(df, abl_cols, cfg)
        overall2 = evaluate.overall_metrics(preds2, fm2)
        overall2.to_csv(tables / f"ablation_without_{group}.csv", index=False)

    # 5) plots
    print("[5/5] plots")
    fig = reports / "figures"
    n_folds = fold_metrics["fold"].nunique()
    roc_fold = cfg["roc_fold"] % n_folds
    plots.plot_metric_table(fold_metrics, fig / "metrics_by_fold.png")
    plots.plot_roc(preds, roc_fold, fig / "roc_curve.png")
    plots.plot_importance(importances, fig / "rf_importance.png")
    if not skip_ablation:
        plots.plot_ablation(overall, overall2, group, fig / "ablation.png")

    print("\nOverall results (all folds pooled):")
    print(overall.round(4).to_string(index=False))
    print(f"\nFiles saved in {reports}")
    return overall
