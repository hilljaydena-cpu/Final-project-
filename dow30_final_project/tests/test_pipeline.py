"""Smoke test: the whole pipeline runs on fake data with small settings."""
import copy

from src.config import load_config
from src.pipeline import run


def test_pipeline_runs_on_synthetic_data():
    cfg = copy.deepcopy(load_config())
    cfg["start_date"], cfg["end_date"] = "2020-01-01", "2022-12-31"
    cfg["walk_forward"].update(initial_train_days=300, test_days=100, step_days=100)
    cfg["models"]["random_forest"]["n_estimators"] = 10
    overall = run(cfg, synthetic=True, skip_ablation=True)
    assert set(overall["model"]) == {"logreg", "random_forest", "always_up"}
    assert overall["accuracy"].between(0, 1).all()


def test_pipeline_is_reproducible():
    cfg = copy.deepcopy(load_config())
    cfg["start_date"], cfg["end_date"] = "2020-01-01", "2021-12-31"
    cfg["walk_forward"].update(initial_train_days=200, test_days=100, step_days=100)
    cfg["models"]["random_forest"]["n_estimators"] = 10
    a = run(cfg, synthetic=True, skip_ablation=True)
    b = run(cfg, synthetic=True, skip_ablation=True)
    assert a.equals(b)
