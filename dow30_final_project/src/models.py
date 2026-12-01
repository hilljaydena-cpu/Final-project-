"""The two required models."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_logreg(cfg):
    p = cfg["models"]["logreg"]
    # scaler lives INSIDE the pipeline, so it is re-fit on train data only in every fold
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=p["C"], max_iter=p["max_iter"], random_state=cfg["seed"])),
    ])


def make_rf(cfg):
    p = cfg["models"]["random_forest"]
    return RandomForestClassifier(
        n_estimators=p["n_estimators"], max_depth=p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
        random_state=cfg["seed"], n_jobs=-1,
    )


MODEL_FACTORIES = {"logreg": make_logreg, "random_forest": make_rf}
