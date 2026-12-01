"""All figures. Saved as PNG into reports/figures."""
import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


def plot_metric_table(fold_metrics, path):
    t = fold_metrics[fold_metrics["model"] != "always_up"].copy()
    t["test_start"] = t["test_start"].astype(str).str[:10]
    t = t[["fold", "model", "test_start", "accuracy", "precision", "recall", "roc_auc"]].round(3)
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(t) + 1))
    ax.axis("off")
    tbl = ax.table(cellText=t.values, colLabels=t.columns, loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc(preds, fold, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    for name in ["logreg", "random_forest"]:
        p = preds[(preds["fold"] == fold) & (preds["model"] == name)]
        fpr, tpr, _ = roc_curve(p["y"], p["proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(p['y'], p['proba']):.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curve, fold {fold}")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_importance(importances, path, top=20):
    mean = importances.mean(axis=1).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 6))
    mean.plot.barh(ax=ax)
    ax.set_title("Random forest feature importance (mean over folds)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(full, ablated, group, path):
    import pandas as pd
    d = pd.DataFrame({"all features": full.set_index("model")["accuracy"],
                      f"without {group}": ablated.set_index("model")["accuracy"]})
    fig, ax = plt.subplots(figsize=(6, 4))
    d.plot.bar(ax=ax)
    ax.set_ylabel("overall accuracy")
    ax.set_title("Ablation")
    ax.set_ylim(d.min().min() - 0.02, d.max().max() + 0.02)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
