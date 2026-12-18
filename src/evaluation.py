"""معیارهای ارزیابی مشترک برای همه‌ی مدل‌های طبقه‌بندی.
Shared evaluation helpers (same metrics for every classifier)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, auc, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

from .preprocessing import CLASS_NAMES
from .utils import save_fig


def evaluate_classifier(name, y_true, y_pred, y_score=None) -> dict:
    """y_true/y_pred: 0=Rejected, 1=Approved. y_score: احتمال کلاس Approved (اختیاری).
    Precision/Recall/F1 برای هر دو کلاس + Macro + Weighted گزارش می‌شود."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {"model": name, "n_test": len(y_true), "accuracy": accuracy_score(y_true, y_pred)}
    for i, cls in enumerate(CLASS_NAMES):
        out[f"precision_{cls}"], out[f"recall_{cls}"], out[f"f1_{cls}"] = p[i], r[i], f[i]
    for avg in ("macro", "weighted"):
        pa, ra, fa, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = pa, ra, fa
    out["roc_auc"] = roc_auc_score(y_true, y_score) if y_score is not None else np.nan
    return out


def save_classification_report(name, y_true, y_pred, path):
    rep = classification_report(y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(path, encoding="utf-8-sig")
    return rep


def confusion_df(y_true, y_pred) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(cm, index=[f"True {c}" for c in CLASS_NAMES], columns=[f"Pred {c}" for c in CLASS_NAMES])


def plot_confusion_matrix(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    annot = np.array([[f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" for j in range(2)] for i in range(2)])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar_kws={"label": "Count"}, ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, annot_kws={"fontsize": 12})
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title + "\n(percent = share of each actual class)")
    save_fig(fig, path)


def plot_roc_curves(curves: dict, path):
    """curves: {model_name: (y_true, y_score)}"""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (yt, ys) in curves.items():
        fpr, tpr, _ = roc_curve(yt, ys)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_xlabel("False Positive Rate (positive = Approved)")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves on the test set")
    ax.legend(loc="lower right")
    save_fig(fig, path)


def plot_model_comparison(metrics_df: pd.DataFrame, fig_dir):
    """دو نمودار مقایسه: (۱) Accuracy + میانگین Macro؛ (۲) معیارهای کلاس Rejected و Approved."""
    models = metrics_df["model"].tolist()
    # --- نمودار ۱: Accuracy / Precision / Recall / F1 (macro)
    cols = [("accuracy", "Accuracy"), ("precision_macro", "Precision (macro)"),
            ("recall_macro", "Recall (macro)"), ("f1_macro", "F1-score (macro)")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    w = 0.8 / len(cols)
    x = np.arange(len(models))
    for i, (c, lab) in enumerate(cols):
        bars = ax.bar(x + i * w - 0.4 + w / 2, metrics_df[c], w, label=lab)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    lo = 0.0  # محور از صفر شروع می‌شود تا تفاوت‌ها اغراق‌آمیز نشان داده نشوند
    ax.set_ylim(lo, 1.12)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Score")
    ax.set_title("Classification models: overall performance on the test set\n(Precision/Recall/F1 = macro average over both classes)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False)
    save_fig(fig, fig_dir / "model_comparison_overall.png")

    # --- نمودار ۲: به تفکیک کلاس
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, cls in zip(axes, ["Rejected", "Approved"]):
        cs = [(f"precision_{cls}", "Precision"), (f"recall_{cls}", "Recall"), (f"f1_{cls}", "F1-score")]
        w = 0.8 / len(cs)
        for i, (c, lab) in enumerate(cs):
            bars = ax.bar(x + i * w - 0.4 + w / 2, metrics_df[c], w, label=lab)
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}",
                        ha="center", va="bottom", fontsize=8, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_title(f"Class = {cls}")
        ax.set_ylim(lo, 1.12)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Per-class Precision / Recall / F1 on the test set", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(fig_dir / "model_comparison_per_class.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
