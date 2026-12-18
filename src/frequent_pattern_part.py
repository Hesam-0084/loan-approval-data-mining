"""بخش FP: الگوریتم FP-Growth + قوانین انجمنی + طبقه‌بند مبتنی بر قوانین (CBA-style).

نکته‌ی مهم: FP-Growth الگوریتم طبقه‌بندی نیست. ما
  (الف) الگوها و قوانین را فقط از «داده‌ی آموزش» استخراج می‌کنیم،
  (ب) قوانینی که نتیجه‌شان loan_status است (Class Association Rules) را جدا می‌کنیم،
  (ج) یک طبقه‌بند ساده از این قوانین می‌سازیم و روی «داده‌ی آزمون» ارزیابی می‌کنیم.
بازه‌بندی ویژگی‌های عددی (چندک‌ها) هم فقط با داده‌ی آموزش یاد گرفته می‌شود.
"""
import inspect
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import association_rules, fpgrowth

from .evaluation import (confusion_df, evaluate_classifier, plot_confusion_matrix, save_classification_report)
from .preprocessing import NEGATIVE, POSITIVE, TARGET
from .utils import get_logger, save_fig

log = get_logger()
ITEM_POS = f"{TARGET}={POSITIVE}"
ITEM_NEG = f"{TARGET}={NEGATIVE}"


# ------------------------------------------------------------------ بازه‌بندی (فقط روی train یاد گرفته می‌شود)
def fit_bins(X_train: pd.DataFrame, num_cols, n_bins=3, max_discrete=8):
    spec = {}
    for c in num_cols:
        if X_train[c].nunique() <= max_discrete:
            spec[c] = {"type": "discrete"}
            continue
        qs = np.quantile(X_train[c], np.linspace(0, 1, n_bins + 1))
        inner = np.unique(qs[1:-1])
        nb = len(inner) + 1
        labels = ["Low", "Medium", "High"] if (n_bins == 3 and nb == 3) else (
            ["Low", "High"] if nb == 2 else [f"Q{i + 1}" for i in range(nb)])
        spec[c] = {"type": "bins", "inner": inner, "labels": labels,
                   "min": float(X_train[c].min()), "max": float(X_train[c].max())}
    return spec


def to_items(X: pd.DataFrame, spec, cat_cols) -> pd.DataFrame:
    """هر ستون را به آیتم متنی «ستون=مقدار» تبدیل می‌کند."""
    out = {}
    for c, s in spec.items():
        if s["type"] == "discrete":
            out[c] = c + "=" + X[c].astype(str)
        else:
            idx = np.searchsorted(s["inner"], X[c].to_numpy(), side="right")
            out[c] = pd.Series([f"{c}={s['labels'][i]}" for i in idx], index=X.index)
    for c in cat_cols:
        out[c] = c + "=" + X[c].astype(str)
    return pd.DataFrame(out)


def bin_edges_table(spec) -> pd.DataFrame:
    rows = []
    for c, s in spec.items():
        if s["type"] != "bins":
            continue
        edges = [s["min"], *s["inner"].tolist(), s["max"]]
        for i, lab in enumerate(s["labels"]):
            right = "]" if i == len(s["labels"]) - 1 else ")"
            rows.append({"feature": c, "bin": lab, "range": f"[{edges[i]:,.0f}, {edges[i + 1]:,.0f}{right}"})
    return pd.DataFrame(rows)


def to_onehot(items: pd.DataFrame) -> pd.DataFrame:
    cols = {}
    for c in items.columns:
        for v in sorted(items[c].unique()):
            cols[v] = (items[c] == v).to_numpy()
    return pd.DataFrame(cols, index=items.index)


# ------------------------------------------------------------------ استخراج الگوها و قوانین
def mine(onehot: pd.DataFrame, min_support, min_conf, max_len):
    itemsets = fpgrowth(onehot, min_support=min_support, use_colnames=True, max_len=max_len)
    itemsets["length"] = itemsets["itemsets"].apply(len)
    itemsets["itemset"] = itemsets["itemsets"].apply(lambda s: " & ".join(sorted(s)))
    sig = inspect.signature(association_rules).parameters
    kw = dict(metric="confidence", min_threshold=min_conf)
    if "num_itemsets" in sig:
        kw["num_itemsets"] = len(onehot)
    if "return_metrics" in sig:
        kw["return_metrics"] = ["antecedent support", "consequent support", "support", "confidence", "lift"]
    rules = association_rules(itemsets[["support", "itemsets"]], **kw)
    rules["antecedent_len"] = rules["antecedents"].apply(len)
    rules["rule"] = (rules["antecedents"].apply(lambda s: " & ".join(sorted(s))) + "  =>  " +
                     rules["consequents"].apply(lambda s: " & ".join(sorted(s))))
    return itemsets, rules


def sort_rules(df):
    return df.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)


def split_rules(rules: pd.DataFrame, min_lift):
    status_items = {ITEM_POS, ITEM_NEG}
    is_class = rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)) in status_items)
    class_rules = rules[is_class].copy()
    class_rules["consequent_class"] = class_rules["consequents"].apply(lambda s: next(iter(s)).split("=")[1])
    class_rules = class_rules[class_rules["lift"] >= min_lift]
    other = rules[~rules.apply(lambda r: bool((r["antecedents"] | r["consequents"]) & status_items), axis=1)]
    return sort_rules(class_rules), sort_rules(other)


def prune_redundant(class_rules: pd.DataFrame, min_improvement=0.02) -> pd.DataFrame:
    """حذف قوانین زائد: قاعده‌ی اختصاصی‌تر (آنتی‌سدنت بزرگ‌تر) فقط وقتی نگه داشته می‌شود که Confidence آن
    حداقل min_improvement از «همه‌ی» قاعده‌های عمومی‌تر هم‌کلاسِ خودش بیشتر باشد؛ وگرنه آیتم‌های اضافه
    اطلاعات جدیدی نمی‌دهند (مثلاً cibil=High & X  =>  Approved وقتی cibil=High به‌تنهایی همان نتیجه را می‌دهد)."""
    kept = []
    for cls, grp in class_rules.groupby("consequent_class"):
        grp = grp.sort_values(["antecedent_len", "confidence"], ascending=[True, False])
        kept_here = []  # (antecedent set, confidence)
        for _, r in grp.iterrows():
            a = set(r["antecedents"])
            best_general = max((c for (ka, c) in kept_here if ka < a), default=None)
            if best_general is None or r["confidence"] - best_general > min_improvement:
                kept_here.append((a, r["confidence"]))
                kept.append(r)
    return sort_rules(pd.DataFrame(kept)) if kept else class_rules.iloc[0:0]


# ------------------------------------------------------------------ طبقه‌بند مبتنی بر قوانین
def rule_classifier_predict(class_rules: pd.DataFrame, items_test: pd.DataFrame, default_label: int):
    """قوانین به ترتیب (confidence ↓، support ↓، کوتاه‌تر) مرتب می‌شوند؛ اولین قانونی که
    با سطر منطبق باشد تصمیم می‌گیرد. اگر قانونی منطبق نشد: کلاس اکثریت‌ِ داده‌ی آموزش."""
    ordered = class_rules.sort_values(["confidence", "support", "antecedent_len"],
                                      ascending=[False, False, True]).reset_index(drop=True)
    rule_sets = [frozenset(a) for a in ordered["antecedents"]]
    labels = [1 if c == POSITIVE else 0 for c in ordered["consequent_class"]]
    row_sets = [set(r) for r in items_test.to_numpy()]
    preds, used = [], []
    for rs in row_sets:
        for i, a in enumerate(rule_sets):
            if a <= rs:
                preds.append(labels[i]); used.append(i)
                break
        else:
            preds.append(default_label); used.append(-1)
    return np.array(preds), np.array(used), ordered


# ------------------------------------------------------------------ نمودارها
def _wrap(s, w=48):
    return "\n".join(textwrap.wrap(s, w, break_long_words=False))


def plot_itemsets(itemsets, path, top=15):
    d = itemsets[itemsets["length"] >= 2].sort_values("support", ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.5 * top + 1.5))
    ax.barh([_wrap(s, 60) for s in d["itemset"]], d["support"], color="#4C72B0")
    for i, v in enumerate(d["support"]):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Support")
    ax.set_title(f"FP-Growth: top {top} frequent itemsets (length >= 2) by support")
    save_fig(fig, path)


def plot_top_rules(class_rules, path, top=8):
    fig, axes = plt.subplots(1, 2, figsize=(17, 0.62 * top + 2.6))
    for ax, cls, color in zip(axes, [POSITIVE, NEGATIVE], ["#2E8B57", "#C0392B"]):
        d = class_rules[class_rules["consequent_class"] == cls].head(top).iloc[::-1]
        if d.empty:
            ax.set_title(f"No rules for {cls}"); ax.axis("off"); continue
        labels = [_wrap(" & ".join(sorted(a)), 42) for a in d["antecedents"]]
        ax.barh(labels, d["confidence"], color=color, alpha=0.85)
        for i, (cf, lf, sp) in enumerate(zip(d["confidence"], d["lift"], d["support"])):
            ax.text(cf + 0.005, i, f"conf={cf:.2f} | lift={lf:.2f} | sup={sp:.2f}", va="center", fontsize=8)
        ax.set_xlim(0, 1.45)
        ax.set_xlabel("Confidence")
        ax.set_title(f"Top pruned rules  =>  loan_status = {cls}  (sorted by lift)")
        ax.tick_params(axis="y", labelsize=8)
    save_fig(fig, path)


def plot_rule_scatter(class_rules, path):
    if class_rules.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(class_rules["support"], class_rules["confidence"], c=class_rules["lift"], cmap="viridis",
                    s=25 + 20 * class_rules["antecedent_len"], alpha=0.75, edgecolor="k", linewidth=0.3)
    plt.colorbar(sc, ax=ax, label="Lift")
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.set_title("Class association rules (marker size = antecedent length)")
    save_fig(fig, path)


# ------------------------------------------------------------------ اجرای کامل بخش
def run_frequent_pattern(b, fig_dir, tab_dir, min_support=0.05, min_conf=0.6, min_lift=1.1, n_bins=3, max_len=4,
                         min_improvement=0.02):
    spec = fit_bins(b.X_train, b.num_cols, n_bins)
    bin_edges_table(spec).to_csv(tab_dir / "fp_bin_edges_learned_from_train.csv", index=False, encoding="utf-8-sig")
    items_train = to_items(b.X_train, spec, b.cat_cols)
    items_test = to_items(b.X_test, spec, b.cat_cols)

    train_tx = items_train.copy()
    train_tx[TARGET] = np.where(b.y_train == 1, ITEM_POS, ITEM_NEG)
    onehot = to_onehot(train_tx)
    log.info("FP: %d transactions x %d distinct items (train only)", *onehot.shape)

    itemsets, rules = mine(onehot, min_support, min_conf, max_len)
    class_rules_all, other_rules = split_rules(rules, min_lift)
    class_rules = prune_redundant(class_rules_all, min_improvement)
    log.info("FP: %d frequent itemsets | %d rules | %d class-rules (lift>=%.2f) -> %d after pruning", len(itemsets),
             len(rules), len(class_rules_all), min_lift, len(class_rules))

    cols = ["rule", "antecedent_len", "support", "confidence", "lift", "antecedent support", "consequent support"]
    itemsets.sort_values("support", ascending=False)[["itemset", "length", "support"]].to_csv(
        tab_dir / "fp_frequent_itemsets.csv", index=False, encoding="utf-8-sig")
    class_rules_all[["consequent_class"] + cols].to_csv(tab_dir / "fp_class_association_rules_all.csv", index=False,
                                                        encoding="utf-8-sig")
    class_rules[["consequent_class"] + cols].to_csv(tab_dir / "fp_class_association_rules_pruned.csv", index=False,
                                                    encoding="utf-8-sig")
    other_rules[cols].head(1000).to_csv(tab_dir / "fp_other_association_rules_top1000.csv", index=False,
                                        encoding="utf-8-sig")

    plot_itemsets(itemsets, fig_dir / "fp_top_itemsets.png")
    plot_top_rules(class_rules, fig_dir / "fp_top_rules.png")
    plot_rule_scatter(class_rules, fig_dir / "fp_rules_support_confidence_scatter.png")

    # ---- طبقه‌بند مبتنی بر قوانین
    default_label = int(b.y_train.mean() >= 0.5)  # کلاس اکثریت train
    y_pred, used, ordered = rule_classifier_predict(class_rules, items_test, default_label)
    covered = used >= 0
    metrics = evaluate_classifier("FP Rule-Classifier", b.y_test, y_pred, None)
    metrics["coverage"] = float(covered.mean())
    metrics["accuracy_on_covered"] = float((y_pred[covered] == b.y_test.to_numpy()[covered]).mean()) if covered.any() else np.nan
    metrics["n_rules_used_for_classifier"] = len(ordered)
    save_classification_report("FP", b.y_test, y_pred, tab_dir / "fp_rule_classifier_classification_report.csv")
    confusion_df(b.y_test, y_pred).to_csv(tab_dir / "fp_rule_classifier_confusion_matrix.csv", encoding="utf-8-sig")
    plot_confusion_matrix(b.y_test, y_pred, "FP Rule-Classifier - Confusion Matrix", fig_dir / "fp_confusion_matrix.png")

    # عملکرد هر قانون روی داده‌ی آزمون (فقط برای تحلیل؛ در ساخت قوانین دخالت ندارد)
    usage = pd.DataFrame({"rule_idx": used[covered], "ok": (y_pred[covered] == b.y_test.to_numpy()[covered])})
    usage = usage.groupby("rule_idx").agg(n_test_rows_decided=("ok", "size"), test_accuracy=("ok", "mean")).reset_index()
    usage = usage.merge(ordered[["rule", "confidence", "support", "lift"]].reset_index().rename(columns={"index": "rule_idx"}),
                        on="rule_idx").sort_values("n_test_rows_decided", ascending=False)
    usage.drop(columns="rule_idx").to_csv(tab_dir / "fp_rule_classifier_rule_usage_on_test.csv", index=False,
                                           encoding="utf-8-sig")
    log.info("FP done: coverage=%.3f | test acc=%.4f", metrics["coverage"], metrics["accuracy"])
    return {"metrics": metrics, "y_pred": y_pred, "itemsets": itemsets, "class_rules": class_rules,
            "class_rules_all": class_rules_all, "other_rules": other_rules, "n_rules": len(rules), "n_itemsets": len(itemsets),
            "params": dict(min_support=min_support, min_conf=min_conf, min_lift=min_lift, n_bins=n_bins,
                           max_len=max_len, min_improvement=min_improvement),
            "bin_edges": bin_edges_table(spec), "n_items": onehot.shape[1], "n_transactions": onehot.shape[0],
            "usage": usage}
