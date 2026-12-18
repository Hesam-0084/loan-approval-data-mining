"""بخش DT: Decision Tree با تنظیم هایپرپارامتر (فقط روی داده‌ی آموزش).
Decision Tree with cross-validated hyper-parameter search on the training set only."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from .evaluation import (confusion_df, evaluate_classifier, plot_confusion_matrix, save_classification_report)
from .preprocessing import CLASS_NAMES
from .utils import get_logger, save_fig

log = get_logger()


def run_decision_tree(b, seed, fig_dir, tab_dir, out_dir):
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), b.cat_cols)],
        remainder="passthrough", verbose_feature_names_out=False)
    pipe = Pipeline([("pre", pre), ("dt", DecisionTreeClassifier(random_state=seed))])
    grid = {
        "dt__criterion": ["gini", "entropy"],
        "dt__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
        "dt__min_samples_leaf": [1, 5, 10, 20],
        "dt__ccp_alpha": [0.0, 0.001, 0.005],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
    log.info("DT: grid search (%d combos x 5 folds) on training data ...", np.prod([len(v) for v in grid.values()]))
    gs.fit(b.X_train, b.y_train)
    model = gs.best_estimator_
    dt = model.named_steps["dt"]
    feat_names = list(model.named_steps["pre"].get_feature_names_out())

    y_pred = model.predict(b.X_test)
    y_score = model.predict_proba(b.X_test)[:, 1]
    metrics = evaluate_classifier("Decision Tree", b.y_test, y_pred, y_score)
    metrics["train_accuracy"] = float((model.predict(b.X_train) == b.y_train).mean())
    metrics["cv_f1_macro_best"] = float(gs.best_score_)

    save_classification_report("DT", b.y_test, y_pred, tab_dir / "dt_classification_report.csv")
    confusion_df(b.y_test, y_pred).to_csv(tab_dir / "dt_confusion_matrix.csv", encoding="utf-8-sig")
    plot_confusion_matrix(b.y_test, y_pred, "Decision Tree - Confusion Matrix", fig_dir / "dt_confusion_matrix.png")

    cvres = pd.DataFrame(gs.cv_results_).sort_values("rank_test_score")
    keep = [c for c in cvres.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score"]
    cvres[keep].head(20).to_csv(tab_dir / "dt_grid_search_top20.csv", index=False, encoding="utf-8-sig")

    # --- اهمیت ویژگی‌ها
    imp = pd.DataFrame({"feature": feat_names, "importance": dt.feature_importances_}).sort_values(
        "importance", ascending=False).reset_index(drop=True)
    imp.to_csv(tab_dir / "dt_feature_importance.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.barplot(data=imp, x="importance", y="feature", color="#4C72B0", ax=ax)
    for i, v in enumerate(imp["importance"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, imp["importance"].max() * 1.15)
    ax.set_xlabel("Importance (total impurity decrease, normalized)")
    ax.set_ylabel("Feature")
    ax.set_title("Decision Tree - Feature importance")
    save_fig(fig, fig_dir / "dt_feature_importance.png")

    # --- ساختار درخت: نسخه‌ی خوانا (حداکثر ۳ سطح) + متن کامل قوانین
    shown_depth = min(3, dt.get_depth())
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(dt, feature_names=feat_names, class_names=CLASS_NAMES, filled=True, rounded=True,
              max_depth=shown_depth, fontsize=9, impurity=False, proportion=False, ax=ax)
    ax.set_title(f"Decision Tree structure (top {shown_depth} levels shown; full tree depth = {dt.get_depth()}, "
                 f"leaves = {dt.get_n_leaves()})", fontsize=14)
    save_fig(fig, fig_dir / "dt_tree_structure.png")
    rules_txt = export_text(dt, feature_names=feat_names, max_depth=30)
    (out_dir / "dt_tree_rules.txt").write_text(rules_txt, encoding="utf-8")

    # --- تصمیم‌های اصلی (ریشه و فرزندان آن)
    t = dt.tree_
    def node_desc(n):
        if t.children_left[n] == -1:
            return None
        return {"feature": feat_names[t.feature[n]], "threshold": float(t.threshold[n]),
                "n_samples": int(t.n_node_samples[n])}
    root = node_desc(0)
    left = node_desc(t.children_left[0])
    right = node_desc(t.children_right[0])
    info = {"best_params": {k.replace("dt__", ""): v for k, v in gs.best_params_.items()},
            "depth": int(dt.get_depth()), "n_leaves": int(dt.get_n_leaves()),
            "root": root, "root_left": left, "root_right": right,
            "top_features": imp.head(5).to_dict("records")}
    log.info("DT done: best=%s | test acc=%.4f", info["best_params"], metrics["accuracy"])
    return {"metrics": metrics, "y_pred": y_pred, "y_score": y_score, "importance": imp, "info": info}
