"""بخش BM: Naive Bayes برای ویژگی‌های ترکیبی (عددی + دسته‌ای).

روش اصلی: MixedNaiveBayes
    log P(y|x) ∝ log P(y) + Σ_{عددی} log N(x_j | μ_{y,j}, σ²_{y,j}) + Σ_{دسته‌ای} log P(x_k | y)
یعنی GaussianNB برای ویژگی‌های عددی و CategoricalNB برای ویژگی‌های دسته‌ای (با فرض استقلال شرطی)،
که احتمال‌های شرطی آنها در یک مدل واحد ترکیب می‌شود.

سه نوع Naive Bayes به‌عنوان «کاندید» آموزش داده می‌شوند:
  1) Mixed: GaussianNB (عددی) + CategoricalNB (دسته‌ای)
  2) GaussianNB روی همه‌ی ویژگی‌ها (دسته‌ای‌ها به شکل 0/1)
  3) CategoricalNB پس از گسسته‌سازی چندکی (۱۰ بازه) ویژگی‌های عددی
انتخاب نوع نهایی فقط با «اعتبارسنجی متقاطع ۵-تکه روی داده‌ی آموزش» (macro-F1) انجام می‌شود؛
داده‌ی آزمون در انتخاب دخالت ندارد. نتیجه‌ی هر سه کاندید روی آزمون هم گزارش می‌شود.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .evaluation import (confusion_df, evaluate_classifier, plot_confusion_matrix, save_classification_report)
from .preprocessing import CLASS_NAMES
from .utils import PALETTE_STATUS, get_logger, save_fig

log = get_logger()


class MixedNaiveBayes(ClassifierMixin, BaseEstimator):
    def __init__(self, num_cols=None, cat_cols=None, var_smoothing=1e-9, alpha=1.0):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.var_smoothing = var_smoothing
        self.alpha = alpha

    def fit(self, X, y):
        X = pd.DataFrame(X)
        self.classes_ = np.unique(y)
        # استانداردسازی عددی‌ها لازم است: var_smoothing در GaussianNB به «بزرگ‌ترین واریانس بین همه‌ی ویژگی‌ها»
        # وابسته است؛ بدون مقیاس‌دهی، ستون‌های میلیونی (مثل مبلغ وام) واریانس ستون‌های کوچک (مثل cibil_score) را مخدوش می‌کنند.
        self.scaler_ = StandardScaler().fit(X[self.num_cols])
        self.gnb_ = GaussianNB(var_smoothing=self.var_smoothing).fit(self.scaler_.transform(X[self.num_cols]), y)
        self.enc_ = OrdinalEncoder()
        Xc = self.enc_.fit_transform(X[self.cat_cols]).astype(int)
        self.cnb_ = CategoricalNB(alpha=self.alpha).fit(Xc, y)
        return self

    def predict_joint_log_proba(self, X):
        X = pd.DataFrame(X)
        Xc = self.enc_.transform(X[self.cat_cols]).astype(int)
        # هر دو مدل log-prior را دارند؛ یک بار آن را کم می‌کنیم تا دو بار شمرده نشود
        return (self.gnb_.predict_joint_log_proba(self.scaler_.transform(X[self.num_cols]))
                + self.cnb_.predict_joint_log_proba(Xc) - np.log(self.gnb_.class_prior_))

    def predict_proba(self, X):
        jll = self.predict_joint_log_proba(X)
        return np.exp(jll - logsumexp(jll, axis=1, keepdims=True))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_joint_log_proba(X), axis=1)]


def _to_int(a):
    return np.asarray(a).astype(int)


def make_candidates(b, n_bins=10):
    onehot_pre = ColumnTransformer([("cat", OneHotEncoder(drop="if_binary", sparse_output=False), b.cat_cols),
                                    ("num", StandardScaler(), b.num_cols)], verbose_feature_names_out=False)
    binner = ColumnTransformer([
        ("num", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile"), b.num_cols),
        ("cat", OrdinalEncoder(), b.cat_cols)])
    min_cat = [n_bins] * len(b.num_cols) + [int(b.X_train[c].nunique()) for c in b.cat_cols]
    return {
        "Gaussian+Categorical (mixed)": MixedNaiveBayes(num_cols=b.num_cols, cat_cols=b.cat_cols),
        "GaussianNB (one-hot cats)": Pipeline([("pre", onehot_pre), ("nb", GaussianNB())]),
        f"CategoricalNB ({n_bins} quantile bins)": Pipeline([
            ("bin", binner), ("int", FunctionTransformer(_to_int)),
            ("nb", CategoricalNB(alpha=1.0, min_categories=min_cat))]),
    }


def run_naive_bayes(b, seed, fig_dir, tab_dir):
    cands = make_candidates(b)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows, fitted = [], {}
    for name, est in cands.items():
        cv_scores = cross_val_score(est, b.X_train, b.y_train, cv=cv, scoring="f1_macro")
        est.fit(b.X_train, b.y_train)
        fitted[name] = est
        m = evaluate_classifier(name, b.y_test, est.predict(b.X_test), est.predict_proba(b.X_test)[:, 1])
        m["cv_f1_macro_train_mean"], m["cv_f1_macro_train_std"] = cv_scores.mean(), cv_scores.std()
        m["train_accuracy"] = float((est.predict(b.X_train) == b.y_train).mean())
        rows.append(m)
    variants = pd.DataFrame(rows)
    sel_name = variants.loc[variants["cv_f1_macro_train_mean"].idxmax(), "model"]
    variants["selected_by_cv"] = variants["model"] == sel_name
    variants.to_csv(tab_dir / "nb_variants_comparison.csv", index=False, encoding="utf-8-sig")
    log.info("NB: selected by train-CV = %s", sel_name)

    model = fitted[sel_name]
    proba = model.predict_proba(b.X_test)
    y_pred = model.predict(b.X_test)
    y_score = proba[:, 1]
    metrics = evaluate_classifier("Naive Bayes", b.y_test, y_pred, y_score)
    metrics["variant"] = sel_name
    metrics["train_accuracy"] = float((model.predict(b.X_train) == b.y_train).mean())
    metrics["cv_f1_macro_train_mean"] = float(variants.loc[variants["model"] == sel_name, "cv_f1_macro_train_mean"].iloc[0])

    save_classification_report("NB", b.y_test, y_pred, tab_dir / "nb_classification_report.csv")
    confusion_df(b.y_test, y_pred).to_csv(tab_dir / "nb_confusion_matrix.csv", encoding="utf-8-sig")
    plot_confusion_matrix(b.y_test, y_pred, f"Naive Bayes ({sel_name}) - Confusion Matrix",
                          fig_dir / "nb_confusion_matrix.png")

    # ---- احتمال پیش‌بینی کلاس‌ها
    pred_df = pd.DataFrame({"index_in_clean_data": b.X_test.index,
                            "actual": np.where(b.y_test == 1, "Approved", "Rejected"),
                            "predicted": np.where(y_pred == 1, "Approved", "Rejected"),
                            "proba_Rejected": proba[:, 0], "proba_Approved": proba[:, 1]})
    pred_df.to_csv(tab_dir / "nb_test_predictions_with_probabilities.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(data=pred_df, x="proba_Approved", hue="actual", palette=PALETTE_STATUS, bins=20, element="step", ax=ax)
    ax.set_xlabel("Predicted probability of 'Approved'")
    ax.set_ylabel("Number of test applicants")
    ax.set_title("Naive Bayes - predicted probability by actual class")
    save_fig(fig, fig_dir / "nb_probability_distribution.png")

    # ---- پارامترهای گاوسی یادگرفته‌شده (از مدل mixed) برای تفسیر: میانگین/انحراف معیار هر ویژگی به تفکیک کلاس
    mx = fitted["Gaussian+Categorical (mixed)"]
    g, sc = mx.gnb_, mx.scaler_
    mean_orig = g.theta_ * sc.scale_ + sc.mean_          # برگرداندن به مقیاس اصلی ویژگی‌ها
    std_orig = np.sqrt(g.var_) * sc.scale_
    theta = pd.DataFrame(mean_orig.T, index=b.num_cols, columns=[f"mean | {CLASS_NAMES[int(c)]}" for c in g.classes_])
    sigma = pd.DataFrame(std_orig.T, index=b.num_cols, columns=[f"std | {CLASS_NAMES[int(c)]}" for c in g.classes_])
    params = pd.concat([theta, sigma], axis=1)
    params.index.name = "feature"
    params.to_csv(tab_dir / "nb_class_conditional_gaussian_params.csv", encoding="utf-8-sig")

    log.info("NB done: %s | test acc=%.4f", sel_name, metrics["accuracy"])
    return {"metrics": metrics, "y_pred": y_pred, "y_score": y_score, "params": params, "variants": variants,
            "selected": sel_name, "proba_df": pred_df}
