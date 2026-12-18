"""تحلیل اکتشافی داده (EDA) و نمودارهای مربوطه.
Exploratory data analysis figures. (Only descriptive; no model is fitted here.)"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .preprocessing import TARGET, POSITIVE
from .utils import PALETTE_STATUS, save_fig


def run_eda(df_raw_clean: pd.DataFrame, df_raw_for_missing: pd.DataFrame, num_cols, cat_cols, fig_dir, tab_dir):
    df = df_raw_clean
    # 1) توزیع هدف
    counts = df[TARGET].value_counts()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=PALETTE_STATUS, legend=False, ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v + counts.max() * 0.01, f"{v}\n({v / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_xlabel("Loan status")
    ax.set_ylabel("Number of applicants")
    ax.set_title("Distribution of the target variable (loan_status)")
    save_fig(fig, fig_dir / "eda_01_target_distribution.png")

    # 2) مقادیر خالی
    miss = df_raw_for_missing.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=miss.values, y=miss.index, color="#4C72B0", ax=ax)
    for i, v in enumerate(miss.values):
        ax.text(v + 0.02, i, str(int(v)), va="center")
    ax.set_xlim(0, max(1, miss.max()) * 1.2)
    ax.set_xlabel("Number of missing values")
    ax.set_ylabel("Column")
    ax.set_title("Missing values per column" + ("" if miss.sum() else " (none found)"))
    save_fig(fig, fig_dir / "eda_02_missing_values.png")

    # 3) توزیع ویژگی‌های عددی
    n = len(num_cols)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.6 * nrow))
    for ax, c in zip(np.ravel(axes), num_cols):
        sns.histplot(data=df, x=c, hue=TARGET, palette=PALETTE_STATUS, bins=30, element="step",
                     stat="density", common_norm=False, ax=ax)
        ax.set_title(c)
        ax.set_xlabel("")
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle("Distribution of numeric features by loan status (density)", fontweight="bold", y=1.02)
    save_fig(fig, fig_dir / "eda_03_numeric_distributions.png")

    # 4) ارتباط ویژگی‌ها با وضعیت وام
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.8 * nrow))
    for ax, c in zip(np.ravel(axes), num_cols):
        sns.boxplot(data=df, x=TARGET, y=c, hue=TARGET, palette=PALETTE_STATUS, legend=False, ax=ax,
                    order=["Approved", "Rejected"], hue_order=["Approved", "Rejected"])
        ax.set_title(c)
        ax.set_xlabel("")
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle("Numeric features vs. loan status (boxplots)", fontweight="bold", y=1.02)
    save_fig(fig, fig_dir / "eda_04a_numeric_vs_status_boxplots.png")

    cat_like = list(cat_cols) + [c for c in num_cols if df[c].nunique() <= 8]
    fig, axes = plt.subplots(1, len(cat_like), figsize=(5 * len(cat_like), 4.2))
    axes = np.atleast_1d(axes)
    rows = []
    for ax, c in zip(axes, cat_like):
        ct = pd.crosstab(df[c], df[TARGET], normalize="index")[["Approved", "Rejected"]] * 100
        ct.plot(kind="bar", stacked=True, color=[PALETTE_STATUS["Approved"], PALETTE_STATUS["Rejected"]], ax=ax,
                width=0.8)
        ax.set_ylabel("Share within category (%)")
        ax.set_title(f"{c} vs. loan status")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
        t = pd.crosstab(df[c], df[TARGET], normalize="index")[POSITIVE].rename("approval_rate").reset_index()
        t.insert(0, "feature", c)
        t.columns = ["feature", "value", "approval_rate"]
        rows.append(t)
    save_fig(fig, fig_dir / "eda_04b_categorical_vs_status.png")
    pd.concat(rows).to_csv(tab_dir / "eda_approval_rate_by_category.csv", index=False, encoding="utf-8-sig")

    # 5) Heatmap همبستگی (هدف به صورت 0/1 فقط برای نمایش همبستگی اضافه می‌شود)
    tmp = df[num_cols].copy()
    tmp["loan_status (Approved=1)"] = (df[TARGET] == POSITIVE).astype(int)
    corr = tmp.corr()
    corr.to_csv(tab_dir / "eda_correlation_matrix.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax,
                cbar_kws={"label": "Pearson correlation"})
    ax.set_title("Correlation heatmap of numeric features")
    save_fig(fig, fig_dir / "eda_05_correlation_heatmap.png")
    return corr
