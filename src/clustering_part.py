"""بخش Clustering: K-Means (بدون استفاده از برچسب هدف در ساخت خوشه‌ها).

پیش‌پردازش (StandardScaler + OneHot) و K-Means فقط روی داده‌ی آموزش Fit می‌شوند؛
داده‌ی آزمون فقط به نزدیک‌ترین مرکز خوشه نسبت داده می‌شود.
برچسب loan_status فقط «بعد از خوشه‌بندی» برای تحلیل (ARI، NMI، نرخ تأیید در خوشه) استفاده می‌شود.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_samples, silhouette_score)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .preprocessing import NEGATIVE, POSITIVE
from .utils import PALETTE_STATUS, get_logger, save_fig

log = get_logger()


def run_kmeans(b, seed, fig_dir, tab_dir, k_min=2, k_max=10, k_fixed=None):
    pre = ColumnTransformer([
        ("num", StandardScaler(), b.num_cols),
        ("cat", OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore"), b.cat_cols),
    ])
    Xtr = pre.fit_transform(b.X_train)
    Xte = pre.transform(b.X_test)
    feat_names = list(pre.get_feature_names_out())

    # ---- انتخاب k
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Xtr)
        lab = km.labels_
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Xtr, lab),
                     "davies_bouldin": davies_bouldin_score(Xtr, lab),
                     "calinski_harabasz": calinski_harabasz_score(Xtr, lab)})
    ksel = pd.DataFrame(rows)
    ksel.to_csv(tab_dir / "kmeans_k_selection.csv", index=False, encoding="utf-8-sig")
    k_best_sil = int(ksel.loc[ksel["silhouette"].idxmax(), "k"])
    k = int(k_fixed) if k_fixed else k_best_sil
    log.info("KMeans: k chosen = %d (best silhouette k = %d)", k, k_best_sil)

    # Elbow
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(ksel["k"], ksel["inertia"], "o-", color="#4C72B0")
    ax.axvline(k, color="#C0392B", ls="--", label=f"chosen k = {k}")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (within-cluster sum of squares)")
    ax.set_title("K-Means - Elbow method (training data)")
    ax.legend()
    save_fig(fig, fig_dir / "kmeans_elbow.png")

    # معیارهای داخلی در برابر k
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (c, lab, better) in zip(axes, [("silhouette", "Silhouette score", "higher is better"),
                                           ("davies_bouldin", "Davies-Bouldin index", "lower is better"),
                                           ("calinski_harabasz", "Calinski-Harabasz score", "higher is better")]):
        ax.plot(ksel["k"], ksel[c], "o-", color="#4C72B0")
        ax.axvline(k, color="#C0392B", ls="--")
        ax.set_xlabel("k")
        ax.set_ylabel(lab)
        ax.set_title(f"{lab} ({better})")
    save_fig(fig, fig_dir / "kmeans_internal_metrics_vs_k.png")

    # ---- مدل نهایی
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Xtr)
    lab_tr, lab_te = km.labels_, km.predict(Xte)
    ytr, yte = b.y_train.to_numpy(), b.y_test.to_numpy()
    final_internal = {"k": k, "silhouette": silhouette_score(Xtr, lab_tr),
                      "davies_bouldin": davies_bouldin_score(Xtr, lab_tr),
                      "calinski_harabasz": calinski_harabasz_score(Xtr, lab_tr),
                      "silhouette_test_assigned": silhouette_score(Xte, lab_te) if len(set(lab_te)) > 1 else np.nan}
    external = {"ARI_train": adjusted_rand_score(ytr, lab_tr), "NMI_train": normalized_mutual_info_score(ytr, lab_tr),
                "ARI_test": adjusted_rand_score(yte, lab_te), "NMI_test": normalized_mutual_info_score(yte, lab_te)}
    pd.DataFrame([{**final_internal, **external}]).to_csv(tab_dir / "kmeans_final_metrics.csv", index=False,
                                                         encoding="utf-8-sig")

    # Silhouette plot
    sil = silhouette_samples(Xtr, lab_tr)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    y0 = 10
    for c in range(k):
        s = np.sort(sil[lab_tr == c])
        ax.fill_betweenx(np.arange(y0, y0 + len(s)), 0, s, alpha=0.8, label=f"Cluster {c}")
        ax.text(-0.05, y0 + len(s) / 2, str(c), fontsize=10)
        y0 += len(s) + 10
    ax.axvline(final_internal["silhouette"], color="red", ls="--", label=f"mean = {final_internal['silhouette']:.3f}")
    ax.set_xlabel("Silhouette coefficient")
    ax.set_ylabel("Samples (grouped by cluster)")
    ax.set_yticks([])
    ax.set_title(f"Silhouette plot (k = {k}, training data)")
    ax.legend(loc="lower right", fontsize=8)
    save_fig(fig, fig_dir / "kmeans_silhouette_plot.png")

    # PCA 2D
    pca = PCA(n_components=2, random_state=seed).fit(Xtr)
    P = pca.transform(Xtr)
    C = pca.transform(km.cluster_centers_)
    ev = pca.explained_variance_ratio_
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=lab_tr, palette="tab10", s=18, alpha=0.7, ax=axes[0], legend="full")
    axes[0].scatter(C[:, 0], C[:, 1], marker="X", s=220, c="black", edgecolor="white", label="Centroids")
    axes[0].set_title(f"K-Means clusters (k={k}) in PCA space")
    axes[0].legend(title="Cluster", fontsize=8)
    status_txt = np.where(ytr == 1, POSITIVE, NEGATIVE)
    sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=status_txt, palette=PALETTE_STATUS, s=18, alpha=0.7, ax=axes[1])
    axes[1].set_title("Same points colored by actual loan status")
    axes[1].legend(title="Loan status", fontsize=8)
    for ax in axes:
        ax.set_xlabel(f"PC1 ({ev[0]:.1%} of variance)")
        ax.set_ylabel(f"PC2 ({ev[1]:.1%} of variance)")
    save_fig(fig, fig_dir / "kmeans_pca_clusters.png")

    # توزیع تأیید/رد در هر خوشه (train و test)
    def dist(lab, y, split):
        d = pd.DataFrame({"cluster": lab, "status": np.where(y == 1, POSITIVE, NEGATIVE)})
        t = pd.crosstab(d["cluster"], d["status"]).reindex(columns=[POSITIVE, NEGATIVE], fill_value=0)
        t["size"] = t.sum(axis=1)
        t["approval_rate"] = t[POSITIVE] / t["size"]
        t.insert(0, "split", split)
        return t.reset_index()
    dist_tr, dist_te = dist(lab_tr, ytr, "train"), dist(lab_te, yte, "test")
    pd.concat([dist_tr, dist_te]).to_csv(tab_dir / "kmeans_cluster_vs_loan_status.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, d, name in zip(axes, [dist_tr, dist_te], ["Train", "Test (assigned to nearest centroid)"]):
        ax.bar(d["cluster"].astype(str), d[POSITIVE], color=PALETTE_STATUS[POSITIVE], label=POSITIVE)
        ax.bar(d["cluster"].astype(str), d[NEGATIVE], bottom=d[POSITIVE], color=PALETTE_STATUS[NEGATIVE], label=NEGATIVE)
        for i, r in d.iterrows():
            ax.text(i, r["size"] + 5, f"{r['approval_rate']:.0%} approved", ha="center", fontsize=9)
        ax.set_xlabel("Cluster")
        ax.set_ylim(0, d["size"].max() * 1.12)
        ax.set_title(name)
    axes[0].set_ylabel("Number of applicants")
    axes[0].legend()
    fig.suptitle("Loan status distribution within each cluster", fontweight="bold")
    save_fig(fig, fig_dir / "kmeans_status_by_cluster.png")

    # پروفایل خوشه‌ها (مقیاس اصلی ویژگی‌ها)
    prof = b.X_train.copy()
    prof["cluster"] = lab_tr
    prof_num = prof.groupby("cluster")[b.num_cols].mean()
    prof_cat = pd.concat([pd.crosstab(prof["cluster"], prof[c], normalize="index").add_prefix(f"{c}=") for c in b.cat_cols], axis=1)
    profile = pd.concat([prof.groupby("cluster").size().rename("size"), prof_num, prof_cat,
                         dist_tr.set_index("cluster")["approval_rate"]], axis=1)
    profile.to_csv(tab_dir / "kmeans_cluster_profiles.csv", encoding="utf-8-sig")
    z = pd.DataFrame(km.cluster_centers_[:, :len(b.num_cols)], columns=b.num_cols)
    fig, ax = plt.subplots(figsize=(1.0 * len(b.num_cols) + 3, 0.6 * k + 2.5))
    sns.heatmap(z, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, cbar_kws={"label": "Standardized centroid value (z)"})
    ax.set_ylabel("Cluster")
    ax.set_title("Cluster centroids (numeric features, z-scores)")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    save_fig(fig, fig_dir / "kmeans_centroid_heatmap.png")

    log.info("KMeans done: silhouette=%.3f | ARI(train)=%.3f NMI(train)=%.3f", final_internal["silhouette"],
             external["ARI_train"], external["NMI_train"])
    return {"k": k, "k_best_silhouette": k_best_sil, "k_selection": ksel, "internal": final_internal,
            "external": external, "profile": profile, "dist_train": dist_tr, "dist_test": dist_te,
            "pca_var": ev.tolist()}
