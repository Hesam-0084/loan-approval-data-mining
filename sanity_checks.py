#!/usr/bin/env python3
"""آزمون‌های اعتبارسنجی پروژه (جدا از main.py):
  1) Permutation test  : با برچسب‌های آموزشِ تصادفی‌شده، عملکرد باید در حد کلاس اکثریت بماند (نشانه‌ی نبود نشت اطلاعات)
  2) Reproducibility   : main.py دو بار اجرا می‌شود و hash همه‌ی جدول‌های CSV مقایسه می‌شود
  3) Negative assets   : حساسیت نتایج به روش برخورد با مقادیر منفی (clip / drop / keep)

اجرا:  python sanity_checks.py            (حدود ۲ دقیقه)
خروجی: outputs/sanity_checks/
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from src import preprocessing as pp
from src.naive_bayes_part import make_candidates

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent


def run_main(data, out_dir, seed, negative_assets="clip"):
    cmd = [sys.executable, str(HERE / "main.py"), "--data", str(data), "--output", str(out_dir), "--seed", str(seed),
           "--negative-assets", negative_assets]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"main.py failed ({negative_assets}):\n{res.stderr[-1500:]}")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def permutation_test(data, seed, n_perm, out):
    b = pp.prepare(str(data), seed=seed)
    Xtr, Xte, ytr, yte = b.X_train, b.X_test, b.y_train, b.y_test
    dX = pd.get_dummies(Xtr, drop_first=True)
    dXte = pd.get_dummies(Xte, drop_first=True).reindex(columns=dX.columns, fill_value=0)
    majority = max(yte.mean(), 1 - yte.mean())
    rng = np.random.RandomState(seed)

    def models():
        m = {"Decision Tree": ("dt", DecisionTreeClassifier(criterion="entropy", min_samples_leaf=10, ccp_alpha=0.001,
                                                            random_state=seed))}
        for name, est in make_candidates(b).items():
            m[f"NB: {name}"] = ("nb", est)
        return m

    def score(kind, est, y_fit):
        if kind == "dt":
            est.fit(dX, y_fit); p = est.predict(dXte)
        else:
            est.fit(Xtr, y_fit); p = est.predict(Xte)
        return accuracy_score(yte, p), f1_score(yte, p, average="macro")

    rows = []
    for name, (kind, est) in models().items():
        a, f = score(kind, est, ytr)
        rows.append({"model": name, "labels": "real", "perm": -1, "accuracy": a, "macro_f1": f})
    for i in range(n_perm):
        y_perm = rng.permutation(ytr.values)
        for name, (kind, est) in models().items():
            a, f = score(kind, est, y_perm)
            rows.append({"model": name, "labels": "permuted", "perm": i, "accuracy": a, "macro_f1": f})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "permutation_test_runs.csv", index=False)
    real = runs[runs.labels == "real"].set_index("model")
    perm = runs[runs.labels == "permuted"].groupby("model").agg(
        perm_acc_mean=("accuracy", "mean"), perm_acc_max=("accuracy", "max"),
        perm_f1_mean=("macro_f1", "mean"), perm_f1_max=("macro_f1", "max"))
    summ = real[["accuracy", "macro_f1"]].rename(columns={"accuracy": "real_acc", "macro_f1": "real_macro_f1"}).join(perm)
    summ["n_permutations"] = n_perm
    summ["majority_baseline_acc"] = majority
    # p-value تجربی: سهم جایگشت‌هایی که از مدل واقعی بهتر یا برابرند (با اصلاح +1)
    pv = {}
    for name in summ.index:
        pa = runs[(runs.labels == "permuted") & (runs.model == name)]["macro_f1"]
        pv[name] = (1 + (pa >= summ.loc[name, "real_macro_f1"]).sum()) / (n_perm + 1)
    summ["empirical_p_value_macro_f1"] = pd.Series(pv)
    summ.to_csv(out / "permutation_test.csv")
    return summ, majority


def reproducibility(data, seed, tmp):
    dirs = []
    for tag in ("run_a", "run_b"):
        d = tmp / tag
        run_main(data, d, seed)
        dirs.append(d)
    files = sorted(p.relative_to(dirs[0]) for p in (dirs[0] / "tables").glob("*.csv")) + [Path("dt_tree_rules.txt")]
    rows = []
    for f in files:
        ha, hb = sha(dirs[0] / f), sha(dirs[1] / f)
        rows.append({"file": str(f), "sha256_run_a": ha, "sha256_run_b": hb, "identical": ha == hb})
    info = {t: json.loads((d / "run_info.json").read_text()) for t, d in zip(("run_a", "run_b"), dirs)}
    return pd.DataFrame(rows), info, dirs[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "loan_approval_dataset.csv"))
    ap.add_argument("--output", default=str(HERE / "outputs"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-perm", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.output) / "sanity_checks"
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="loan_sanity_"))
    try:
        print("1/3 permutation test ...")
        summ, majority = permutation_test(a.data, a.seed, a.n_perm, out)

        print("2/3 reproducibility (two independent runs of main.py) ...")
        repro, info, clip_dir = reproducibility(a.data, a.seed, tmp)
        repro.to_csv(out / "reproducibility_hashes.csv", index=False)
        (out / "reproducibility_run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

        print("3/3 negative-assets sensitivity (clip / drop / keep) ...")
        frames = []
        for mode in ("clip", "drop", "keep"):
            d = clip_dir if mode == "clip" else tmp / mode
            if mode != "clip":
                run_main(a.data, d, a.seed, mode)
            t = pd.read_csv(d / "tables" / "classification_models_comparison.csv")
            t.insert(0, "negative_assets", mode)
            km = pd.read_csv(d / "tables" / "kmeans_final_metrics.csv").iloc[0]
            t["kmeans_k"], t["kmeans_silhouette"] = km["k"], km["silhouette"]
            frames.append(t[["negative_assets", "model", "n_test", "accuracy", "f1_Rejected", "f1_Approved", "f1_macro",
                             "roc_auc", "kmeans_k", "kmeans_silhouette"]])
        sens = pd.concat(frames)
        sens.to_csv(out / "negative_assets_sensitivity.csv", index=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    all_same = bool(repro["identical"].all())
    md = ["# Sanity checks (خروجی واقعی sanity_checks.py)\n",
          f"## 1) Permutation test ({a.n_perm} جایگشت برچسب آموزش؛ برچسب آزمون دست‌نخورده)\n",
          f"baseline کلاس اکثریت در آزمون = {majority:.3f}\n", summ.round(3).to_string(), "",
          "## 2) Reproducibility\n",
          f"{int(repro['identical'].sum())} از {len(repro)} فایل (CSVهای جدول‌ها + dt_tree_rules.txt) بین دو اجرای مستقل **بایت‌به‌بایت یکسان** بودند "
          f"({'همه‌ی فایل‌ها یکسان' if all_same else 'مغایرت: ' + ', '.join(repro.loc[~repro['identical'], 'file'])}). جزئیات: `reproducibility_hashes.csv`.\n",
          "## 3) حساسیت به مقادیر منفی دارایی\n", sens.round(4).to_string(index=False)]
    (out / "sanity_checks_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
