#!/usr/bin/env python3
"""پروژه داده‌کاوی: پیش‌بینی تأیید یا رد وام (Loan Approval Prediction)
FP-Growth  |  Decision Tree  |  Naive Bayes  |  K-Means

اجرا:
    python main.py                                   # دیتاست پیش‌فرض: data/loan_approval_dataset.csv
    python main.py --data "C:/path/to/loan_approval_dataset.csv" --output results
"""
import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

from src import preprocessing as pp
from src.clustering_part import run_kmeans
from src.decision_tree_part import run_decision_tree
from src.eda import run_eda
from src.evaluation import plot_model_comparison, plot_roc_curves
from src.frequent_pattern_part import run_frequent_pattern
from src.naive_bayes_part import run_naive_bayes
from src.report import write_report
from src.utils import get_logger, make_output_dirs

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*vert.*")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
log = get_logger()
HERE = Path(__file__).resolve().parent


def parse_args():
    ap = argparse.ArgumentParser(description="Loan approval data-mining project")
    ap.add_argument("--data", default=str(HERE / "data" / "loan_approval_dataset.csv"), help="مسیر فایل CSV دیتاست")
    ap.add_argument("--output", default=str(HERE / "outputs"), help="پوشه‌ی خروجی")
    ap.add_argument("--seed", type=int, default=42, help="Random State ثابت")
    ap.add_argument("--test-size", type=float, default=0.30, help="سهم داده‌ی آزمون (پیش‌فرض ۰.۳)")
    ap.add_argument("--min-support", type=float, default=0.05, help="حداقل Support برای FP-Growth")
    ap.add_argument("--min-confidence", type=float, default=0.60, help="حداقل Confidence قوانین")
    ap.add_argument("--min-lift", type=float, default=1.10, help="حداقل Lift قوانین کلاس (برای طبقه‌بند قانون‌محور)")
    ap.add_argument("--min-improvement", type=float, default=0.02,
                    help="حداقل بهبود Confidence برای نگه‌داشتن قانون اختصاصی‌تر (حذف قوانین زائد)")
    ap.add_argument("--max-len", type=int, default=4, help="حداکثر طول Itemset")
    ap.add_argument("--bins", type=int, default=3, help="تعداد بازه‌ها (چندک) برای گسسته‌سازی ویژگی‌های عددی در FP")
    ap.add_argument("--k-max", type=int, default=10, help="حداکثر k در جستجوی K-Means")
    ap.add_argument("--k", type=int, default=None, help="اگر بخواهید k را دستی تعیین کنید (پیش‌فرض: بهترین Silhouette)")
    ap.add_argument("--negative-assets", choices=["clip", "drop", "keep"], default="clip",
                    help="برخورد با مقادیر منفی ستون‌های دارایی: clip=تبدیل به صفر (پیش‌فرض) | drop=حذف سطر | keep=بدون تغییر")
    return ap.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    out_dir, fig_dir, tab_dir = make_output_dirs(args.output)

    # ---- 1) بارگذاری و پیش‌پردازش
    log.info("Loading data: %s", args.data)
    raw = pp.load_raw(args.data)
    b = pp.prepare(args.data, test_size=args.test_size, seed=args.seed, negative_assets=args.negative_assets)
    q = b.quality
    q["schema"].to_csv(tab_dir / "data_schema_and_missing.csv", encoding="utf-8-sig")
    q["issues"].to_csv(tab_dir / "data_quality_issues.csv", index=False, encoding="utf-8-sig")
    log.info("rows=%d cols=%d | dups=%d | train=%d test=%d | numeric=%s | categorical=%s", q["n_rows"], q["n_cols"],
             q["n_duplicates_full"], q["n_train"], q["n_test"], b.num_cols, b.cat_cols)
    pd.DataFrame({"index_in_clean_data": b.X_test.index}).to_csv(tab_dir / "split_test_indices.csv", index=False)

    # ---- 2) EDA
    corr = run_eda(b.df, raw, b.num_cols, b.cat_cols, fig_dir, tab_dir)

    # ---- 3) الگوریتم‌ها (همه با یک تقسیم train/test یکسان)
    dt = run_decision_tree(b, args.seed, fig_dir, tab_dir, out_dir)
    nb = run_naive_bayes(b, args.seed, fig_dir, tab_dir)
    fp = run_frequent_pattern(b, fig_dir, tab_dir, min_support=args.min_support, min_conf=args.min_confidence,
                              min_lift=args.min_lift, n_bins=args.bins, max_len=args.max_len,
                              min_improvement=args.min_improvement)
    km = run_kmeans(b, args.seed, fig_dir, tab_dir, k_max=args.k_max, k_fixed=args.k)

    # ---- 4) مقایسه‌ی مدل‌های طبقه‌بندی
    metrics = pd.DataFrame([dt["metrics"], nb["metrics"], fp["metrics"]])
    metrics.to_csv(tab_dir / "classification_models_comparison.csv", index=False, encoding="utf-8-sig")
    plot_model_comparison(metrics, fig_dir)
    plot_roc_curves({"Decision Tree": (b.y_test, dt["y_score"]), "Naive Bayes": (b.y_test, nb["y_score"])},
                    fig_dir / "roc_curves_dt_vs_nb.png")

    # ---- 5) اطلاعات اجرا + گزارش
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "seed": args.seed,
            "args": vars(args), "runtime_seconds": round(time.time() - t0, 1)}
    for lib in ["pandas", "numpy", "sklearn", "matplotlib", "seaborn", "mlxtend", "scipy"]:
        try:
            info[lib] = __import__(lib).__version__
        except Exception:
            pass
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_report(out_dir / "report.md", b, corr, dt, nb, fp, km, metrics, info)
    log.info("Done in %.1fs. Outputs: %s", time.time() - t0, Path(args.output).resolve())


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
