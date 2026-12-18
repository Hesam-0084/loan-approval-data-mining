<div align="right" dir="rtl">

[English](./README.md) | **فارسی**

# پروژه داده‌کاوی: پیش‌بینی تأیید یا رد درخواست وام

یک پایپ‌لاین کامل داده‌کاوی و یادگیری ماشین با پایتون روی دیتاست `loan_approval_dataset.csv` شامل پیاده‌سازی، تنظیم هایپرپارامتر، مقایسه و اعتبارسنجی چهار الگوریتم اصلی به همراه تحلیل اکتشافی داده (EDA)، نمودارهای ارزیابی، آزمون‌های اعتبارسنجی (Sanity Checks) و تولید خودکار گزارش.

## الگوریتم‌های پیاده‌سازی‌شده

| دسته | الگوریتم | فایل |
|---|---|---|
| کشف الگوهای پرتکرار (FP) | **FP-Growth** + قوانین انجمنی + طبقه‌بند مبتنی بر قوانین | `src/frequent_pattern_part.py` |
| درخت تصمیم (DT) | **Decision Tree** (با Grid Search روی داده آموزش) | `src/decision_tree_part.py` |
| مدل‌های بیزی (BM) | **Naive Bayes** (مقایسه ۳ نسخه با Cross-Validation) | `src/naive_bayes_part.py` |
| خوشه‌بندی (Clustering) | **K-Means** + معیارهای Elbow / Silhouette / DB / CH + PCA | `src/clustering_part.py` |

## ساختار پروژه

```text
loan-approval-data-mining/
├── main.py                      # فایل اصلی اجرای کل پایپ‌لاین
├── sanity_checks.py             # آزمون‌های اعتبارسنجی (Permutation، تکرارپذیری، حساسیت)
├── requirements.txt             # کتابخانه‌های مورد نیاز
├── data/
│   └── loan_approval_dataset.csv
├── src/
│   ├── preprocessing.py         # بارگذاری، پاکسازی و تقسیم ۷۰/۳۰ Stratified
│   ├── eda.py                   # نمودارهای تحلیل اکتشافی داده
│   ├── evaluation.py            # معیارهای ارزیابی و مقایسه مدل‌ها
│   ├── frequent_pattern_part.py
│   ├── decision_tree_part.py
│   ├── naive_bayes_part.py
│   ├── clustering_part.py
│   └── report.py                # تولید خودکار گزارش فارسی از نتایج واقعی
└── outputs/                     # گزارش‌ها، نمودارها و جدول‌های خروجی
```

## نصب و اجرا

نیازمند **Python 3.9** یا بالاتر:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### اجرای پروژه
```bash
python main.py
```

### اجرای آزمون‌های اعتبارسنجی (اختیاری)
```bash
python sanity_checks.py
```

</div>
