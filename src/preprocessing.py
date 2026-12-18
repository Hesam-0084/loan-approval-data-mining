"""بارگذاری، بررسی کیفیت، پاکسازی و تقسیم‌بندی داده.
Loading, data-quality checks, cleaning and stratified train/test split."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "loan_status"
ID_COL = "loan_id"
POSITIVE = "Approved"   # برچسب ۱
NEGATIVE = "Rejected"   # برچسب ۰
CLASS_NAMES = [NEGATIVE, POSITIVE]  # ترتیب = برچسب‌های 0 و 1


@dataclass
class DataBundle:
    df: pd.DataFrame                 # داده‌ی تمیزشده (با ستون هدف متنی)
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series               # 0/1 (1 = Approved)
    y_test: pd.Series
    num_cols: List[str]
    cat_cols: List[str]
    quality: dict = field(default_factory=dict)


def load_raw(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"فایل دیتاست پیدا نشد: {p.resolve()}\n"
            "مسیر را با --data مشخص کنید. / Dataset not found; use --data <path>."
        )
    df = pd.read_csv(p)
    # در این دیتاست نام ستون‌ها و مقدار ستون‌های متنی فاصله‌ی اضافی دارند (مثلاً ' loan_status' و ' Approved')
    df.columns = df.columns.str.strip()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip()
    return df


def check_required_columns(df: pd.DataFrame) -> None:
    if TARGET not in df.columns:
        raise KeyError(f"ستون هدف '{TARGET}' در فایل وجود ندارد. ستون‌های موجود: {list(df.columns)}")
    values = set(df[TARGET].unique())
    if not {POSITIVE, NEGATIVE}.issubset(values):
        raise ValueError(f"مقادیر ستون هدف باید شامل {POSITIVE} و {NEGATIVE} باشد؛ مقادیر موجود: {values}")


def data_quality_report(df_raw: pd.DataFrame) -> dict:
    """بررسی‌های خواسته‌شده: ابعاد، نوع داده، مقادیر خالی، تکراری، مقادیر غیرعادی، توزیع هدف."""
    schema = pd.DataFrame({
        "dtype": df_raw.dtypes.astype(str),
        "n_missing": df_raw.isna().sum(),
        "n_unique": df_raw.nunique(),
    })
    schema.index.name = "column"
    num = df_raw.select_dtypes(include="number")
    issues = []
    for c in num.columns:
        n_neg = int((num[c] < 0).sum())
        if n_neg:
            issues.append({"column": c, "issue": "negative values", "count": n_neg,
                           "detail": f"min={num[c].min()}"})
    if ID_COL in df_raw.columns and not df_raw[ID_COL].is_unique:
        issues.append({"column": ID_COL, "issue": "non-unique id", "count": int(df_raw[ID_COL].duplicated().sum()),
                       "detail": ""})
    feats = df_raw.drop(columns=[c for c in [ID_COL] if c in df_raw.columns])
    return {
        "n_rows": len(df_raw),
        "n_cols": df_raw.shape[1],
        "n_duplicates_full": int(df_raw.duplicated().sum()),
        "n_duplicates_without_id": int(feats.duplicated().sum()),
        "target_counts": df_raw[TARGET].value_counts().to_dict(),
        "schema": schema,
        "issues": pd.DataFrame(issues, columns=["column", "issue", "count", "detail"]),
    }


def asset_columns(df):
    return [c for c in df.columns if c.endswith("_value") and pd.api.types.is_numeric_dtype(df[c])]


def clean(df: pd.DataFrame, negative_assets: str = "clip") -> pd.DataFrame:
    """پاکسازی بدون یادگیری از داده (قاعده‌ی ثابت) ⇒ نشت اطلاعات ندارد.
    - حذف شناسه‌ی متقاضی و سطرهای کاملاً تکراری
    - مقادیر منفی ستون‌های دارایی (*_value): negative_assets = clip (پیش‌فرض: تبدیل به صفر) | drop (حذف سطر) | keep (بدون تغییر)"""
    if negative_assets not in ("clip", "drop", "keep"):
        raise ValueError("negative_assets must be one of: clip, drop, keep")
    df = df.copy()
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])
    cols = asset_columns(df)
    if negative_assets == "clip":
        for c in cols:
            df[c] = df[c].clip(lower=0)
    elif negative_assets == "drop":
        df = df[~(df[cols] < 0).any(axis=1)]
    return df.drop_duplicates().reset_index(drop=True)


def detect_columns(df: pd.DataFrame):
    feats = [c for c in df.columns if c != TARGET]
    num_cols = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feats if c not in num_cols]
    return num_cols, cat_cols


def prepare(path: str, test_size: float = 0.3, seed: int = 42, negative_assets: str = "clip") -> DataBundle:
    raw = load_raw(path)
    check_required_columns(raw)
    quality = data_quality_report(raw)
    df = clean(raw, negative_assets=negative_assets)
    num_cols, cat_cols = detect_columns(df)
    X = df[num_cols + cat_cols]
    y = (df[TARGET] == POSITIVE).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    neg_mask = (raw[asset_columns(raw)] < 0).any(axis=1)
    quality["negative_assets"] = {
        "mode": negative_assets, "n_rows": int(neg_mask.sum()), "share_of_rows": float(neg_mask.mean()),
        "values": sorted(set(raw[asset_columns(raw)][neg_mask].stack().loc[lambda x: x < 0].tolist())),
        "approval_rate_in_these_rows": float((raw.loc[neg_mask, TARGET] == POSITIVE).mean()) if neg_mask.any() else None,
        "n_exact_zero_in_same_columns": int((raw[asset_columns(raw)] == 0).sum().sum()),
    }
    quality["n_rows_after_cleaning"] = len(df)
    quality["n_train"], quality["n_test"] = len(X_train), len(X_test)
    quality["train_class_share"] = y_train.value_counts(normalize=True).rename({0: NEGATIVE, 1: POSITIVE}).to_dict()
    quality["test_class_share"] = y_test.value_counts(normalize=True).rename({0: NEGATIVE, 1: POSITIVE}).to_dict()
    return DataBundle(df, X_train, X_test, y_train, y_test, num_cols, cat_cols, quality)
