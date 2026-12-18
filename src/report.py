"""تولید گزارش متنی فارسی (report.md) به‌صورت خودکار از «نتایج واقعی اجرا».
هیچ عددی در این فایل ثابت نوشته نشده است؛ همه‌ی اعداد و جمله‌های مقایسه‌ای از خروجی مدل‌ها محاسبه می‌شوند."""
import numpy as np
import pandas as pd

from .preprocessing import NEGATIVE, POSITIVE, TARGET


def f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def md_table(df: pd.DataFrame, floatfmt=3) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def rules_lines(df, cls, n=5):
    d = df[df["consequent_class"] == cls].head(n)
    if d.empty:
        return "- (قانونی با شرایط تعیین‌شده پیدا نشد)"
    return "\n".join(f"- `{r.rule}`  — support={f(r.support)}, confidence={f(r.confidence)}, lift={f(r.lift)}"
                     for r in d.itertuples())


def write_report(path, b, corr, dt, nb, fp, km, metrics, info):
    q, df = b.quality, b.df
    L = []
    add = L.append
    schema = q["schema"]
    total_missing = int(schema["n_missing"].sum())
    n_cls = df[TARGET].value_counts()
    rej, app = int(n_cls.get(NEGATIVE, 0)), int(n_cls.get(POSITIVE, 0))
    m = metrics.set_index("model")
    dm, nm, fm = m.loc["Decision Tree"], m.loc["Naive Bayes"], m.loc["FP Rule-Classifier"]

    add("# گزارش پروژه داده‌کاوی: پیش‌بینی تأیید یا رد درخواست وام\n")
    add("> این گزارش به‌صورت خودکار توسط `main.py` و از روی **نتایج واقعی همین اجرا** ساخته شده است "
        f"(seed={info['seed']}، زمان اجرا {info['runtime_seconds']} ثانیه). نمودارها در پوشه‌ی `figures/` و جدول‌ها در `tables/` هستند.\n")

    # ------------------------------------------------------------ 1
    add("## ۱. معرفی دیتاست و پیش‌پردازش\n")
    add(f"- تعداد سطرها: **{q['n_rows']}** و تعداد ستون‌ها: **{q['n_cols']}**؛ ستون هدف: `{TARGET}` (مقادیر: {POSITIVE} / {NEGATIVE}).")
    add(f"- توزیع هدف: {POSITIVE} = {app} ({pct(app / (app + rej))}) و {NEGATIVE} = {rej} ({pct(rej / (app + rej))}). "
        "کلاس‌ها نسبتاً نامتوازن‌اند (کلاس تأییدشده اکثریت است)، بنابراین علاوه بر Accuracy، معیارهای هر دو کلاس و میانگین‌های Macro/Weighted گزارش شده‌اند.")
    add(f"- مقادیر خالی: مجموعاً **{total_missing}** مقدار خالی؛ سطر تکراری: **{q['n_duplicates_full']}** (بدون احتساب شناسه: {q['n_duplicates_without_id']}).")
    add("- ناسازگاری‌های ساختاری که در فایل واقعی پیدا شد: نام ستون‌ها و مقادیر متنی (مثل ` Approved`) فاصله‌ی اضافی داشتند و با `strip` اصلاح شدند.")
    na = q["negative_assets"]
    if na["n_rows"]:
        add(f"- مقدار غیرعادی: {na['n_rows']} سطر ({pct(na['share_of_rows'], 2)}) در ستون‌های دارایی مقدار منفی دارند (مقدار(ها): {', '.join(f'{v:,.0f}' for v in na['values'])}). "
            "ارزش دارایی منفی معنا ندارد.")
        mode_txt = {"clip": "با یک قاعده‌ی ثابت (بدون یادگیری از داده) به **صفر** محدود شدند",
                    "drop": "همراه با سطرشان **حذف** شدند", "keep": "**بدون تغییر** نگه داشته شدند"}[na["mode"]]
        add(f"  - در این اجرا مقادیر منفی {mode_txt} (گزینه‌ی `--negative-assets`).")
        add(f"  - دلیل انتخاب پیش‌فرض «تبدیل به صفر» به‌جای حذف سطر: (۱) همه‌ی مقدارهای منفی دقیقاً یک عدد ثابت‌اند و قدرمطلق آن در برابر مقیاس ستون ناچیز است، یعنی شبیه خطای ثبت/مقدار نگهبان است نه یک مشاهده‌ی واقعی؛ "
            f"(۲) مقدار معتبر نزدیک به آن صفر است و صفر در همین ستون‌ها هم رخ می‌دهد ({na['n_exact_zero_in_same_columns']} مورد)؛ "
            f"(۳) سایر ویژگی‌های این سطرها (از جمله `cibil_score` و برچسب) سالم‌اند و حذفشان اطلاعات واقعی را از دست می‌دهد؛ نرخ تأیید در این سطرها {pct(na['approval_rate_in_these_rows'])} است. "
            "این انتخاب یک تصمیم مدل‌سازی است و اثر آن در `sanity_checks/negative_assets_sensitivity.csv` با سه روش clip / drop / keep مقایسه شده است.")
    add(f"- ستون `loan_id` (شناسه) حذف شد. ویژگی‌های عددی: {', '.join(b.num_cols)}. ویژگی‌های دسته‌ای: {', '.join(b.cat_cols)}.")
    add(f"- تقسیم داده: Stratified، آموزش {q['n_train']} (۷۰٪) و آزمون {q['n_test']} (۳۰٪)، `random_state={info['seed']}`. "
        f"سهم کلاس {POSITIVE} در آموزش {pct(q['train_class_share'][POSITIVE], 2)} و در آزمون {pct(q['test_class_share'][POSITIVE], 2)} است (حفظ نسبت کلاس‌ها).")
    add("- جلوگیری از نشت اطلاعات: StandardScaler، OneHotEncoder، بازه‌بندی چندکی (FP)، گسسته‌سازی (NB) و K-Means فقط با داده‌ی آموزش Fit می‌شوند؛ "
        "جست‌وجوی هایپرپارامتر و انتخاب نوع Naive Bayes فقط با اعتبارسنجی متقاطع روی داده‌ی آموزش انجام شده است؛ داده‌ی آزمون فقط برای ارزیابی نهایی استفاده شده است.\n")

    # ------------------------------------------------------------ 2 EDA
    add("## ۲. تحلیل اکتشافی داده (EDA)\n")
    tc = corr[corr.columns[-1]].drop(corr.columns[-1]).sort_values(key=np.abs, ascending=False)
    add(f"- بیشترین همبستگی ویژگی‌های عددی با وضعیت وام (Approved=1): "
        + "، ".join(f"`{k}` ({v:+.2f})" for k, v in tc.head(3).items()) + ".")
    feats = corr.drop(index=corr.columns[-1], columns=corr.columns[-1])
    pairs = feats.where(np.triu(np.ones(feats.shape), 1).astype(bool)).stack().sort_values(key=np.abs, ascending=False)
    add("- قوی‌ترین همبستگی‌ها «بین خود ویژگی‌ها»: " + "، ".join(f"`{a}` و `{c}` ({v:+.2f})" for (a, c), v in pairs.head(3).items())
        + ". این همبستگی‌ها فرض استقلال شرطی Naive Bayes را نقض می‌کنند و در خوشه‌بندی نیز ساختار اصلی داده را می‌سازند.")
    for c in b.cat_cols:
        t = df.groupby(c)[TARGET].apply(lambda s: (s == POSITIVE).mean())
        add(f"- نرخ تأیید بر حسب `{c}`: " + "، ".join(f"{k}: {pct(v)}" for k, v in t.items()) + ".")
    med = df.groupby(TARGET)[[c for c in b.num_cols if c == "cibil_score"]].median() if "cibil_score" in b.num_cols else None
    if med is not None and not med.empty:
        add(f"- میانه‌ی `cibil_score`: متقاضیان {POSITIVE} = {med.loc[POSITIVE, 'cibil_score']:.0f} و {NEGATIVE} = {med.loc[NEGATIVE, 'cibil_score']:.0f}؛ "
            "جدایی دو کلاس در این ویژگی بسیار آشکار است (نمودارهای `eda_03` و `eda_04a`).")
    add("- نمودارها: `eda_01` تا `eda_05` در پوشه‌ی figures.\n")

    # ------------------------------------------------------------ 3 DT
    di = dt["info"]
    add("## ۳. Decision Tree (DT)\n")
    add(f"- بهترین پارامترها (Grid Search با CV ۵-تکه روی آموزش، معیار macro-F1): `{di['best_params']}`؛ عمق درخت = {di['depth']}، تعداد برگ‌ها = {di['n_leaves']}.")
    add(f"- Accuracy آموزش = {f(dm['train_accuracy'])} در برابر Accuracy آزمون = {f(dm['accuracy'])}؛ "
        + ("فاصله‌ی کم نشان می‌دهد بیش‌برازش شدید رخ نداده است." if dm["train_accuracy"] - dm["accuracy"] < 0.03
           else "فاصله‌ی قابل توجه می‌تواند نشانه‌ی بیش‌برازش باشد."))
    add(f"- معیارها روی آزمون: Accuracy={f(dm['accuracy'])}، ROC-AUC={f(dm['roc_auc'])}؛ کلاس {NEGATIVE}: Precision={f(dm['precision_Rejected'])}، Recall={f(dm['recall_Rejected'])}، F1={f(dm['f1_Rejected'])}؛ "
        f"کلاس {POSITIVE}: Precision={f(dm['precision_Approved'])}، Recall={f(dm['recall_Approved'])}، F1={f(dm['f1_Approved'])}.")
    top = di["top_features"]
    add("- مهم‌ترین ویژگی‌ها (Feature Importance): " + "، ".join(f"`{r['feature']}` ({r['importance']:.3f})" for r in top) + ".")
    if di["root"]:
        r = di["root"]
        txt = f"- نخستین تصمیم (ریشه‌ی درخت): `{r['feature']} <= {r['threshold']:,.1f}`"
        if r["feature"] in b.X_train.columns:
            mask = b.X_train[r["feature"]] <= r["threshold"]
            yy = b.y_train
            txt += (f" — در داده‌ی آموزش، نرخ رد در شاخه‌ی «کمتر یا مساوی» {pct(1 - yy[mask].mean())} ({int(mask.sum())} نفر) "
                    f"و در شاخه‌ی مقابل {pct(1 - yy[~mask].mean())} ({int((~mask).sum())} نفر) است.")
        add(txt)
    add("- ساختار کامل قوانین درخت در `dt_tree_rules.txt` و تصویر سطوح بالایی در `figures/dt_tree_structure.png` است.\n")

    # ------------------------------------------------------------ 4 NB
    add("## ۴. Naive Bayes (BM)\n")
    add("از آنجا که ویژگی‌ها هم عددی و هم دسته‌ای‌اند، سه نوع Naive Bayes به‌عنوان کاندید آموزش داده شد و نوع نهایی **فقط بر اساس CV روی داده‌ی آموزش** انتخاب شد:\n")
    v = nb["variants"].copy()
    vt = v[["model", "cv_f1_macro_train_mean", "cv_f1_macro_train_std", "accuracy", "f1_macro", "roc_auc", "selected_by_cv"]].rename(columns={
        "model": "variant", "cv_f1_macro_train_mean": "CV macro-F1 (train)", "cv_f1_macro_train_std": "CV std",
        "accuracy": "test Accuracy", "f1_macro": "test macro-F1", "roc_auc": "test ROC-AUC", "selected_by_cv": "selected"})
    add(md_table(vt) + "\n")
    add(f"- نوع انتخاب‌شده: **{nb['selected']}**. معیارها روی آزمون: Accuracy={f(nm['accuracy'])}، ROC-AUC={f(nm['roc_auc'])}؛ "
        f"کلاس {NEGATIVE}: P={f(nm['precision_Rejected'])}, R={f(nm['recall_Rejected'])}, F1={f(nm['f1_Rejected'])}؛ "
        f"کلاس {POSITIVE}: P={f(nm['precision_Approved'])}, R={f(nm['recall_Approved'])}, F1={f(nm['f1_Approved'])}.")
    sel = v[v["selected_by_cv"]].iloc[0]
    rest = v[~v["selected_by_cv"]]
    acc_rng = v["accuracy"].max() - v["accuracy"].min()
    margin = sel["cv_f1_macro_train_mean"] - rest["cv_f1_macro_train_mean"].max()
    add(f"- تفاوت Accuracy آزمون بین سه نوع کاندید فقط {f(acc_rng, 4)} است"
        + (" (بسیار کم؛ از نظر دقت هر سه تقریباً هم‌ارزند). " if acc_rng < 0.01 else ". ")
        + f"فاصله‌ی CV نوع انتخاب‌شده از بهترین رقیب {f(margin, 4)} و انحراف معیار CV آن {f(sel['cv_f1_macro_train_std'], 4)} است"
        + ("؛ چون فاصله کمتر از انحراف معیار است، انتخاب قاطع نیست و فقط یک قاعده‌ی از پیش‌تعیین‌شده (بیشترین CV) بوده است." if margin < sel["cv_f1_macro_train_std"]
           else "؛ فاصله از نوسان CV بیشتر است و انتخاب قابل اتکاتر است.")
        + f" ROC-AUC نوع انتخاب‌شده {f(sel['roc_auc'])} در برابر بهترین رقیب {f(rest['roc_auc'].max())} است.")
    mixed_r = v[v["model"].str.startswith("Gaussian+")].iloc[0]
    gonehot_r = v[v["model"].str.startswith("GaussianNB")].iloc[0]
    if abs(mixed_r["accuracy"] - gonehot_r["accuracy"]) < 1e-3:
        add("- مدل Mixed و GaussianNB با کدگذاری 0/1 تقریباً یکسان‌اند؛ دلیل محتمل: ویژگی‌های دسته‌ای (`education`، `self_employed`) تقریباً اطلاعاتی درباره‌ی وضعیت وام ندارند (نرخ تأیید در سطوح آن‌ها تقریباً برابر است، بخش ۲)، پس نحوه‌ی مدل‌سازی‌شان تأثیری ندارد.")
    add("- نکته‌ی فنی: در `GaussianNB` پارامتر `var_smoothing` به بزرگ‌ترین واریانس بین ویژگی‌ها وابسته است؛ ویژگی‌های مالی این دیتاست مقیاس میلیونی دارند و بدون استانداردسازی، واریانس `cibil_score` را مخدوش می‌کنند. "
        "به همین دلیل ویژگی‌های عددی در نسخه‌های گاوسی با StandardScaler (Fit روی آموزش) مقیاس می‌شوند.")
    pdf = nb["proba_df"]
    conf = (np.maximum(pdf["proba_Approved"], pdf["proba_Rejected"]) > 0.9).mean()
    add(f"- احتمال‌های پیش‌بینی هر کلاس برای هر متقاضیِ آزمون در `nb_test_predictions_with_probabilities.csv` ذخیره شده است؛ برای {pct(conf)} از متقاضیان آزمون احتمال کلاس پیش‌بینی‌شده بیش از ۰٫۹ است.\n")

    # ------------------------------------------------------------ 5 FP
    add("## ۵. Frequent Pattern (FP-Growth)\n")
    p = fp["params"]
    add(f"- آماده‌سازی: ویژگی‌های عددی با بیش از ۸ مقدار یکتا به {p['n_bins']} بازه‌ی چندکی (Low/Medium/High) تبدیل شدند (چندک‌ها فقط از داده‌ی آموزش)؛ "
        f"`no_of_dependents` و ویژگی‌های دسته‌ای به‌صورت آیتم «ستون=مقدار» درآمدند. نتیجه: {fp['n_transactions']} تراکنش و {fp['n_items']} آیتم یکتا (شامل دو آیتم `loan_status`). مرز بازه‌ها: `tables/fp_bin_edges_learned_from_train.csv`.")
    add(f"- تنظیمات: min_support={p['min_support']}، min_confidence={p['min_conf']}، حداکثر طول Itemset={p['max_len']}.")
    add(f"- خروجی: {fp['n_itemsets']} Frequent Itemset، {fp['n_rules']} قانون انجمنی (confidence ≥ {p['min_conf']})، "
        f"{len(fp['class_rules_all'])} قانون کلاس‌دار با lift ≥ {p['min_lift']} که پس از حذف قوانین زائد (بهبود Confidence کمتر از {p['min_improvement']}) به {len(fp['class_rules'])} قانون رسید.\n")
    add(f"**مهم‌ترین قوانین منتهی به {NEGATIVE}** (مرتب‌شده بر اساس lift):\n")
    add(rules_lines(fp["class_rules"], NEGATIVE) + "\n")
    add(f"**مهم‌ترین قوانین منتهی به {POSITIVE}**:\n")
    add(rules_lines(fp["class_rules"], POSITIVE) + "\n")
    add("- تفسیر: Support نسبت تراکنش‌هایی است که قانون را کامل پوشش می‌دهند، Confidence احتمال نتیجه به شرط مقدمه، و Lift نسبت Confidence به نرخ پایه‌ی آن کلاس "
        "(lift>1 یعنی وابستگی مثبت). این قوانین «همبستگی» را توصیف می‌کنند و رابطه‌ی علّی نیستند.")
    add(f"\n**طبقه‌بند مبتنی بر قوانین (جداگانه از خود FP-Growth):** قوانین کلاس‌دار هرس‌شده، فقط از داده‌ی آموزش استخراج شدند؛ برای هر متقاضیِ آزمون اولین قانون منطبق "
        f"(به ترتیب confidence، support) تصمیم می‌گیرد و در نبود قانون، کلاس اکثریتِ آموزش پیش‌بینی می‌شود. پوشش (Coverage) روی آزمون = {pct(fm['coverage'])}. "
        f"نتایج: Accuracy={f(fm['accuracy'])}؛ {NEGATIVE}: P={f(fm['precision_Rejected'])}, R={f(fm['recall_Rejected'])}, F1={f(fm['f1_Rejected'])}؛ "
        f"{POSITIVE}: P={f(fm['precision_Approved'])}, R={f(fm['recall_Approved'])}, F1={f(fm['f1_Approved'])}. "
        "چون این طبقه‌بند امتیاز احتمالی تولید نمی‌کند، ROC-AUC برای آن محاسبه نشده است. "
        "این معیارها فقط مربوط به همین طبقه‌بند قانون‌محورند و نه به خود الگوریتم FP-Growth.\n")

    # ------------------------------------------------------------ 6 KMeans
    add("## ۶. خوشه‌بندی K-Means\n")
    ks_t = km["k_selection"]
    add(f"- ویژگی‌ها: همه‌ی ویژگی‌ها به‌جز هدف و شناسه؛ عددی‌ها با StandardScaler استاندارد و دسته‌ای‌ها با OneHot (۰/۱) کدگذاری شدند. برچسب هدف در ساخت خوشه‌ها استفاده نشد.")
    add(f"- بررسی k از {int(ks_t['k'].min())} تا {int(ks_t['k'].max())} (Elbow و معیارهای داخلی در `kmeans_k_selection.csv`). بیشترین Silhouette در k={km['k_best_silhouette']} بود و k نهایی = **{km['k']}** انتخاب شد.")
    it, ex = km["internal"], km["external"]
    add(f"- معیارهای داخلی (آموزش): Silhouette={f(it['silhouette'])}، Davies-Bouldin={f(it['davies_bouldin'])} (کمتر بهتر)، Calinski-Harabasz={f(it['calinski_harabasz'], 1)}.")
    sil_txt = ("ساختار خوشه‌ای ضعیف تا متوسط" if it["silhouette"] < 0.5 else "ساختار خوشه‌ای نسبتاً قوی")
    add(f"  - مقدار Silhouette نشان‌دهنده‌ی {sil_txt} است؛ در نمودار PCA نیز نقاط پیوسته‌اند و مرز خوشه‌ها بیشتر یک «برش» در فضای داده است تا گروه‌های جدا.")
    prof = km["profile"]
    sc = b.X_train[b.num_cols]
    z = (prof[b.num_cols] - sc.mean()) / sc.std()
    spread = (z.max() - z.min()).sort_values(ascending=False)
    add("- ویژگی‌هایی که خوشه‌ها را بیشتر از هم جدا می‌کنند (بیشترین دامنه‌ی مقدار استانداردشده‌ی مرکز): "
        + "، ".join(f"`{k}` ({v:.2f})" for k, v in spread.head(4).items())
        + f"؛ کمترین: `{spread.index[-1]}` ({spread.iloc[-1]:.2f}).")
    add("\nاندازه و نرخ تأیید هر خوشه (آموزش):\n")
    dtr = km["dist_train"].rename(columns={POSITIVE: f"n_{POSITIVE}", NEGATIVE: f"n_{NEGATIVE}"})
    add(md_table(dtr) + "\n")
    add(f"- ارتباط با برچسب واقعی (فقط برای تحلیل پس از خوشه‌بندی): ARI آموزش={f(ex['ARI_train'])}، NMI آموزش={f(ex['NMI_train'])}؛ آزمون (نسبت‌داده‌شده به نزدیک‌ترین مرکز): ARI={f(ex['ARI_test'])}، NMI={f(ex['NMI_test'])}. "
        "ARI شباهت افراز خوشه‌ها با برچسب‌ها را (تصحیح‌شده برای شانس؛ ۰ ≈ تصادفی، ۱ = انطباق کامل) و NMI اطلاعات مشترک نرمال‌شده را می‌سنجند. "
        "این‌ها معیار «ارزیابی طبقه‌بندی» نیستند و Accuracy/Precision/Recall/F1 برای خوشه‌بندی تعریف نشده‌اند.")
    rate = km["dist_train"]["approval_rate"]
    add(f"- نرخ تأیید خوشه‌ها بین {pct(rate.min())} و {pct(rate.max())} است. "
        + ("چون این دامنه تقریباً با نرخ پایه‌ی کل داده یکی است و ARI/NMI نزدیک صفرند، خوشه‌ها **ارتباط معناداری با تأیید یا رد وام ندارند**؛ "
           "ساختار غالب خوشه‌بندی (اندازه‌ی مالی متقاضی) با عامل اصلی تصمیم‌گیری وام (`cibil_score`) تفاوت دارد."
           if (rate.max() - rate.min() < 0.1 and abs(ex["ARI_train"]) < 0.05)
           else "نرخ تأیید در خوشه‌ها تفاوت محسوسی دارد و خوشه‌ها تا حدی با وضعیت وام مرتبط‌اند."))
    add("\n")

    # ------------------------------------------------------------ 7 comparison
    add("## ۷. مقایسه‌ی نهایی مدل‌های طبقه‌بندی (همه روی یک تقسیم آموزش/آزمون)\n")
    tab = metrics[["model", "accuracy", "precision_Rejected", "recall_Rejected", "f1_Rejected", "precision_Approved",
                   "recall_Approved", "f1_Approved", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc"]]
    add(md_table(tab) + "\n")
    add("نمودارهای مقایسه: `model_comparison_overall.png` و `model_comparison_per_class.png`. K-Means وارد این جدول نشده است زیرا طبقه‌بند نیست؛ ROC-AUC برای طبقه‌بند قانون‌محور تعریف نشده است.\n")
    best = metrics.loc[metrics["f1_macro"].idxmax(), "model"]
    ordered = metrics.sort_values("f1_macro", ascending=False)
    add(f"- بهترین مدل بر اساس macro-F1 روی آزمون: **{best}** (ترتیب: " + " > ".join(f"{r.model} ({r.f1_macro:.3f})" for r in ordered.itertuples()) + ").")
    for r in metrics.itertuples():
        better = NEGATIVE if r.recall_Rejected > r.recall_Approved else POSITIVE
        add(f"- {r.model}: Recall کلاس {NEGATIVE} = {r.recall_Rejected:.3f} و کلاس {POSITIVE} = {r.recall_Approved:.3f} ⇒ درخواست‌های **{better}** را بهتر شناسایی می‌کند.")
    add("- تفاوت DT و NB: درخت تصمیم مرزهای آستانه‌ای (مثل `cibil_score ≤ آستانه`) و اثر متقابل ویژگی‌ها را مستقیم یاد می‌گیرد؛ Naive Bayes ویژگی‌ها را مستقل شرطی فرض می‌کند و برای ویژگی‌های عددی یا توزیع پارامتری یا گسسته‌سازی نیاز دارد، لذا وقتی تصمیم اصلی یک «آستانه‌ی تند» روی یک ویژگی است (در اینجا `cibil_score`، بخش ۳)، چگالی‌های هموار یا بازه‌های چندکی احتمالاً نمی‌توانند آن مرز را به دقت درخت بازسازی کنند. این یک توضیح محتمل است و با آزمایش جداگانه ثابت نشده است. "
        "طبقه‌بند قانون‌محور هم به‌دلیل گسسته‌سازی درشت (۳ بازه) مرز دقیق آستانه را از دست می‌دهد.\n")

    # ------------------------------------------------------------ 8 limitations
    add("## ۸. محدودیت‌ها\n")
    add(f"- فقط یک تقسیم آموزش/آزمون ({q['n_test']} نمونه‌ی آزمون) استفاده شده است؛ اختلاف‌های کوچک بین مدل‌ها (مثلاً چند دهم درصد) لزوماً معنادار نیستند. برای اطمینان بیشتر می‌توان CV تکراری و آزمون آماری به کار برد.")
    add("- هایپرپارامترهای FP (min_support، min_confidence، تعداد بازه‌ها) و k در K-Means از پیش تعیین یا با معیار داخلی انتخاب شده‌اند و حساسیت نتایج به آن‌ها بررسی کامل نشده است.")
    add("- قوانین انجمنی و اهمیت ویژگی‌ها «همبستگی» را نشان می‌دهند، نه رابطه‌ی علّی. وزن بسیار زیاد `cibil_score` در تصمیم نشان می‌دهد وضعیت وام در این داده تقریباً با یک ویژگی توضیح داده می‌شود؛ ممکن است در داده‌های واقعی بانکی چنین نباشد؛ بنابراین تعمیم نتایج به آن محیط‌ها باید با احتیاط انجام شود.")
    add("- پیش‌بینی وضعیت وام می‌تواند پیامد انصافی (Fairness) داشته باشد؛ ویژگی‌هایی مانند تحصیلات و خوداشتغالی بدون بررسی تبعیض احتمالی نباید در سامانه‌ی واقعی استفاده شوند.")
    add("- نمودارها عمداً با برچسب انگلیسی تولید شده‌اند تا مشکل نمایش حروف فارسی در Matplotlib پیش نیاید.\n")
    add("## ۹. فهرست خروجی‌ها\n")
    add("- `tables/`: جدول‌های CSV (معیارها، گزارش‌های طبقه‌بندی، Confusion Matrix، Feature Importance، Itemsets، قوانین، انتخاب k، پروفایل خوشه‌ها، احتمال‌های NB و ...).")
    add("- `figures/`: همه‌ی نمودارهای PNG. `dt_tree_rules.txt`: قوانین متنی درخت. `run_info.json`: نسخه‌ی کتابخانه‌ها و پارامترهای اجرا.")
    path.write_text("\n".join(L), encoding="utf-8")
