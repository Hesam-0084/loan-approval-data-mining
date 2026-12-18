"""توابع کمکی: مسیرها، لاگ، ذخیره‌ی نمودار.
Helper utilities: output folders, logging, figure saving."""
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # بدون نیاز به GUI؛ نمودارها مستقیم در فایل ذخیره می‌شوند
import matplotlib.pyplot as plt
import seaborn as sns

# تنظیمات ظاهری یکسان برای همه‌ی نمودارها
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "axes.titleweight": "bold"})

PALETTE_STATUS = {"Approved": "#2E8B57", "Rejected": "#C0392B"}


def get_logger(name: str = "loan_project") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def make_output_dirs(output_dir: str):
    """پوشه‌ی خروجی + زیرپوشه‌ی نمودارها و جدول‌ها را می‌سازد."""
    out = Path(output_dir)
    figs = out / "figures"
    tables = out / "tables"
    for p in (out, figs, tables):
        p.mkdir(parents=True, exist_ok=True)
    return out, figs, tables


def save_fig(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
