"""Tiện ích dùng chung: console UTF-8 và cấu hình biểu đồ."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def setup_console() -> None:
    """Bảo đảm in được tiếng Việt trên console Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def setup_matplotlib():
    """Cấu hình matplotlib ổn định trong môi trường không có màn hình."""
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".matplotlib")
    os.environ["MPLBACKEND"] = "Agg"
    (ROOT / ".matplotlib").mkdir(exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt
