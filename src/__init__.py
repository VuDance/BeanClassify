"""Mã nguồn dự án phân loại đậu khô."""
import os
from pathlib import Path

# Phải đặt trước khi matplotlib được import (seaborn cũng import matplotlib)
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib")
)
