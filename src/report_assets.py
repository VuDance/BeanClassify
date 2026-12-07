"""Sơ đồ minh hoạ kiến trúc hệ thống nhận diện ảnh."""
from __future__ import annotations

import matplotlib.patches as mpatches

from . import config as C
from .utils import setup_matplotlib

plt = setup_matplotlib()


def draw_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    ax.set_xlim(0, 7.6)
    ax.set_ylim(0, 2.9)
    ax.axis("off")

    steps = [
        ("1. Ảnh", "JPG/PNG", "#D6EAF8"),
        ("2. Phân đoạn", "Lab + Otsu", "#D5F5E3"),
        ("3. Đo vùng", "16 đặc trưng", "#FDEBD0"),
        ("4. Hiệu chuẩn", "px/mm", "#F4ECF7"),
        ("5. SVM", "7 lớp", "#FADBD8"),
    ]
    x = 0.08
    w = 1.40
    gap = 0.11
    for title, desc, color in steps:
        box = mpatches.FancyBboxPatch(
            (x, 1.15), w, 0.95, boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=1.0, edgecolor="#34495E", facecolor=color,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, 1.80, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#1B2631")
        ax.text(x + w / 2, 1.47, desc, ha="center", va="center", fontsize=7.2,
                color="#333333")
        x += w + gap
    for i in range(4):
        xa = 0.08 + (i + 1) * (w + gap) - gap + 0.01
        ax.annotate("", xy=(xa + 0.09, 1.62), xytext=(xa - 0.01, 1.62),
                    arrowprops=dict(arrowstyle="->", lw=1.2, color="#34495E"))

    ax.text(3.8, 2.72, "Luồng xử lý ảnh → đặc trưng → phân loại",
            ha="center", va="center", fontsize=9.8, fontweight="bold")
    ax.text(3.8, 0.62,
            "Kết quả: nhãn • xác suất • mặt nạ • ảnh chú thích • CSV/JSON\n"
            "Không hiệu chuẩn → dùng 8 đặc trưng bất biến tỉ lệ",
            ha="center", va="center", fontsize=7.0, color="#566573",
            bbox=dict(boxstyle="round,pad=0.30", fc="#F8F9F9", ec="#BDC3C7"))
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig23_pipeline.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_pipeline()
