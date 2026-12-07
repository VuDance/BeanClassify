"""Chạy toàn bộ quy trình: dữ liệu → EDA → mô hình → phân tích → ảnh → báo cáo."""
from __future__ import annotations

import time

from src import balance, data, eda, feature_study, image_validation, model_analysis
from src import modeling, report, report_assets
from src.utils import setup_console


def main() -> None:
    setup_console()
    steps = [
        ("1/9 Làm sạch và chia dữ liệu", lambda: data.build_dataset()),
        ("2/9 Phân tích khám phá", lambda: eda.run_eda()),
        ("3/9 Huấn luyện RF / SVM / MLP", lambda: modeling.run_modeling()),
        ("4/9 Thí nghiệm cân bằng", run_balance),
        ("5/9 Phân tích đặc trưng", lambda: feature_study.run_feature_study()),
        ("6/9 Phân tích mô hình và sai số", lambda: model_analysis.run_model_analysis()),
        ("7/9 Sơ đồ pipeline", lambda: report_assets.draw_pipeline()),
        ("8/9 Kiểm thử hệ thống ảnh", run_image_validation),
        ("9/9 Sinh báo cáo DOCX", lambda: report.build_report()),
    ]
    total = time.perf_counter()
    for title, fn in steps:
        start = time.perf_counter()
        print(f"\n=== {title} ===")
        fn()
        print(f"--- {title}: {time.perf_counter() - start:.1f}s ---")
    print(f"\nHoàn tất trong {time.perf_counter() - total:.1f}s")


def run_balance() -> None:
    df = balance.run_balance_experiment()
    balance.plot_balance(df)
    balance.cv_balanced_comparison()


def run_image_validation() -> None:
    df = image_validation.validate(n_per_class=30)
    image_validation.plot_validation(df)
    image_validation.make_demo_images()
    image_validation.plot_image_demo("BOMBAY")


if __name__ == "__main__":
    main()
