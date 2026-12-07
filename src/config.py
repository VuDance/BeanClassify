"""Cấu hình chung cho dự án phân loại đậu khô."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "DryBeanDataset"
RAW_ARFF = RAW_DIR / "Dry_Bean_Dataset.arff"
RAW_XLSX = RAW_DIR / "Dry_Bean_Dataset.xlsx"

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
TAB_DIR = REPORT_DIR / "tables"
DEMO_DIR = REPORT_DIR / "demo_images"

for _d in (DATA_DIR, MODEL_DIR, REPORT_DIR, FIG_DIR, TAB_DIR, DEMO_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42

CLASSES = ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"]

CLASS_VI = {
    "BARBUNYA": "Barbunya",
    "BOMBAY": "Bombay",
    "CALI": "Cali",
    "DERMASON": "Dermason",
    "HOROZ": "Horoz",
    "SEKER": "Seker",
    "SIRA": "Sira",
}

COLORS = {
    "BARBUNYA": "#C0392B",
    "BOMBAY": "#8E44AD",
    "CALI": "#2980B9",
    "DERMASON": "#D4A017",
    "HOROZ": "#E67E22",
    "SEKER": "#27AE60",
    "SIRA": "#16A085",
}

# Nhóm đặc trưng -------------------------------------------------------------
SIZE_FEATURES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "ConvexArea", "EquivDiameter",
]
SHAPE_FEATURES = [
    "AspectRatio", "Eccentricity", "Extent", "Solidity",
    "Roundness", "Compactness",
]
SHAPE_FACTORS = ["ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"]
ALL_FEATURES = SIZE_FEATURES + SHAPE_FEATURES + SHAPE_FACTORS

# 8 đặc trưng bất biến với tỉ lệ (dùng cho ảnh chưa hiệu chuẩn)
INVARIANT_FEATURES = [
    "AspectRatio", "Eccentricity", "Extent", "Solidity",
    "Roundness", "Compactness", "ShapeFactor3", "ShapeFactor4",
]

# 5 phép đo độc lập + Extent (các đặc trưng còn lại là hàm suy dẫn)
CORE_FEATURES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "ConvexArea", "Extent",
]

FEATURE_GROUPS = {
    "Kích thước (6)": SIZE_FEATURES,
    "Hình dạng (10)": SHAPE_FEATURES + SHAPE_FACTORS,
    "Bất biến tỉ lệ (8)": INVARIANT_FEATURES,
    "Đo độc lập (6)": CORE_FEATURES,
}

FEATURE_LABELS_VI = {
    "Area": "Diện tích",
    "Perimeter": "Chu vi",
    "MajorAxisLength": "Trục dài",
    "MinorAxisLength": "Trục ngắn",
    "AspectRatio": "Tỉ lệ trục",
    "Eccentricity": "Độ lệch tâm",
    "ConvexArea": "Diện tích lồi",
    "EquivDiameter": "Đường kính tương đương",
    "Extent": "Độ đầy (Extent)",
    "Solidity": "Độ lồi (Solidity)",
    "Roundness": "Độ tròn",
    "Compactness": "Độ đặc",
    "ShapeFactor1": "SF1",
    "ShapeFactor2": "SF2",
    "ShapeFactor3": "SF3",
    "ShapeFactor4": "SF4",
}

# Giả định hiệu chuẩn của bộ dữ liệu gốc: ảnh chụp ở khoảng 26 pixel/mm
# (tương ứng hạt đậu dài ~10-25 mm). Có thể đổi khi dùng ảnh thật.
DATASET_PX_PER_MM = 26.0

TEST_SIZE = 0.20
CV_FOLDS = 5
