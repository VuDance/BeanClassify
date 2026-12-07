"""Đọc, làm sạch, kiểm tra và chia tập dữ liệu đậu khô."""
from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from . import config as C


# ---------------------------------------------------------------------------
# Đọc dữ liệu
# ---------------------------------------------------------------------------
def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Đọc file ARFF gốc (không phụ thuộc scipy.io.arff)."""
    path = Path(path or C.RAW_ARFF)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    data_start = next(
        i for i, line in enumerate(lines) if line.strip().upper().startswith("@DATA")
    )
    columns = []
    for line in lines[:data_start]:
        s = line.strip()
        if s.upper().startswith("@ATTRIBUTE"):
            columns.append(s.split()[1])
    df = pd.read_csv(
        StringIO("\n".join(lines[data_start + 1:])),
        names=columns,
        na_values=["?", ""],
    )
    return df


def normalise_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(
        columns={
            "AspectRation": "AspectRatio",  # lỗi chính tả trong ARFF gốc
            "roundness": "Roundness",
        }
    )
    df["Class"] = df["Class"].astype(str).str.strip().str.upper()
    return df


# ---------------------------------------------------------------------------
# Kiểm tra chất lượng dữ liệu
# ---------------------------------------------------------------------------
def validity_checks(df: pd.DataFrame) -> dict[str, int]:
    checks = {
        "Area > 0": df["Area"] > 0,
        "Perimeter > 0": df["Perimeter"] > 0,
        "MajorAxisLength > 0": df["MajorAxisLength"] > 0,
        "MinorAxisLength > 0": df["MinorAxisLength"] > 0,
        "Minor <= Major": df["MinorAxisLength"] <= df["MajorAxisLength"],
        "ConvexArea >= Area": df["ConvexArea"] >= df["Area"],
        "0 < Solidity <= 1": (df["Solidity"] > 0) & (df["Solidity"] <= 1),
        "0 < Extent <= 1": (df["Extent"] > 0) & (df["Extent"] <= 1),
        "0 < Roundness <= 1": (df["Roundness"] > 0) & (df["Roundness"] <= 1),
        "0 <= Eccentricity <= 1": (df["Eccentricity"] >= 0) & (df["Eccentricity"] <= 1),
    }
    return {name: int((~mask).sum()) for name, mask in checks.items()}


def derived_consistency(df: pd.DataFrame) -> dict[str, float]:
    """Sai số tương đối lớn nhất khi tính lại các đặc trưng suy dẫn."""
    A = df["Area"].astype(float)
    P = df["Perimeter"].astype(float)
    L = df["MajorAxisLength"].astype(float)
    l = df["MinorAxisLength"].astype(float)
    Cv = df["ConvexArea"].astype(float)
    Ed = df["EquivDiameter"].astype(float)

    def rel(a, b):
        return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))

    return {
        "AspectRatio = Major/Minor": rel(df["AspectRatio"], L / l),
        "Eccentricity = sqrt(1-(Minor/Major)^2)": rel(
            df["Eccentricity"], np.sqrt(np.clip(1 - (l / L) ** 2, 0, 1))
        ),
        "Roundness = 4*pi*Area/Perimeter^2": rel(df["Roundness"], 4 * np.pi * A / P**2),
        "Compactness = EquivDiameter/Major": rel(df["Compactness"], Ed / L),
        "Solidity = Area/ConvexArea": rel(df["Solidity"], A / Cv),
        "EquivDiameter = sqrt(4*Area/pi)": rel(Ed, np.sqrt(4 * A / np.pi)),
        "SF1 = Major/Area": rel(df["ShapeFactor1"], L / A),
        "SF2 = Area/Major^3": rel(df["ShapeFactor2"], A / L**3),
        "SF3 = 4*Area/(pi*Major^2)": rel(df["ShapeFactor3"], 4 * A / (np.pi * L**2)),
        "SF4 = 4*Area/(pi*Major*Minor)": rel(df["ShapeFactor4"], 4 * A / (np.pi * L * l)),
    }


def flag_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Gắn cờ ngoại lệ theo IQR (trong từng lớp) và IsolationForest (toàn cục).

    Ngoại lệ KHÔNG bị xoá: đó là biến thiên sinh học thật của hạt đậu.
    """
    out = pd.DataFrame(index=df.index)
    size_cols = C.SIZE_FEATURES
    iqr_flags = pd.Series(False, index=df.index)
    for cls, g in df.groupby("Class", sort=False):
        for col in size_cols:
            q1, q3 = g[col].quantile(0.25), g[col].quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            iqr_flags.loc[g.index] |= (g[col] < lo) | (g[col] > hi)
    out["outlier_iqr"] = iqr_flags

    iso = IsolationForest(
        n_estimators=300, contamination=0.02, random_state=C.SEED, n_jobs=1
    )
    X = df[C.ALL_FEATURES].to_numpy(float)
    iso.fit(X)
    out["iforest_score"] = iso.decision_function(X)
    out["outlier_iforest"] = iso.predict(X) == -1
    out["outlier_any"] = out["outlier_iqr"] | out["outlier_iforest"]
    return out


# ---------------------------------------------------------------------------
# Pipeline làm sạch
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    raw_rows = len(df)
    df = normalise_names(df).copy()

    missing = int(df.isna().sum().sum())
    df = df.dropna().reset_index(drop=True)

    # loại bản ghi trùng hoàn toàn trước khi chia tập (tránh rò rỉ dữ liệu)
    dup_mask = df.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    df = df.loc[~dup_mask].reset_index(drop=True)

    invalid = validity_checks(df)
    consistency = derived_consistency(df)

    flags = flag_outliers(df)
    df = pd.concat([df, flags], axis=1)

    unknown = sorted(set(df["Class"]) - set(C.CLASSES))
    if unknown:
        raise ValueError(f"Nhãn lạ: {unknown}")

    log = {
        "raw_rows": raw_rows,
        "missing_values": missing,
        "duplicate_rows_removed": n_dup,
        "rows_after_dedupe": len(df),
        "invalid_value_counts": invalid,
        "invalid_value_total": int(sum(invalid.values())),
        "max_relative_error_derived_features": consistency,
        "outliers": {
            "iqr_rows": int(df["outlier_iqr"].sum()),
            "iforest_rows": int(df["outlier_iforest"].sum()),
            "any_rows": int(df["outlier_any"].sum()),
            "any_share_pct": round(100 * float(df["outlier_any"].mean()), 2),
        },
        "classes": {k: int(v) for k, v in df["Class"].value_counts().items()},
        "class_imbalance_ratio": round(
            float(df["Class"].value_counts().max() / df["Class"].value_counts().min()), 2
        ),
    }
    return df, log, flags


def make_splits(
    df: pd.DataFrame, test_size: float = C.TEST_SIZE
) -> tuple[pd.DataFrame, pd.DataFrame, LabelEncoder, dict]:
    X = df[C.ALL_FEATURES]
    le = LabelEncoder().fit(df["Class"])
    y = le.transform(df["Class"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=C.SEED
    )
    train = X_train.copy()
    train["Class"] = le.inverse_transform(y_train)
    test = X_test.copy()
    test["Class"] = le.inverse_transform(y_test)

    # kiểm tra rò rỉ: không có vector đặc trưng nào trùng giữa train và test
    train_keys = set(map(tuple, X_train.to_numpy()))
    test_keys = set(map(tuple, X_test.to_numpy()))
    overlap = len(train_keys & test_keys)

    info = {
        "train_rows": len(train),
        "test_rows": len(test),
        "test_size": test_size,
        "random_state": C.SEED,
        "train_class_counts": {k: int(v) for k, v in train["Class"].value_counts().items()},
        "test_class_counts": {k: int(v) for k, v in test["Class"].value_counts().items()},
        "train_test_feature_overlap": overlap,
    }
    return train, test, le, info


def build_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    raw = load_raw()
    clean, log, _ = clean_data(raw)
    train, test, le, split_info = make_splits(clean)
    log["split"] = split_info

    clean.to_csv(C.DATA_DIR / "dry_bean_clean.csv", index=False)
    train.to_csv(C.DATA_DIR / "train.csv", index=False)
    test.to_csv(C.DATA_DIR / "test.csv", index=False)
    (C.DATA_DIR / "cleaning_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    feature_dict = pd.DataFrame(
        {
            "Feature": C.ALL_FEATURES,
            "Ten_VI": [C.FEATURE_LABELS_VI[f] for f in C.ALL_FEATURES],
            "Nhom": [
                "Kích thước" if f in C.SIZE_FEATURES else
                "Hình dạng" if f in C.SHAPE_FEATURES else
                "Hệ số hình dạng"
                for f in C.ALL_FEATURES
            ],
        }
    )
    feature_dict.to_csv(C.DATA_DIR / "feature_dictionary.csv", index=False)
    return clean, train, test, log


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean = pd.read_csv(C.DATA_DIR / "dry_bean_clean.csv")
    train = pd.read_csv(C.DATA_DIR / "train.csv")
    test = pd.read_csv(C.DATA_DIR / "test.csv")
    return clean, train, test


def undersample_train(
    X: pd.DataFrame, y: np.ndarray, random_state: int = C.SEED
) -> tuple[pd.DataFrame, np.ndarray]:
    """Cân bằng tập huấn luyện bằng cách lấy mẫu ngẫu nhiên theo lớp nhỏ nhất."""
    tmp = X.copy()
    tmp["__y"] = y
    n_min = int(tmp["__y"].value_counts().min())
    parts = [
        g.sample(n=n_min, random_state=random_state)
        for _, g in tmp.groupby("__y", sort=True)
    ]
    bal = pd.concat(parts).sample(frac=1.0, random_state=random_state)
    return bal.drop(columns="__y"), bal["__y"].to_numpy()


def balanced_test_indices(y_test: np.ndarray, random_state: int = C.SEED) -> np.ndarray:
    """Chỉ số của một tập kiểm thử cân bằng (lấy theo lớp ít nhất)."""
    rng = np.random.default_rng(random_state)
    idx = []
    for cls in np.unique(y_test):
        members = np.flatnonzero(y_test == cls)
        take = min(len(members), np.bincount(y_test).min())
        idx.append(rng.choice(members, size=take, replace=False))
    return np.sort(np.concatenate(idx))


if __name__ == "__main__":
    clean, train, test, log = build_dataset()
    print(json.dumps(log, ensure_ascii=False, indent=2)[:2000])
    print("clean", clean.shape, "train", train.shape, "test", test.shape)
