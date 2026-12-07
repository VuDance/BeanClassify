"""Sinh ảnh đậu mô phỏng và kiểm tra kỹ thuật pipeline nhận diện ảnh.

Bộ dữ liệu gốc không kèm ảnh thô, nên phần này dùng ảnh mô phỏng được dựng từ
chính các đặc trưng hình thái của từng mẫu để:
  * đo sai số trích xuất đặc trưng (diện tích, trục, chu vi, ...);
  * chạy thử toàn bộ chuỗi phân đoạn → đặc trưng → mô hình;
  * tạo ảnh minh hoạ cho báo cáo.
Đây là kiểm tra kỹ thuật, không thay thế đánh giá trên ảnh thật.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from . import config as C
from .image_features import measure_beans
from .predict_image import BeanPredictor, _draw_annotations, _draw_masks
from .utils import setup_console, setup_matplotlib

plt = setup_matplotlib()

# Màu hạt gần với thực tế (BGR)
BEAN_COLORS = {
    "BARBUNYA": (70, 90, 165),
    "BOMBAY": (205, 225, 235),
    "CALI": (95, 120, 165),
    "DERMASON": (120, 165, 200),
    "HOROZ": (75, 105, 150),
    "SEKER": (170, 200, 220),
    "SIRA": (105, 140, 170),
}


def render_bean(
    row: pd.Series,
    seed: int = 0,
    canvas: int = 1100,
    scale: float = 1.0,
    rotation: float | None = None,
    background: str = "light",
) -> np.ndarray:
    """Dựng ảnh một hạt đậu từ đặc trưng hình thái (L, l, Solidity, Extent)."""
    rng = np.random.default_rng(seed)
    h = w = canvas
    if background == "light":
        bg_level = rng.uniform(222, 242)
        grad = rng.uniform(-6, 6, 3)
    else:
        bg_level = rng.uniform(25, 45)
        grad = rng.uniform(-4, 4, 3)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.full((h, w, 3), bg_level, np.float64)
    for ch in range(3):
        base[..., ch] += (xx / w) * grad[ch] + (yy / h) * grad[ch] * 0.6
    base += rng.normal(0, 2.2, (h, w, 3))
    img = np.clip(base, 0, 255).astype(np.uint8)

    a = float(row["MajorAxisLength"]) * scale / 2
    b = float(row["MinorAxisLength"]) * scale / 2
    theta = np.deg2rad(float(rng.uniform(0, 180)) if rotation is None else rotation)
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    solidity = float(row.get("Solidity", 0.988))
    amp = float(np.clip((1.0 - solidity) * 1.6, 0.002, 0.055))
    phase = rng.uniform(0, 2 * np.pi, 3)
    radial = (
        1.0
        + amp * np.sin(3 * t + phase[0])
        + 0.55 * amp * np.sin(5 * t + phase[1])
        + 0.35 * amp * np.sin(7 * t + phase[2])
    )
    # rốn hạt (hilum): một vết lõm nhỏ làm giảm solidity/roundness như hạt thật
    notch = float(np.clip((0.992 - solidity) * 9.0, 0.006, 0.16))
    t0 = rng.uniform(0, 2 * np.pi)
    radial = radial * (1.0 - notch * np.exp(-((np.angle(np.exp(1j * (t - t0)))) ** 2) / 0.05))
    x = a * np.cos(t) * radial
    y = b * np.sin(t) * radial
    xr = x * np.cos(theta) - y * np.sin(theta) + w / 2
    yr = x * np.sin(theta) + y * np.cos(theta) + h / 2
    pts = np.round(np.stack([xr, yr], axis=1)).astype(np.int32)

    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    color = np.array(BEAN_COLORS.get(str(row.get("Class", "SEKER")), (150, 170, 200)),
                     np.float64)
    color = np.clip(color + rng.normal(0, 10, 3), 0, 255)

    # đổ bóng khối: tâm sáng hơn, viền tối hơn
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist = dist / (dist.max() + 1e-9)
    shade = (0.72 + 0.38 * dist)[..., None]
    img[mask > 0] = np.clip(color * shade[mask > 0], 0, 255)

    # vân bề mặt
    tex = rng.normal(0, 6, (h, w, 1))
    img = np.clip(img.astype(np.float64) + tex * (mask[..., None] > 0), 0, 255).astype(np.uint8)
    if str(row.get("Class")) == "BARBUNYA":
        for _ in range(int(rng.integers(15, 40))):
            cx = int(rng.uniform(w * 0.3, w * 0.7))
            cy = int(rng.uniform(h * 0.3, h * 0.7))
            if mask[cy, cx] > 0:
                cv2.circle(img, (cx, cy), int(rng.uniform(2, 6)),
                           tuple(int(v) for v in np.clip(color * 0.55, 0, 255)), -1)

    # bóng nhẹ
    shadow = np.zeros((h, w), np.uint8)
    cv2.fillPoly(shadow, [pts + np.array([6, 9])], 255)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 9)
    dark = img.astype(np.float64) * 0.88
    img = np.where(shadow[..., None] > 40,
                   img * 0.88 + dark * 0.12, img).astype(np.uint8)

    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    img = np.clip(img.astype(np.float64) + rng.normal(0, 2.0, (h, w, 3)), 0, 255)
    return img.astype(np.uint8)


def validate(n_per_class: int = 30) -> pd.DataFrame:
    test = pd.read_csv(C.TAB_DIR / "test_predictions.csv")
    predictor = BeanPredictor()
    rows = []
    for cls in C.CLASSES:
        sub = test[test["true_class"] == cls].head(n_per_class)
        for i, row in enumerate(sub.itertuples()):
            series = pd.Series(row._asdict())
            img = render_bean(series, seed=1000 * C.CLASSES.index(cls) + i)
            beans = measure_beans(img)
            if len(beans) != 1:
                rows.append({"Class": cls, "detected": len(beans), "ok": False})
                continue
            feats = beans[0].features
            pred = predictor.predict(feats, px_per_mm=C.DATASET_PX_PER_MM, top_k=1)
            rows.append(
                {
                    "Class": cls,
                    "detected": 1,
                    "ok": True,
                    "pred": pred["class"],
                    "confidence": pred["confidence"],
                    "Area_err": abs(feats["Area"] - row.Area) / row.Area,
                    "Major_err": abs(feats["MajorAxisLength"] - row.MajorAxisLength)
                    / row.MajorAxisLength,
                    "Minor_err": abs(feats["MinorAxisLength"] - row.MinorAxisLength)
                    / row.MinorAxisLength,
                    "Perimeter_err": abs(feats["Perimeter"] - row.Perimeter) / row.Perimeter,
                    "Extent_err": abs(feats["Extent"] - row.Extent) / row.Extent,
                    "Solidity_err": abs(feats["Solidity"] - row.Solidity) / row.Solidity,
                    "Roundness_err": abs(feats["Roundness"] - row.Roundness) / row.Roundness,
                    "touches_border": beans[0].touches_border,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(C.TAB_DIR / "17_image_validation.csv", index=False)
    ok = df[df["ok"]]
    acc = accuracy_score(ok["Class"], ok["pred"])
    f1 = f1_score(ok["Class"], ok["pred"], average="macro")
    cm = confusion_matrix(ok["Class"], ok["pred"], labels=C.CLASSES)
    metrics = {
        "n_images": int(len(df)),
        "n_detected_ok": int(len(ok)),
        "detection_rate": float(len(ok) / len(df)),
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "mean_errors": {
            c: float(ok[c].mean())
            for c in df.columns
            if c.endswith("_err")
        },
        "median_errors": {
            c: float(ok[c].median())
            for c in df.columns
            if c.endswith("_err")
        },
    }
    (C.TAB_DIR / "18_image_validation_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(pd.DataFrame(cm, index=C.CLASSES, columns=C.CLASSES).to_string())
    return df


def plot_validation(df: pd.DataFrame) -> None:
    ok = df[df["ok"]]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    errs = {
        "Diện tích": ok["Area_err"].mean() * 100,
        "Trục dài": ok["Major_err"].mean() * 100,
        "Trục ngắn": ok["Minor_err"].mean() * 100,
        "Chu vi": ok["Perimeter_err"].mean() * 100,
        "Extent": ok["Extent_err"].mean() * 100,
        "Solidity": ok["Solidity_err"].mean() * 100,
        "Độ tròn": ok["Roundness_err"].mean() * 100,
    }
    axes[0].barh(list(errs.keys()), list(errs.values()), color="#2E86C1")
    for i, v in enumerate(errs.values()):
        axes[0].text(v + 0.05, i, f"{v:.1f}%", va="center", fontsize=8.5)
    axes[0].set_xlabel("Sai số tương đối trung bình (%)")
    axes[0].set_title("Sai số trích xuất đặc trưng từ ảnh mô phỏng")
    axes[0].set_xlim(0, max(errs.values()) * 1.25)

    cm = confusion_matrix(ok["Class"], ok["pred"], labels=C.CLASSES)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    im = axes[1].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_xticks(range(len(C.CLASSES)))
    axes[1].set_xticklabels([C.CLASS_VI[c] for c in C.CLASSES], rotation=35, ha="right")
    axes[1].set_yticks(range(len(C.CLASSES)))
    axes[1].set_yticklabels([C.CLASS_VI[c] for c in C.CLASSES])
    for i in range(len(C.CLASSES)):
        for j in range(len(C.CLASSES)):
            if cm[i, j]:
                axes[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                             fontsize=8, color="white" if cm_norm[i, j] > 0.5 else "black")
    axes[1].set_title("Ma trận nhầm lẫn trên ảnh mô phỏng")
    axes[1].set_xlabel("Dự đoán")
    axes[1].set_ylabel("Thực tế")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig15_image_validation.png")
    plt.close(fig)


def make_demo_images() -> list[dict]:
    """Tạo ảnh minh hoạ cho từng lớp (chọn mẫu kiểm thử được nhận đúng)."""
    train = pd.read_csv(C.DATA_DIR / "train.csv")
    test = pd.read_csv(C.TAB_DIR / "test_predictions.csv")
    predictor = BeanPredictor()
    out = []
    for ci, cls in enumerate(C.CLASSES):
        candidates = test[test["true_class"] == cls].head(30)
        best = None
        best_conf = -1.0
        for i, row in enumerate(candidates.itertuples()):
            data = {k: float(v) for k, v in row._asdict().items()
                    if k not in ("Index", "true_class", "pred_class", "Class")}
            data["Class"] = cls
            series = pd.Series(data, dtype=object)
            img = render_bean(series, seed=100 * ci + i, canvas=1000)
            beans = measure_beans(img)
            if not beans or beans[0].touches_border:
                continue
            pred = predictor.predict(beans[0].features, px_per_mm=C.DATASET_PX_PER_MM,
                                     top_k=3)
            if pred["class"] == cls and pred["confidence"] > best_conf:
                best_conf = pred["confidence"]
                best = (img, beans, pred)
        if best is None:
            vals = train[train["Class"] == cls].mean(numeric_only=True).to_dict()
            vals["Class"] = cls
            img = render_bean(pd.Series(vals, dtype=object), seed=ci, canvas=1000)
            beans = measure_beans(img)
            pred = predictor.predict(beans[0].features, px_per_mm=C.DATASET_PX_PER_MM,
                                     top_k=3)
            best = (img, beans, pred)
        img, beans, pred = best
        annotated = _draw_annotations(img, beans, [pred])
        path = C.DEMO_DIR / f"demo_{C.CLASS_VI[cls].lower()}.jpg"
        cv2.imwrite(str(path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        cv2.imwrite(str(C.DEMO_DIR / f"demo_{C.CLASS_VI[cls].lower()}_original.jpg"), img,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        cv2.imwrite(str(C.DEMO_DIR / f"demo_{C.CLASS_VI[cls].lower()}_mask.png"),
                    _draw_masks(img, beans))
        out.append(
            {
                "Class": cls,
                "pred": pred["class"],
                "confidence": pred["confidence"],
                "top2": pred["top_k"][1]["class_vi"] if len(pred["top_k"]) > 1 else "",
                "path": str(path),
            }
        )
    pd.DataFrame(out).to_csv(C.TAB_DIR / "19_demo_predictions.csv", index=False)
    return out


def plot_image_demo(cls: str = "BOMBAY") -> None:
    """Ảnh minh hoạ 3 bước: ảnh gốc → mặt nạ → kết quả nhận diện."""
    name = C.CLASS_VI[cls].lower()
    files = [
        (C.DEMO_DIR / f"demo_{name}_original.jpg", "Ảnh đầu vào"),
        (C.DEMO_DIR / f"demo_{name}_mask.png", "Phân đoạn (mặt nạ)"),
        (C.DEMO_DIR / f"demo_{name}.jpg", "Kết quả nhận diện"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for ax, (path, title) in zip(axes, files):
        img = cv2.imread(str(path))
        if img is None:
            ax.axis("off")
            continue
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig22_image_demo.png")
    plt.close(fig)


if __name__ == "__main__":
    setup_console()
    df = validate(n_per_class=30)
    plot_validation(df)
    demos = make_demo_images()
    plot_image_demo("BOMBAY")
    print(pd.DataFrame(demos)[["Class", "pred", "confidence", "top2"]].to_string(index=False))
