"""Nhận diện loại đậu từ ảnh: phân đoạn, trích xuất đặc trưng, dự đoán, chú thích."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config as C
from .image_features import BeanRegion, load_image, measure_beans, scale_features
from .utils import setup_console


def _font(size: int):
    try:
        import matplotlib

        path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    except Exception:
        pass
    for name in ("arial.ttf", "segoeui.ttf", "tahoma.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


class BeanPredictor:
    """Bọc mô hình đầy đủ (16 đặc trưng) và mô hình bất biến tỉ lệ (8 đặc trưng)."""

    def __init__(self, model_dir: Path | str = C.MODEL_DIR):
        model_dir = Path(model_dir)
        self.full_model = joblib.load(model_dir / "best_model.joblib")
        self.shape_model = joblib.load(model_dir / "model_shape.joblib")
        self.encoder = joblib.load(model_dir / "label_encoder.joblib")
        meta_path = model_dir / "model_meta.json"
        self.meta = (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        )
        self.classes = list(self.encoder.classes_)

    def predict(
        self, features: dict[str, float], px_per_mm: float | None = None, top_k: int = 3
    ) -> dict:
        calibrated = bool(px_per_mm and px_per_mm > 0)
        feats = scale_features(features, px_per_mm) if calibrated else dict(features)
        model = self.full_model if calibrated else self.shape_model
        names = C.ALL_FEATURES if calibrated else C.INVARIANT_FEATURES
        x = np.array([[feats[n] for n in names]], dtype=float)
        proba = model.predict_proba(x)[0]
        order = np.argsort(proba)[::-1][: max(1, top_k)]
        top = [
            {
                "class": self.classes[i],
                "class_vi": C.CLASS_VI[self.classes[i]],
                "probability": float(proba[i]),
            }
            for i in order
        ]
        return {
            "class": top[0]["class"],
            "class_vi": top[0]["class_vi"],
            "confidence": top[0]["probability"],
            "top_k": top,
            "mode": "calibrated" if calibrated else "shape_only",
            "px_per_mm": px_per_mm,
        }


def _draw_annotations(
    bgr: np.ndarray, beans: list[BeanRegion], results: list[dict]
) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    h, w = rgb.shape[:2]
    size = max(14, min(h, w) // 38)
    font = _font(size)
    small = _font(max(12, int(size * 0.8)))
    for i, (bean, res) in enumerate(zip(beans, results), start=1):
        pts = bean.contour.reshape(-1, 2)
        poly = [tuple(map(int, p)) for p in pts]
        draw.line(poly + [poly[0]], fill=(0, 230, 90), width=max(2, size // 10))
        x, y, bw, bh = bean.bbox
        text = f"{i}. {res['class_vi']}  {res['confidence'] * 100:.0f}%"
        tw = draw.textlength(text, font=font)
        tx = max(4, min(x, w - tw - 8))
        ty = max(4, y - size - 10)
        draw.rectangle([tx - 3, ty - 2, tx + tw + 5, ty + size + 6],
                       fill=(0, 0, 0))
        draw.text((tx, ty), text, fill=(255, 255, 255), font=font)
        if len(res["top_k"]) > 1:
            alt = res["top_k"][1]
            sub = f"{alt['class_vi']} {alt['probability'] * 100:.0f}%"
            sw = draw.textlength(sub, font=small)
            sy = ty + size + 8
            draw.rectangle([tx - 3, sy - 1, tx + sw + 5, sy + size * 0.85 + 4],
                           fill=(0, 0, 0))
            draw.text((tx, sy), sub, fill=(255, 220, 120), font=small)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _draw_masks(bgr: np.ndarray, beans: list[BeanRegion]) -> np.ndarray:
    out = (bgr * 0.35).astype(np.uint8)
    colors = [(40, 200, 80), (60, 120, 240), (240, 150, 40), (200, 60, 200),
              (40, 220, 220), (230, 220, 60), (160, 100, 255)]
    for i, bean in enumerate(beans):
        color = colors[i % len(colors)]
        out[bean.mask > 0] = color
    for bean in beans:
        x, y, w, h = bean.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 2)
    return out


def process_image(
    path: Path,
    predictor: BeanPredictor,
    out_dir: Path,
    px_per_mm: float | None,
    top_k: int = 3,
    save: bool = True,
) -> list[dict]:
    bgr = load_image(str(path))
    beans = measure_beans(bgr)
    beans.sort(key=lambda b: (b.bbox[0], b.bbox[1]))
    results = []
    for bean in beans:
        pred = predictor.predict(bean.features, px_per_mm=px_per_mm, top_k=top_k)
        results.append(pred)

    if save and beans:
        out_dir.mkdir(parents=True, exist_ok=True)
        annotated = _draw_annotations(bgr, beans, results)
        cv2.imwrite(str(out_dir / f"{path.stem}_annotated.jpg"), annotated,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        cv2.imwrite(str(out_dir / f"{path.stem}_mask.png"), _draw_masks(bgr, beans))

    rows = []
    for i, (bean, res) in enumerate(zip(beans, results), start=1):
        row = {
            "image": path.name,
            "bean_id": i,
            "class": res["class"],
            "class_vi": res["class_vi"],
            "confidence": res["confidence"],
            "mode": res["mode"],
            "top2": res["top_k"][1]["class_vi"] if len(res["top_k"]) > 1 else "",
            "top2_prob": res["top_k"][1]["probability"] if len(res["top_k"]) > 1 else "",
            "area_px": bean.features["Area"],
            "major_px": bean.features["MajorAxisLength"],
            "minor_px": bean.features["MinorAxisLength"],
            "aspect": bean.features["AspectRatio"],
            "roundness": bean.features["Roundness"],
            "touches_border": bean.touches_border,
        }
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    setup_console()
    parser = argparse.ArgumentParser(
        description="Nhận diện loại đậu khô từ ảnh (7 lớp: Barbunya, Bombay, Cali, "
        "Dermason, Horoz, Seker, Sira)."
    )
    parser.add_argument("images", nargs="+", help="Đường dẫn ảnh (jpg/png/...)")
    parser.add_argument("--model-dir", default=str(C.MODEL_DIR))
    parser.add_argument("--out-dir", default=str(C.REPORT_DIR / "predictions"))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--px-per-mm", type=float, default=None,
        help="Độ phân giải vật lý của ảnh (pixel trên mm). Nếu có, dùng mô hình "
             "16 đặc trưng; nếu không, chỉ dùng 8 đặc trưng bất biến tỉ lệ.",
    )
    parser.add_argument(
        "--ref-mm", type=float, default=None,
        help="Đường kính thật của vật tham chiếu trong ảnh (mm), ví dụ 25 với đồng xu.",
    )
    parser.add_argument(
        "--ref-px", type=float, default=None,
        help="Đường kính pixel của vật tham chiếu trong ảnh.",
    )
    parser.add_argument("--no-save", action="store_true", help="Không lưu ảnh kết quả")
    args = parser.parse_args(argv)

    px_per_mm = args.px_per_mm
    if px_per_mm is None and args.ref_mm and args.ref_px:
        px_per_mm = args.ref_px / args.ref_mm
    if px_per_mm:
        print(f"Hiệu chuẩn: {px_per_mm:.2f} pixel/mm "
              f"(bộ dữ liệu giả định {C.DATASET_PX_PER_MM:.1f} pixel/mm)")
    else:
        print("Chưa hiệu chuẩn: dùng mô hình 8 đặc trưng bất biến tỉ lệ (độ chính xác thấp hơn).\n"
              "Gợi ý: chụp kèm đồng xu và dùng --ref-mm 25 --ref-px <đường kính pixel>.")

    predictor = BeanPredictor(args.model_dir)
    out_dir = Path(args.out_dir)
    all_rows: list[dict] = []
    for image in args.images:
        path = Path(image)
        if not path.exists():
            print(f"[BỎ QUA] không tìm thấy: {path}")
            continue
        try:
            rows = process_image(path, predictor, out_dir, px_per_mm,
                                 args.top_k, save=not args.no_save)
        except Exception as exc:  # noqa: BLE001
            print(f"[LỖI] {path.name}: {exc}")
            continue
        all_rows.extend(rows)
        print(f"\nẢnh: {path.name}  ({len(rows)} hạt)")
        if not rows:
            print("  Không phát hiện hạt nào. Thử nền tương phản hơn hoặc ảnh lớn hơn.")
        for row in rows:
            alt = f" | top-2: {row['top2']} {row['top2_prob'] * 100:.1f}%" if row["top2"] else ""
            print(f"  {row['bean_id']:2d}. {row['class_vi']:9s} "
                  f"{row['confidence'] * 100:5.1f}%{alt} | "
                  f"area={row['area_px']:,.0f}px")

    if all_rows:
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "predictions.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        (out_dir / "predictions.json").write_text(
            json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nĐã lưu: {csv_path}")
        if not args.no_save:
            print(f"Ảnh chú thích: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
