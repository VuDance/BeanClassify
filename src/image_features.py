"""Tách hạt đậu khỏi ảnh và trích xuất 16 đặc trưng hình thái.

Bộ dữ liệu gốc được tạo bằng camera độ phân giải cao và các đặc trưng
được tính bằng vùng (regionprops). Ở đây ta tái tạo quy trình đó:

* nền được ước lượng từ viền ảnh, tách bằng khoảng cách màu trong không gian Lab;
* mỗi hạt là một vùng liên thông, đặc trưng lấy từ ``skimage.measure.regionprops``;
* chu vi dùng ước lượng Crofton (chính xác hơn chuỗi điểm ảnh) nhân hệ số
  hiệu chuẩn 1,025 để khớp quy ước đo của bộ dữ liệu gốc.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.measure import label, regionprops

from . import config as C

# Hệ số hiệu chuẩn chu vi: bộ dữ liệu gốc có chu vi lớn hơn chu vi ellipse lý
# thuyết khoảng 2-3% (xem báo cáo, mục hệ thống ảnh).
PERIMETER_CALIBRATION = 1.025

# Ngưỡng diện tích tối thiểu (tỉ lệ diện tích ảnh)
MIN_AREA_FRACTION = 0.0004
# Ngưỡng diện tích tối đa (một hạt không thể chiếm gần hết ảnh)
MAX_AREA_FRACTION = 0.85


@dataclass
class BeanRegion:
    """Một hạt được phát hiện trong ảnh."""

    mask: np.ndarray
    bbox: tuple[int, int, int, int]  # x, y, w, h
    contour: np.ndarray
    features: dict[str, float] = field(default_factory=dict)
    touches_border: bool = False


def _background_distance(bgr: np.ndarray) -> np.ndarray:
    """Bản đồ khoảng cách màu giữa điểm ảnh và nền (ước lượng từ viền)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(4, min(h, w) // 100)
    border = np.concatenate(
        [
            lab[:b].reshape(-1, 3),
            lab[-b:].reshape(-1, 3),
            lab[:, :b].reshape(-1, 3),
            lab[:, -b:].reshape(-1, 3),
        ]
    )
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    dist = (dist - dist.min()) / (dist.max() - dist.min() + 1e-9)
    return (dist * 255).astype(np.uint8)


def _otsu_mask(dist: np.ndarray) -> np.ndarray:
    _, fg = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return fg


def _fallback_mask(bgr: np.ndarray) -> np.ndarray:
    """Phương án dự phòng khi nền không đồng nhất: Otsu xám + chọn cực tính."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, a = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    b = cv2.bitwise_not(a)
    target = 0.25 * gray.size
    return a if abs((a > 0).sum() - target) < abs((b > 0).sum() - target) else b


def segment_beans(bgr: np.ndarray) -> list[BeanRegion]:
    """Tách tất cả các hạt đậu trong ảnh BGR."""
    h, w = bgr.shape[:2]
    fg = _otsu_mask(_background_distance(bgr))
    frac = float((fg > 0).mean())
    if frac < 0.002 or frac > 0.9:
        fg = _fallback_mask(bgr)

    k = max(3, int(round(min(h, w) * 0.006)) // 2 * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    min_area = max(200, MIN_AREA_FRACTION * h * w)
    max_area = MAX_AREA_FRACTION * h * w
    beans: list[BeanRegion] = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        touches = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        beans.append(
            BeanRegion(mask=mask, bbox=(x, y, bw, bh), contour=cnt,
                       touches_border=touches)
        )
    return beans


def extract_features(mask: np.ndarray) -> dict[str, float]:
    """Tính 16 đặc trưng hình thái từ mặt nạ của một hạt."""
    lab = label(mask > 0)
    regions = regionprops(lab)
    if not regions:
        raise ValueError("Mặt nạ rỗng")
    pr = max(regions, key=lambda r: r.area)

    # tương thích nhiều phiên bản scikit-image
    major = getattr(pr, "axis_major_length", None)
    if major is None:
        major = pr.major_axis_length
    minor = getattr(pr, "axis_minor_length", None)
    if minor is None:
        minor = pr.minor_axis_length
    convex_area = getattr(pr, "area_convex", None)
    if convex_area is None:
        convex_area = pr.convex_area

    area = float(pr.area)
    major = float(major)
    minor = float(minor)
    if major <= 0 or minor <= 0 or area <= 0:
        raise ValueError("Vùng hạt không hợp lệ")

    perimeter = float(pr.perimeter_crofton) * PERIMETER_CALIBRATION
    convex_area = float(convex_area)
    equiv = float(np.sqrt(4 * area / np.pi))
    aspect = major / minor
    ecc = float(pr.eccentricity)
    extent = float(pr.extent)
    solidity = float(pr.solidity)
    roundness = float(4 * np.pi * area / perimeter**2)
    compactness = equiv / major
    sf1 = major / area
    sf2 = area / major**3
    sf3 = 4 * area / (np.pi * major**2)
    sf4 = 4 * area / (np.pi * major * minor)

    feats = {
        "Area": area,
        "Perimeter": perimeter,
        "MajorAxisLength": major,
        "MinorAxisLength": minor,
        "AspectRatio": aspect,
        "Eccentricity": ecc,
        "ConvexArea": convex_area,
        "EquivDiameter": equiv,
        "Extent": extent,
        "Solidity": solidity,
        "Roundness": roundness,
        "Compactness": compactness,
        "ShapeFactor1": sf1,
        "ShapeFactor2": sf2,
        "ShapeFactor3": sf3,
        "ShapeFactor4": sf4,
    }
    return feats


def measure_beans(bgr: np.ndarray) -> list[BeanRegion]:
    beans = segment_beans(bgr)
    for bean in beans:
        bean.features = extract_features(bean.mask)
    return beans


def scale_features(
    feats: dict[str, float], px_per_mm: float | None = None
) -> dict[str, float]:
    """Đưa đặc trưng ảnh về thang đo của bộ dữ liệu huấn luyện.

    Nếu biết ``px_per_mm`` của ảnh, quy đổi kích thước vật lý sang pixel tương
    đương của bộ dữ liệu (giả định 26 pixel/mm).  Nếu không, giữ nguyên.
    """
    if not px_per_mm or px_per_mm <= 0:
        return dict(feats)
    factor = C.DATASET_PX_PER_MM / float(px_per_mm)
    out = dict(feats)
    for name in ("Perimeter", "MajorAxisLength", "MinorAxisLength", "EquivDiameter"):
        out[name] = out[name] * factor
    for name in ("Area", "ConvexArea"):
        out[name] = out[name] * factor**2
    # các đặc trưng suy dẫn phải tính lại theo giá trị đã quy đổi
    A, P = out["Area"], out["Perimeter"]
    L, l = out["MajorAxisLength"], out["MinorAxisLength"]
    Ed = out["EquivDiameter"]
    out["AspectRatio"] = L / l
    out["Eccentricity"] = float(np.sqrt(max(0.0, 1 - (l / L) ** 2)))
    out["Roundness"] = 4 * np.pi * A / P**2
    out["Compactness"] = Ed / L
    out["ShapeFactor1"] = L / A
    out["ShapeFactor2"] = A / L**3
    out["ShapeFactor3"] = 4 * A / (np.pi * L**2)
    out["ShapeFactor4"] = 4 * A / (np.pi * L * l)
    return out


def load_image(path: str) -> np.ndarray:
    """Đọc ảnh an toàn với đường dẫn Unicode (tiếng Việt)."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Không đọc được ảnh: {path}")
    return img
