# Phân loại và nhận diện 7 loại đậu khô bằng học máy

Dự án bài tập nhóm: phân tích đặc trưng hình thái, huấn luyện và so sánh ba mô hình
(Random Forest, SVM, mạng nơ-ron MLP) trên bộ dữ liệu **UCI Dry Bean Dataset**, và xây dựng
hệ thống nhận diện loại đậu từ **ảnh tĩnh** (không yêu cầu camera thời gian thực).

## Kết quả chính

| Mô hình | Accuracy | Macro-F1 | Balanced accuracy | Ghi chú |
|---|---|---|---|---|
| Random Forest | 91,69% | 92,89% | 92,91% | 11,3 MB |
| **SVM (RBF)** | **92,40%** | **93,47%** | **93,58%** | **Được chọn** – 0,27 MB, ECE 0,010 |
| MLP (128–64) | 92,14% | 93,13% | 93,05% | 0,26 MB |

- Dữ liệu: 13.611 mẫu → loại 68 bản ghi trùng (toàn bộ lớp Horoz) → **13.543 mẫu**;
  chia phân tầng 80/20 (10.834 train / 2.709 test), không chồng lấp đặc trưng.
- Kích thước là tín hiệu mạnh nhất ở cấp đặc trưng (Area η² = 0,928); hình dạng quyết định
  vùng chồng lấp. Chỉ dùng 8 đặc trưng bất biến tỉ lệ làm macro-F1 giảm còn 76,34%.
- Sai số tập trung ở cặp **Dermason ↔ Sira** (43% tổng lỗi). Ngoại lệ theo lớp có tỉ lệ lỗi
  29,1% so với 6,7% ở mẫu thường.
- Hệ thống ảnh: phát hiện đúng 100% hạt trên 210 ảnh mô phỏng; sai số diện tích 0,95%,
  trục dài 0,44%, chu vi 1,67%; độ chính xác phân loại 80,5% (hạn chế chủ yếu ở Barbunya
  do ảnh mô phỏng chưa tái tạo được hình dạng thận).

## Cấu trúc

```
BTNhom/
├── DryBeanDataset/            # Dữ liệu gốc (ARFF, XLSX, mô tả)
├── src/
│   ├── config.py              # Cấu hình, danh sách lớp, nhóm đặc trưng
│   ├── data.py                # Đọc, làm sạch, chia tập, undersampling
│   ├── eda.py                 # Thống kê và biểu đồ khám phá
│   ├── modeling.py            # Huấn luyện RF / SVM / MLP + chọn mô hình
│   ├── balance.py             # Thí nghiệm cân bằng dữ liệu
│   ├── feature_study.py       # Độ quan trọng, ablation, chọn lọc đặc trưng
│   ├── model_analysis.py      # So sánh mô hình, sai số, hiệu chuẩn
│   ├── image_features.py      # Phân đoạn ảnh + trích xuất 16 đặc trưng
│   ├── predict_image.py       # CLI nhận diện ảnh
│   ├── image_validation.py    # Kiểm thử trên ảnh mô phỏng + ảnh minh hoạ
│   ├── report_assets.py       # Sơ đồ pipeline
│   ├── report.py              # Sinh báo cáo DOCX
│   └── utils.py               # Console UTF-8, cấu hình matplotlib
├── data/processed/            # CSV sạch, train/test, cleaning_log.json
├── models/                    # .joblib, metrics.json, model_meta.json
├── reports/
│   ├── figures/               # ~23 biểu đồ
│   ├── tables/                # Bảng kết quả CSV/JSON
│   ├── demo_images/           # Ảnh minh hoạ
│   ├── BaoCao_PhanLoaiDauKho.docx
│   └── BaoCao_PhanLoaiDauKho.pdf
├── run_all.py                 # Chạy toàn bộ quy trình
├── requirements.txt
└── README.md
```

## Cài đặt

Yêu cầu Python 3.10+ (đã kiểm thử với Python 3.12).

**Windows**
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux/macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy toàn bộ

```bash
python run_all.py
```

Thời gian khoảng 8–12 phút trên CPU (chủ yếu là tìm siêu tham số và kiểm định chéo).
Kết quả được ghi vào `data/processed/`, `models/`, `reports/figures/`, `reports/tables/`
và báo cáo `reports/BaoCao_PhanLoaiDauKho.docx`.

Chạy riêng từng bước:

```bash
python -m src.data            # làm sạch + chia tập
python -m src.eda             # thống kê + biểu đồ
python -m src.modeling        # huấn luyện 3 mô hình
python -m src.balance         # thí nghiệm cân bằng
python -m src.feature_study   # độ quan trọng + chọn lọc
python -m src.model_analysis  # so sánh, sai số, hiệu chuẩn
python -m src.image_validation
python -m src.report_assets
python -m src.report
```

> Lưu ý: `src/report.py` dùng số trang mục lục cố định theo bố cục hiện tại. Nếu sửa nội dung
> làm thay đổi số trang, cần cập nhật danh sách trong `r.manual_toc(...)`.

## Nhận diện ảnh

```bash
# Có hiệu chuẩn tỉ lệ (khuyến nghị)
python -m src.predict_image anh.jpg --px-per-mm 26

# Hoặc dùng vật tham chiếu: đồng xu 25 mm có đường kính 250 pixel trong ảnh
python -m src.predict_image anh.jpg --ref-mm 25 --ref-px 250

# Nhiều ảnh
python -m src.predict_image anh1.jpg anh2.jpg --out-dir reports/predictions
```

Kết quả gồm: nhãn lớp, độ tin cậy, top-3, mặt nạ phân đoạn, ảnh chú thích và
`predictions.csv` trong `reports/predictions/`.

### Hiệu chuẩn tỉ lệ

Kích thước tuyệt đối phụ thuộc khoảng cách camera. Nếu không truyền `--px-per-mm`,
chương trình chỉ dùng **8 đặc trưng bất biến tỉ lệ** (mô hình `model_shape.joblib`,
macro-F1 76,34%) và in cảnh báo. Khi có hiệu chuẩn, hệ thống quy đổi về thang của bộ dữ liệu
(giả định 26 pixel/mm) và dùng mô hình 16 đặc trưng (macro-F1 93,47%). Nên chụp ảnh với
đồng xu/ruler hoặc cố định khoảng cách và hiệu chuẩn một lần.

### Điều kiện chụp

- Nền tương phản với hạt (nền sáng cho hạt nâu, nền tối cho hạt trắng như Bombay).
- Chiếu sáng khuếch tán, tránh bóng đổ mạnh và ánh sáng vàng.
- Mỗi hạt tách biệt, không chồng lấn; ảnh càng lớn càng tốt (≥ 800 px mỗi chiều).
- Hệ thống xử lý được nhiều hạt trong một ảnh.

## Làm sạch dữ liệu (tóm tắt)

1. Đọc ARFF gốc (13.611 × 17), sửa tên cột `AspectRation` → `AspectRatio`,
   `roundness` → `Roundness`; chuẩn hoá nhãn lớp.
2. Kiểm tra khuyết: **0** giá trị.
3. Loại **68 bản ghi trùng hoàn toàn** — tất cả thuộc lớp Horoz (1.928 → 1.860 mẫu).
   Việc này tránh rò rỉ train/test.
4. Kiểm tra 10 quy tắc hợp lệ (Area > 0, Minor ≤ Major, 0 < Solidity ≤ 1, …): **0 vi phạm**.
5. Tính lại 10 đặc trưng suy dẫn: sai số tương đối lớn nhất **8,9×10⁻¹⁶** → dữ liệu nhất quán.
6. Gắn cờ ngoại lệ: 300 mẫu theo IQR trong lớp, 271 mẫu theo IsolationForest (2%).
   **Không xoá** vì là biến thiên sinh học thật; dùng cho phân tích sai số.
7. Chia phân tầng 80/20 (`random_state=42`); kiểm tra **0** vector đặc trưng trùng giữa
   train và test.

Chi tiết trong `data/processed/cleaning_log.json`.

## Chọn mô hình

SVM RBF (`C=10`, `gamma='scale'`, `class_weight='balanced'`) được chọn vì macro-F1 kiểm thử
cao nhất (93,47%), độ chính xác cân bằng cao nhất (93,58%), mô hình nhỏ (0,27 MB) và dự đoán
nhanh (~0,11 ms/mẫu). MLP có CV trung bình cao hơn một chút nhưng kém ổn định hơn trên tập
kiểm thử; Random Forest thấp hơn ~0,5 điểm và nặng 11,3 MB.

Cấu hình cuối: **16 đặc trưng + SVM RBF + class_weight='balanced' + chia phân tầng 80/20
sau khi loại trùng**. Soft-voting và đặc trưng tương tác chỉ tăng ~0,001 macro-F1, không
đáng đánh đổi độ phức tạp.

## Giới hạn

- Bộ dữ liệu không kèm ảnh thô; phần ảnh được kiểm thử trên ảnh mô phỏng dựng từ đặc trưng
  hình thái, **không thay thế** đánh giá trên ảnh thật. Cần thu ảnh thật cho 7 giống để
  đánh giá triển khai.
- Mô hình chỉ dùng hình thái, không dùng màu sắc/vân; các giống cùng hình dạng nhưng khác
  màu sẽ không phân biệt được.
- Hiệu chuẩn 26 pixel/mm là giả định của bộ dữ liệu gốc; khi đổi camera cần hiệu chuẩn lại.
- Ảnh Barbunya mô phỏng chưa tái tạo được hình dạng thận đặc trưng, nên độ chính xác ảnh
  mô phỏng của lớp này thấp (8/30); trên đặc trưng thật, Barbunya đạt F1 0,915.
