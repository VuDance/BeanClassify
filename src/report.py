"""Sinh báo cáo DOCX tiếng Việt từ kết quả phân tích."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import (
    WD_ALIGN_PARAGRAPH,
    WD_BREAK,
    WD_TAB_ALIGNMENT,
    WD_TAB_LEADER,
)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from . import config as C
from .utils import setup_console

# ---------------------------------------------------------------------------
# Định dạng số kiểu Việt Nam
# ---------------------------------------------------------------------------
def vi(x, nd: int = 2) -> str:
    s = f"{float(x):,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def vi_int(x) -> str:
    return f"{int(x):,}".replace(",", ".")


def pct(x, nd: int = 1) -> str:
    return f"{vi(100 * float(x), nd)}%"


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(C.TAB_DIR / name)


def load_inputs() -> dict:
    return {
        "clean": json.loads((C.DATA_DIR / "cleaning_log.json").read_text(encoding="utf-8")),
        "metrics": json.loads((C.MODEL_DIR / "metrics.json").read_text(encoding="utf-8")),
        "feat": json.loads((C.TAB_DIR / "feature_study_summary.json").read_text(encoding="utf-8")),
        "analysis": json.loads((C.TAB_DIR / "model_analysis_summary.json").read_text(encoding="utf-8")),
        "img": json.loads((C.TAB_DIR / "18_image_validation_metrics.json").read_text(encoding="utf-8")),
    }


# ---------------------------------------------------------------------------
# Tiện ích DOCX
# ---------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.doc = Document()
        self.fig_n = 0
        self.tab_n = 0
        self._setup()

    # -- thiết lập chung -----------------------------------------------------
    def _setup(self):
        doc = self.doc
        section = doc.sections[0]
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(2.0)

        style = doc.styles["Normal"]
        style.font.name = "Times New Roman"
        style.font.size = Pt(12)
        style.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        pf = style.paragraph_format
        pf.line_spacing = 1.28
        pf.space_after = Pt(6)
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        for lvl, size in [(1, 15), (2, 13), (3, 12)]:
            st = doc.styles[f"Heading {lvl}"]
            st.font.name = "Times New Roman"
            st.font.size = Pt(size)
            st.font.bold = True
            st.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
            st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
            st.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
            st.paragraph_format.space_after = Pt(6)
            st.paragraph_format.keep_with_next = True
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

        # header + footer
        header = section.header.paragraphs[0]
        header.text = "Báo cáo Phân loại đậu khô — Học máy"
        header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for run in header.runs:
            run.font.size = Pt(9)
            run.font.italic = True
            run.font.color.rgb = RGBColor(0x70, 0x70, 0x70)

        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._add_page_field(footer)

    def _add_page_field(self, paragraph):
        run = paragraph.add_run()
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = "PAGE"
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        run._r.append(fld_begin)
        run._r.append(instr)
        run._r.append(fld_end)
        run.font.size = Pt(9)

    # -- khối văn bản --------------------------------------------------------
    def h1(self, text: str):
        self.doc.add_heading(text, level=1)

    def h2(self, text: str):
        self.doc.add_heading(text, level=2)

    def h3(self, text: str):
        self.doc.add_heading(text, level=3)

    def p(self, text: str, bold: bool = False, italic: bool = False,
          size: int = 12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent: bool = True):
        para = self.doc.add_paragraph()
        para.alignment = align
        if first_indent:
            para.paragraph_format.first_line_indent = Cm(1.0)
        run = para.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.size = Pt(size)
        return para

    def bullets(self, items, style: str = "List Bullet"):
        for it in items:
            para = self.doc.add_paragraph(style=style)
            para.paragraph_format.space_after = Pt(3)
            para.paragraph_format.line_spacing = 1.2
            run = para.add_run(it)
            run.font.size = Pt(11.5)

    def note(self, text: str):
        para = self.doc.add_paragraph()
        para.paragraph_format.left_indent = Cm(0.6)
        para.paragraph_format.space_before = Pt(2)
        run = para.add_run(text)
        run.italic = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    def caption(self, text: str):
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(2)
        para.paragraph_format.space_after = Pt(10)
        run = para.add_run(text)
        run.italic = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

    # -- hình ---------------------------------------------------------------
    def figure(self, filename: str, caption: str, width_cm: float = 15.5):
        path = C.FIG_DIR / filename
        self.fig_n += 1
        if not path.exists():
            self.p(f"[Thiếu hình: {filename}]", italic=True)
            return
        width_cm = min(width_cm, 15.8)
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(6)
        para.paragraph_format.keep_with_next = True
        para.add_run().add_picture(str(path), width=Cm(width_cm))
        self.caption(f"Hình {self.fig_n}. {caption}")

    # -- bảng ---------------------------------------------------------------
    def _shade(self, cell, color: str):
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), color)
        cell._tc.get_or_add_tcPr().append(shd)

    def table(self, headers, rows, caption: str, widths=None, font_size: float = 8.5,
              header_color: str = "1F3864", align_center_cols=None, first_col_bold=False):
        self.tab_n += 1
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(8)
        cap.paragraph_format.space_after = Pt(3)
        cap.paragraph_format.keep_with_next = True
        run = cap.add_run(f"Bảng {self.tab_n}. {caption}")
        run.bold = True
        run.font.size = Pt(9.5)

        table = self.doc.add_table(rows=1, cols=len(headers))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = not bool(widths)
        hdr = table.rows[0].cells
        for i, h in enumerate(headers):
            hdr[i].text = ""
            para = hdr[i].paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = para.add_run(str(h))
            run.bold = True
            run.font.size = Pt(font_size)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            self._shade(hdr[i], header_color)

        align_center_cols = set(align_center_cols or [])
        for row in rows:
            cells = table.add_row().cells
            for i, val in enumerate(row):
                cells[i].text = ""
                para = cells[i].paragraphs[0]
                para.paragraph_format.space_after = Pt(0)
                para.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER if i in align_center_cols
                    else WD_ALIGN_PARAGRAPH.LEFT
                )
                run = para.add_run(str(val))
                run.font.size = Pt(font_size)
                if first_col_bold and i == 0:
                    run.bold = True
                if len(str(val)) > 60:
                    run.font.size = Pt(font_size - 0.7)

        if widths:
            total = sum(widths)
            scale = min(1.0, 15.8 / total)
            widths = [w * scale for w in widths]
            for i, w in enumerate(widths):
                for row in table.rows:
                    row.cells[i].width = Cm(w)
        # lặp lại dòng tiêu đề khi bảng sang trang
        trPr = table.rows[0]._tr.get_or_add_trPr()
        tbl_header = OxmlElement("w:tblHeader")
        tbl_header.set(qn("w:val"), "true")
        trPr.append(tbl_header)
        # tránh tách hàng
        for row in table.rows:
            trPr = row._tr.get_or_add_trPr()
            cant = OxmlElement("w:cantSplit")
            trPr.append(cant)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    # -- mục lục & trang -----------------------------------------------------
    def manual_toc(self, items):
        for title, page in items:
            para = self.doc.add_paragraph()
            para.paragraph_format.space_after = Pt(3)
            para.paragraph_format.tab_stops.add_tab_stop(
                Cm(15.5), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
            )
            run = para.add_run(title)
            run.font.size = Pt(11.5)
            if title[:1].isdigit() or title.startswith("Phụ lục"):
                run.bold = True
            run = para.add_run(f"\t{page}")
            run.font.size = Pt(11.5)

    def toc(self):
        para = self.doc.add_paragraph()
        run = para.add_run()
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = 'TOC \\o "1-2" \\h \\z \\u'
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        text = OxmlElement("w:t")
        text.text = "Nhấn chuột phải vào đây → Update Field để cập nhật mục lục."
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        for el in (fld_begin, instr, fld_sep, text, fld_end):
            run._r.append(el)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, path: Path):
        self.doc.save(str(path))


# ---------------------------------------------------------------------------
# Nội dung báo cáo
# ---------------------------------------------------------------------------
def build_report() -> Path:
    data = load_inputs()
    log = data["clean"]
    met = data["metrics"]
    feat = data["feat"]
    ana = data["analysis"]
    img = data["img"]
    models = met["models"]
    best = met["best_model"]

    class_counts = read_csv("01_class_counts.csv")
    anova = read_csv("05_anova_eta2.csv")
    taxo = read_csv("07_shape_taxonomy.csv")
    taxonomy_pct = read_csv("08_shape_taxonomy_pct.csv")
    per_class = read_csv("per_class_best.csv")
    importance = read_csv("11_feature_importance.csv")
    ablation = read_csv("12_group_ablation.csv")
    selection = read_csv("13_feature_selection.csv")
    err_pairs = read_csv("20_error_pairs.csv")
    err_class = read_csv("21_error_by_class.csv")
    conf_bins = read_csv("22_confidence_bins.csv")
    bal = read_csv("15_balanced_experiment.csv")
    bal_cv = read_csv("16_balance_cv.csv")
    improve = read_csv("improvements.csv")
    demo = read_csv("19_demo_predictions.csv")

    r = Report()

    # ------------------------------------------------------------------ BÌA
    for _ in range(2):
        r.doc.add_paragraph()
    p = r.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("BÁO CÁO BÀI TẬP NHÓM")
    run.bold = True
    run.font.size = Pt(18)
    p = r.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("PHÂN LOẠI VÀ NHẬN DIỆN\n7 LOẠI ĐẬU KHÔ\nBẰNG HỌC MÁY TRÊN ĐẶC TRƯNG HÌNH THÁI")
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)

    r.doc.add_paragraph()
    p = r.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Môn học: Học máy / Khai phá dữ liệu")
    run.font.size = Pt(13)
    run.italic = True

    for _ in range(4):
        r.doc.add_paragraph()
    info = [
        ("Nhóm thực hiện", "Nhóm 01"),
        ("Thành viên", "................................................"),
        ("Giảng viên hướng dẫn", "................................................"),
        ("Học kỳ / Năm học", "2026 – 2027"),
    ]
    table = r.doc.add_table(rows=0, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for k, v in info:
        cells = table.add_row().cells
        cells[0].text = k
        cells[1].text = v
        for cell in cells:
            for para in cell.paragraphs:
                para.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for run in para.runs:
                    run.font.size = Pt(12)
                    run.font.name = "Times New Roman"
        cells[0].paragraphs[0].runs[0].bold = True
    for _ in range(6):
        r.doc.add_paragraph()
    p = r.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Tập dữ liệu: UCI Dry Bean Dataset (Koklu & Ozkan, 2020)\n"
                    "13.611 hạt • 16 đặc trưng • 7 lớp")
    run.font.size = Pt(11)
    run.italic = True

    r.page_break()

    # ------------------------------------------------------------------ TÓM TẮT
    r.h1("Tóm tắt")
    r.p(
        "Báo cáo trình bày một quy trình học máy hoàn chỉnh để phân loại 7 giống đậu khô "
        "(Barbunya, Bombay, Cali, Dermason, Horoz, Seker, Sira) từ 16 đặc trưng hình thái "
        "được trích xuất bằng thị giác máy tính. Dữ liệu gồm 13.611 hạt; sau khi loại 68 bản ghi "
        "trùng hoàn toàn (toàn bộ thuộc lớp Horoz) còn 13.543 mẫu, được chia phân tầng 80/20 "
        "thành 10.834 mẫu huấn luyện và 2.709 mẫu kiểm thử."
    )
    r.p(
        "Phân tích khám phá cho thấy kích thước là nhóm đặc trưng có mức ảnh hưởng lớn nhất "
        "(ANOVA: Area η² = 0,928; chỉ 6 đặc trưng kích thước đã đạt macro-F1 "
        f"{vi(ablation.loc[ablation.Nhom_dac_trung == 'Kích thước (6)', 'CV_MacroF1'].iloc[0], 4)}), "
        "trong khi hình dạng quyết định ranh giới giữa các lớp có kích thước chồng lấp. "
        "Ba mô hình được huấn luyện và tinh chỉnh: Random Forest, SVM (RBF) và mạng nơ-ron MLP. "
        "Trên tập kiểm thử, SVM đạt độ chính xác "
        f"{pct(models['SVM']['accuracy'])} và macro-F1 {pct(models['SVM']['macro_f1'])}, "
        f"cao nhất trong ba mô hình; Random Forest đạt {pct(models['RandomForest']['accuracy'])}, "
        f"MLP đạt {pct(models['NeuralNetwork']['accuracy'])}. SVM được chọn làm mô hình cuối cùng."
    )
    r.p(
        f"Phân tích đặc trưng chỉ ra Perimeter, ConvexArea và nhóm hệ số hình dạng là các đặc trưng "
        f"quan trọng nhất; mô hình chỉ cần 5 đặc trưng đã đạt macro-F1 {pct(selection.loc[selection.k == 5, 'CV_MacroF1'].iloc[0])} "
        f"(CV), nhưng 16 đặc trưng vẫn cho kết quả tốt nhất. Phân tích sai số cho thấy 206/2.709 mẫu "
        f"bị phân loại nhầm, tập trung ở cặp Dermason ↔ Sira; các mẫu ngoại lệ có tỉ lệ lỗi "
        f"{pct(ana['outliers']['outlier_any']['err_outlier'])} so với {pct(ana['outliers']['outlier_any']['err_normal'])} ở mẫu thường. "
        "Thí nghiệm cân bằng dữ liệu cho thấy class_weight thu hẹp khoảng cách recall giữa các lớp "
        "mà không làm giảm macro-F1, trong khi undersampling làm giảm độ chính xác."
    )
    r.p(
        "Cuối cùng, báo cáo xây dựng hệ thống nhận diện ảnh đầu-cuối: phân đoạn hạt trên nền "
        "tương phản, trích xuất lại 16 đặc trưng bằng regionprops, hiệu chuẩn tỉ lệ và dự đoán bằng "
        f"SVM. Trên 210 ảnh mô phỏng, hệ thống phát hiện đúng 100% hạt, sai số diện tích {vi(img['mean_errors']['Area_err'] * 100)}%, "
        f"trục dài {vi(img['mean_errors']['Major_err'] * 100)}%, chu vi {vi(img['mean_errors']['Perimeter_err'] * 100)}%; "
        f"độ chính xác phân loại đạt {pct(img['accuracy'])} (hạn chế chủ yếu ở lớp Barbunya do ảnh mô phỏng "
        "chưa tái tạo được hình dạng thận đặc trưng). Hệ thống nhận ảnh tĩnh, không yêu cầu camera thời gian thực."
    )
    r.note("Từ khoá: phân loại đậu khô, hình thái hạt, SVM, Random Forest, MLP, chọn lọc đặc trưng, "
           "phân tích sai số, thị giác máy tính.")

    r.page_break()
    r.h1("Mục lục")
    r.manual_toc([
        ("Tóm tắt", 2),
        ("1. Giới thiệu", 4),
        ("2. Dữ liệu và làm sạch dữ liệu", 5),
        ("3. Phân tích khám phá dữ liệu", 7),
        ("4. Phân loại theo hình dạng và kích thước", 13),
        ("5. Mô hình học máy", 14),
        ("6. Đánh giá và lựa chọn đặc trưng", 17),
        ("7. Phân tích sai số", 21),
        ("8. Cân bằng dữ liệu huấn luyện và kiểm thử", 23),
        ("9. Hệ thống nhận diện tự động qua ảnh", 25),
        ("10. Tiềm năng ứng dụng trong nông nghiệp và chuỗi cung ứng", 28),
        ("11. Kết luận và hướng phát triển", 29),
        ("Phụ lục A. Cấu trúc dự án và cách chạy", 30),
        ("Phụ lục B. Công thức và kiểm chứng", 31),
        ("Tài liệu tham khảo", 31),
    ])
    r.page_break()

    # ------------------------------------------------------------------ 1
    r.h1("1. Giới thiệu")
    r.h2("1.1. Bối cảnh và lý do chọn đề tài")
    r.p(
        "Trong sản xuất và thương mại nông sản, việc phân loại hạt giống theo giống, kích thước và "
        "hình dạng là công đoạn quan trọng quyết định giá trị xuất khẩu, độ đồng đều của lô hàng và "
        "uy tín thương hiệu. Với đậu khô, các giống có ngoại hình tương tự nhau nhưng khác nhau về "
        "giá trị và mục đích sử dụng; phân loại thủ công dựa trên mắt người có năng suất thấp, phụ "
        "thuộc kinh nghiệm và dễ sai sót khi khối lượng lớn."
    )
    r.p(
        "Thị giác máy tính kết hợp học máy cho phép đo các đặc trưng hình học của từng hạt một cách "
        "khách quan, lặp lại được và có thể tự động hoá. Bộ dữ liệu UCI Dry Bean Dataset (Koklu & "
        "Ozkan, 2020) cung cấp 13.611 mẫu hạt thuộc 7 giống, mỗi mẫu gồm 16 đặc trưng kích thước và "
        "hình dạng — là môi trường phù hợp để nghiên cứu cả khía cạnh phân tích dữ liệu lẫn triển khai "
        "hệ thống nhận diện."
    )

    r.h2("1.2. Mục tiêu")
    r.bullets([
        "Xác định các đặc trưng hình dạng và kích thước có khả năng phân biệt 7 loại đậu.",
        "Huấn luyện, tinh chỉnh và so sánh ba mô hình Random Forest, SVM và mạng nơ-ron MLP; "
        "chọn một mô hình tốt nhất theo macro-F1.",
        "Đánh giá vai trò của từng nhóm đặc trưng, thực hiện chọn lọc đặc trưng và phân tích "
        "tương quan – đa cộng tuyến.",
        "Phân tích phân bố, ngoại lệ, sai số và đề xuất cải thiện mô hình.",
        "Xây dựng tập huấn luyện/kiểm thử cân bằng và đánh giá thiên vị giữa các lớp.",
        "Xây dựng hệ thống nhận diện ảnh đầu-cuối (ảnh tĩnh) và đánh giá tiềm năng ứng dụng "
        "trong nông nghiệp, chuỗi cung ứng.",
    ])

    r.h2("1.3. Phạm vi và đóng góp")
    r.p(
        "Nghiên cứu sử dụng dữ liệu đặc trưng đã trích xuất sẵn (không có ảnh thô trong bộ dữ liệu). "
        "Phần mô hình hoá được đánh giá trên tập kiểm thử giữ lại; phần ảnh được kiểm thử kỹ thuật "
        "trên ảnh mô phỏng dựng từ chính các đặc trưng hình thái và minh hoạ bằng ảnh tổng hợp. "
        "Đóng góp chính gồm: (i) quy trình làm sạch và kiểm tra tính nhất quán của 16 đặc trưng; "
        "(ii) so sánh công bằng ba họ mô hình với kiểm định chéo; (iii) phân tích định lượng "
        "vai trò kích thước – hình dạng; (iv) hệ thống ảnh có thể chạy ngay bằng một dòng lệnh."
    )

    # ------------------------------------------------------------------ 2
    r.h1("2. Dữ liệu và làm sạch dữ liệu")
    r.h2("2.1. Nguồn dữ liệu")
    r.p(
        "Bộ dữ liệu gồm 13.611 hạt đậu khô thuộc 7 giống, được chụp bằng camera độ phân giải cao "
        "và xử lý qua các bước phân đoạn, trích xuất đặc trưng. Mỗi mẫu có 16 đặc trưng số và 1 nhãn "
        "lớp. Dữ liệu không có giá trị khuyết. Bảng 1 tóm tắt quy mô sau làm sạch."
    )
    r.table(
        ["Thuộc tính", "Giá trị"],
        [
            ["Số mẫu ban đầu", vi_int(log["raw_rows"])],
            ["Số đặc trưng", "16"],
            ["Số lớp", "7"],
            ["Giá trị khuyết", vi_int(log["missing_values"])],
            ["Bản ghi trùng hoàn toàn (đã loại)", vi_int(log["duplicate_rows_removed"])],
            ["Số mẫu sau làm sạch", vi_int(log["rows_after_dedupe"])],
            ["Tỉ lệ mất cân bằng lớp", f"{vi(log['class_imbalance_ratio'])} : 1"],
            ["Tập huấn luyện / kiểm thử", f"{vi_int(log['split']['train_rows'])} / {vi_int(log['split']['test_rows'])}"],
            ["Tỉ lệ chia", "80% / 20%, phân tầng theo lớp"],
        ],
        "Tổng quan bộ dữ liệu sau làm sạch",
        widths=[8.5, 6.5], font_size=9.5, align_center_cols={1}, first_col_bold=True,
    )

    r.h2("2.2. Ý nghĩa các đặc trưng")
    r.p(
        "16 đặc trưng được chia thành ba nhóm: 6 đặc trưng kích thước, 6 đặc trưng hình dạng cơ bản "
        "và 4 hệ số hình dạng. Bảng 2 mô tả công thức và ý nghĩa; các công thức đã được kiểm chứng "
        "trên toàn bộ dữ liệu (mục 2.3)."
    )
    formulas = {
        "Area": "Số pixel trong vùng hạt",
        "Perimeter": "Chu vi biên hạt",
        "MajorAxisLength": "Trục dài của ellipse tương đương",
        "MinorAxisLength": "Trục ngắn của ellipse tương đương",
        "AspectRatio": "Major / Minor",
        "Eccentricity": "√(1 − (Minor/Major)²)",
        "ConvexArea": "Diện tích bao lồi nhỏ nhất chứa hạt",
        "EquivDiameter": "Đường kính hình tròn có cùng diện tích",
        "Extent": "Diện tích hạt / diện tích hộp bao",
        "Solidity": "Diện tích hạt / diện tích bao lồi",
        "Roundness": "4π·Area / Perimeter²",
        "Compactness": "EquivDiameter / Major",
        "ShapeFactor1": "Major / Area",
        "ShapeFactor2": "Area / Major³",
        "ShapeFactor3": "4·Area / (π·Major²)",
        "ShapeFactor4": "4·Area / (π·Major·Minor)",
    }
    groups = {f: ("Kích thước" if f in C.SIZE_FEATURES else
                  "Hình dạng" if f in C.SHAPE_FEATURES else "Hệ số hình dạng")
              for f in C.ALL_FEATURES}
    r.table(
        ["Đặc trưng", "Tên tiếng Việt", "Nhóm", "Công thức / ý nghĩa"],
        [[f, C.FEATURE_LABELS_VI[f], groups[f], formulas[f]] for f in C.ALL_FEATURES],
        "Từ điển 16 đặc trưng hình thái",
        widths=[3.4, 3.8, 2.8, 6.0], font_size=8.5, first_col_bold=True,
    )
    r.p(
        "Điểm quan trọng: chỉ có 6 phép đo độc lập (Area, Perimeter, MajorAxisLength, "
        "MinorAxisLength, ConvexArea, Extent); 10 đặc trưng còn lại là hàm suy dẫn từ chúng. "
        "Hệ quả là dữ liệu có đa cộng tuyến rất mạnh và phân tích độ quan trọng cần được diễn giải "
        "theo nhóm, không chỉ theo từng biến."
    )

    r.h2("2.3. Các bước làm sạch dữ liệu")
    r.p("Quy trình làm sạch được thực hiện tuần tự, có ghi log để tái lập:")
    r.bullets([
        "Đọc file ARFF gốc, giữ đúng 17 cột; chuẩn hoá tên cột (sửa lỗi chính tả AspectRation → "
        "AspectRatio, roundness → Roundness) và nhãn lớp (viết hoa, bỏ khoảng trắng).",
        "Kiểm tra giá trị khuyết: 0 giá trị trên toàn bộ 13.611 × 17 ô.",
        "Phát hiện và loại 68 bản ghi trùng hoàn toàn — tất cả đều thuộc lớp Horoz. Nếu giữ lại, "
        "các bản ghi này có thể xuất hiện đồng thời ở train và test, gây rò rỉ dữ liệu và thổi phồng "
        "độ chính xác.",
        "Kiểm tra 10 quy tắc hợp lệ (Area > 0, Perimeter > 0, Minor ≤ Major, ConvexArea ≥ Area, "
        "0 < Solidity, Extent, Roundness ≤ 1, 0 ≤ Eccentricity ≤ 1): 0 vi phạm.",
        "Tính lại 10 đặc trưng suy dẫn từ 6 phép đo gốc và so sánh với giá trị trong file: sai số "
        "tương đối lớn nhất 8,9×10⁻¹⁶, tức dữ liệu nhất quán tuyệt đối trong sai số số thực.",
        "Gắn cờ ngoại lệ theo quy tắc 1,5×IQR trong từng lớp (300 mẫu) và IsolationForest với "
        "contamination = 2% (271 mẫu). Các mẫu này được giữ lại vì là biến thiên sinh học thật, "
        "không phải lỗi đo; cờ được dùng cho phân tích sai số.",
        "Mã hoá nhãn bằng LabelEncoder, chia phân tầng 80/20 với random_state = 42; kiểm tra không "
        "có vector đặc trưng nào trùng giữa train và test (0 mẫu chồng lấp).",
    ])

    r.table(
        ["Bước kiểm tra", "Kết quả"],
        [
            ["Số dòng ban đầu", vi_int(log["raw_rows"])],
            ["Giá trị khuyết", vi_int(log["missing_values"])],
            ["Trùng hoàn toàn (Horoz)", vi_int(log["duplicate_rows_removed"])],
            ["Số dòng sau loại trùng", vi_int(log["rows_after_dedupe"])],
            ["Vi phạm quy tắc hợp lệ", vi_int(log["invalid_value_total"])],
            ["Sai số lớn nhất khi tính lại đặc trưng", "8,9×10⁻¹⁶"],
            ["Ngoại lệ theo IQR", vi_int(log["outliers"]["iqr_rows"])],
            ["Ngoại lệ theo IsolationForest", vi_int(log["outliers"]["iforest_rows"])],
            ["Ngoại lệ (một trong hai)", f"{vi_int(log['outliers']['any_rows'])} ({vi(log['outliers']['any_share_pct'])}%)"],
            ["Chồng lấp đặc trưng train–test", vi_int(log["split"]["train_test_feature_overlap"])],
        ],
        "Nhật ký làm sạch dữ liệu",
        widths=[8.5, 6.0], font_size=9.5, align_center_cols={1}, first_col_bold=True,
    )

    r.p(
        "Việc loại trùng làm lớp Horoz giảm từ 1.928 xuống 1.860 mẫu (−3,5%). Đây là điểm đáng lưu ý "
        "vì nếu chỉ nhìn số liệu gốc, lớp Horoz bị đánh giá cao hơn thực tế về số lượng. Sau làm sạch, "
        "tỉ lệ mất cân bằng giữa lớp lớn nhất (Dermason, 3.546) và nhỏ nhất (Bombay, 522) là 6,79 lần."
    )

    # ------------------------------------------------------------------ 3
    r.h1("3. Phân tích khám phá dữ liệu")
    r.h2("3.1. Phân bố lớp")
    r.figure("fig01_class_distribution.png", "Phân bố 7 lớp đậu sau khi loại bản ghi trùng", 14.5)
    r.p(
        "Dermason chiếm 26,2% và Sira 19,5%, trong khi Bombay chỉ chiếm 3,9%. Sự mất cân bằng này "
        "không chỉ ảnh hưởng đến độ chính xác tổng thể mà còn đến khả năng nhận diện lớp thiểu số; "
        "được xử lý ở mục 8."
    )

    r.h2("3.2. Phân tích kích thước")
    r.p(
        "Hình 2 cho thấy các lớp tách nhau rõ rệt theo kích thước. Bombay là lớp lớn nhất với diện "
        "tích trung bình 173.485 pixel, gấp khoảng 5,4 lần Dermason (32.119 pixel). Cali và Barbunya "
        "thuộc nhóm lớn; Seker, Sira, Dermason thuộc nhóm nhỏ. Chính vì vậy các đặc trưng kích thước "
        "có mức ảnh hưởng ANOVA rất cao (Bảng 5)."
    )
    r.figure("fig02_size_boxplots.png", "Phân bố 6 đặc trưng kích thước theo từng lớp", 16.5)
    r.figure("fig04_size_space.png", "Không gian kích thước: diện tích – chu vi và trục dài – trục ngắn", 15.5)
    r.p(
        "Trong không gian (Area, Perimeter) và (MajorAxisLength, MinorAxisLength), các lớp lớn như "
        "Bombay, Cali, Barbunya tạo thành cụm riêng; Dermason, Seker, Sira chồng lấp đáng kể. "
        "Điều này dự báo các nhầm lẫn chính sẽ nằm trong nhóm kích thước nhỏ."
    )

    r.h2("3.3. Phân tích hình dạng")
    r.figure("fig03_shape_boxplots.png", "Phân bố 6 đặc trưng hình dạng tiêu biểu theo từng lớp", 16.0)
    r.p(
        "Các đặc trưng hình dạng phân biệt tốt hơn ở một số cặp: Horoz có tỉ lệ trục rất cao "
        f"({vi(2.026, 3)}), Seker gần tròn ({vi(1.245, 3)}), Cali dài ({vi(1.734, 3)}). "
        "Tuy nhiên Solidity rất ít biến thiên (độ lệch chuẩn ~0,005), nên dù khác biệt giữa các lớp "
        "có ý nghĩa thống kê thì khả năng phân biệt thực tế vẫn hạn chế."
    )
    r.figure("fig05_shape_space.png", "Không gian hình dạng: tỉ lệ trục – độ tròn và Extent – Solidity", 15.5)

    r.h2("3.4. Phân loại hình dạng theo ngưỡng diễn giải được")
    r.p(
        "Để có cách nhìn trực quan, tỉ lệ trục được chia thành ba nhóm: Tròn (AspectRatio < 1,35), "
        "Oval (1,35–1,65) và Dài (> 1,65). Bảng 4 và Hình 6 cho thấy mỗi lớp có cơ cấu hình dạng "
        "đặc trưng: Seker chủ yếu Tròn (91%), Horoz gần như hoàn toàn Dài (98,9%), Cali 83,2% Dài; "
        "Dermason, Sira, Barbunya chủ yếu Oval; Bombay phân bố giữa Oval và Dài."
    )
    r.table(
        ["Lớp", "Tròn", "Oval", "Dài", "Tổng"],
        [[C.CLASS_VI[row["Class"]], vi_int(row["Tròn"]), vi_int(row["Oval"]), vi_int(row["Dài"]),
          vi_int(row["Tròn"] + row["Oval"] + row["Dài"])] for _, row in taxo.iterrows()],
        "Cơ cấu hình dạng (theo ngưỡng tỉ lệ trục) của từng lớp",
        widths=[3.5, 2.5, 2.5, 2.5, 2.5], font_size=9, align_center_cols={1, 2, 3, 4},
        first_col_bold=True,
    )
    r.figure("fig09_shape_taxonomy.png", "Ngưỡng phân loại hình dạng và cơ cấu hình dạng từng lớp", 15.5)
    r.p(
        "Cách phân nhóm này chỉ dùng một đặc trưng nên không đủ để phân loại chính xác, nhưng hữu ích "
        "cho giải thích với người vận hành. Một cây quyết định nông (mục 4.3) kết hợp nhiều đặc trưng "
        "hình dạng cho độ chính xác cao hơn nhiều."
    )

    r.h2("3.5. Tương quan và đa cộng tuyến")
    r.figure("fig06_correlation_heatmap.png", "Ma trận tương quan Pearson giữa 16 đặc trưng", 14.0)
    r.p(
        "Hình 7 cho thấy các khối tương quan gần 1: Area–ConvexArea (1,00), Perimeter–EquivDiameter "
        "(0,99), Trục ngắn–SF1 (−0,95), Compactness–SF3 (−0,98), AspectRatio–Eccentricity (0,92). "
        "Các đặc trưng kích thước gần như là một chiều thông tin; hình dạng cũng có các cặp gần "
        "trùng lặp. Phân tích thành phần chính cho thấy chỉ 4 thành phần giữ 95% phương sai và 7 "
        "thành phần giữ 99% (so với 16 chiều ban đầu)."
    )
    r.figure("fig07_pca_tsne.png", "PCA và t-SNE: cấu trúc cụm của 7 lớp", 17.0)
    r.p(
        "PCA 2 chiều giữ 81,9% phương sai. t-SNE tách Bombay thành cụm riêng rất rõ, Seker và Horoz "
        "cũng tương đối tách biệt; Dermason, Sira và Barbunya chồng lấp — phù hợp với các cặp nhầm "
        "lẫn quan sát ở mục 7."
    )

    r.h2("3.6. Đa dạng trong nội bộ lớp và ngoại lệ")
    r.figure("fig10_within_class_cv.png", "Hệ số biến thiên (CV %) trong nội bộ từng lớp", 14.0)
    r.p(
        "Sira là lớp đồng đều nhất (CV diện tích 10,2%), trong khi Barbunya và Dermason biến thiên "
        "mạnh hơn (14,7% và 14,6%). Độ đa dạng nội tại này đặt ra giới hạn tự nhiên cho độ chính xác: "
        "hai hạt cùng lớp có thể khác nhau về kích thước nhiều hơn hai hạt khác lớp ở vùng biên."
    )
    r.figure("fig08_outliers.png", "Ngoại lệ kích thước theo lớp và số lượng phát hiện", 15.5)
    r.p(
        "Có 300 mẫu bị gắn cờ theo IQR và 271 mẫu theo IsolationForest (555 mẫu nếu hợp nhất, 4,1%). "
        "Đáng chú ý, IsolationForest gắn cờ 50,8% số mẫu Bombay: Bombay là lớp hiếm và rất lớn nên bị "
        "coi là 'bất thường toàn cục', dù thực chất đó là một lớp hợp lệ. Vì vậy phân tích ngoại lệ "
        "theo lớp (IQR) có ý nghĩa hơn; các mẫu ngoại lệ theo IQR cũng chính là nhóm khó phân loại "
        "(mục 7.3)."
    )

    # ------------------------------------------------------------------ 4
    r.h1("4. Phân loại theo hình dạng và kích thước")
    r.h2("4.1. Đặc trưng hình dạng chính")
    r.p(
        "Các đặc trưng hình dạng cơ bản (AspectRatio, Eccentricity, Extent, Solidity, Roundness, "
        "Compactness) mô tả độ dài, độ tròn, độ đầy và độ lồi. Bốn hệ số hình dạng bổ sung các tỉ lệ "
        "phi tuyến giúp tách các lớp có cùng kích thước nhưng khác dạng. Bảng 5 xếp hạng mức ảnh "
        "hưởng đơn biến (ANOVA) của 16 đặc trưng."
    )
    top_anova = anova.head(8)
    r.table(
        ["Hạng", "Đặc trưng", "Nhóm", "F", "η²"],
        [[int(row.rank), C.FEATURE_LABELS_VI[row.Feature], row.Nhom,
          vi(row.F, 0), vi(row.eta2, 4)] for row in top_anova.itertuples()],
        "Mức ảnh hưởng đơn biến của các đặc trưng (ANOVA một chiều)",
        widths=[1.5, 5.0, 3.2, 3.0, 2.3], font_size=9, align_center_cols={0, 3, 4},
        first_col_bold=True,
    )
    r.p(
        "Area dẫn đầu với η² = 0,928, tiếp theo là ConvexArea, EquivDiameter, Perimeter. Điều này "
        "không có nghĩa chỉ cần một đặc trưng kích thước là đủ: các biến này tương quan gần 1 nên "
        "chúng chia sẻ cùng một thông tin. Câu hỏi đúng là nhóm nào đóng góp bao nhiêu, được trả lời "
        "bằng ablation ở mục 6.2."
    )

    r.h2("4.2. Vai trò của kích thước và hình dạng")
    r.p(
        "Kết quả ablation (Bảng 10, Hình 15) cho thấy: nhóm kích thước 6 đặc trưng đạt macro-F1 "
        f"{vi(ablation.loc[ablation.Nhom_dac_trung == 'Kích thước (6)', 'CV_MacroF1'].iloc[0], 4)}; "
        "nhóm hình dạng cơ bản chỉ đạt "
        f"{vi(ablation.loc[ablation.Nhom_dac_trung == 'Hình dạng cơ bản (6)', 'CV_MacroF1'].iloc[0], 4)}; "
        "nhưng nhóm hình dạng + hệ số hình dạng đạt "
        f"{vi(ablation.loc[ablation.Nhom_dac_trung == 'Hình dạng + hệ số (10)', 'CV_MacroF1'].iloc[0], 4)}, "
        "gần bằng toàn bộ 16 đặc trưng. Lý do là SF1 và SF2 chứa thông tin kích thước ở dạng nghịch đảo. "
        "Khi chỉ dùng 8 đặc trưng thực sự bất biến tỉ lệ, macro-F1 giảm còn "
        f"{vi(ablation.loc[ablation.Nhom_dac_trung == 'Bất biến tỉ lệ (8)', 'CV_MacroF1'].iloc[0], 4)}."
    )
    r.p(
        "Kết luận: kích thước là tín hiệu phân biệt mạnh nhất ở cấp từng đặc trưng, nhưng hình dạng "
        "mới là yếu tố quyết định ở vùng chồng lấp kích thước. Mô hình tốt nhất cần cả hai; nếu buộc "
        "phải chọn một nhóm, nhóm 10 đặc trưng hình dạng (gồm các hệ số mang thông tin kích thước) "
        "cho kết quả tương đương toàn bộ."
    )

    r.h2("4.3. Luật quyết định diễn giải được")
    r.p(
        "Một cây quyết định nông (depth = 4, 10 đặc trưng hình dạng) đạt 82,0% trên tập kiểm thử, "
        "thấp hơn SVM khoảng 10 điểm phần trăm nhưng dễ giải thích. Các luật tiêu biểu:"
    )
    r.bullets([
        "SF1 ≤ 0,00415 và Solidity ≤ 0,8607 → Bombay (nhóm hạt rất lớn, gần tròn).",
        "0,00415 < SF1 ≤ 0,00609 và Solidity ≤ 0,8607 → Cali.",
        "SF1 ≤ 0,00707, Solidity > 0,8607 và SF1 ≤ 0,00526 → Barbunya.",
        "SF1 ≤ 0,00707, Solidity > 0,8607 và SF1 > 0,00526 → Seker.",
        "SF1 > 0,00707, SF2 ≤ 0,00145 và Solidity ≤ 0,7339 → Horoz.",
        "SF1 > 0,00707, 0,00145 < SF2 ≤ 0,00178 và SF1 > 0,00748 → Dermason; các trường hợp "
        "còn lại nghiêng về Sira.",
    ])
    r.p(
        "Các luật cho thấy ranh giới quyết định có tính phi tuyến và tương tác giữa các đặc trưng — "
        "lý do các mô hình kernel và ensemble vượt trội cây đơn. Chúng cũng giải thích vì sao "
        "Dermason và Sira dễ nhầm: hai lớp nằm sát nhau trong vùng SF1 > 0,007 và SF2 thấp."
    )

    # ------------------------------------------------------------------ 5
    r.h1("5. Mô hình học máy")
    r.h2("5.1. Thiết lập thực nghiệm")
    r.p(
        "Dữ liệu được chia phân tầng 80/20. Với SVM và MLP, đặc trưng được chuẩn hoá bằng StandardScaler "
        "trong pipeline để tránh rò rỉ. Cả ba mô hình dùng class_weight = 'balanced' nhằm giảm thiên vị "
        "lớp đa số. Siêu tham số được tìm bằng GridSearchCV với 3 fold trên tập huấn luyện, tối ưu "
        "macro-F1; sau đó mô hình tốt nhất được đánh giá bằng kiểm định chéo 5 fold và trên tập kiểm thử "
        "giữ lại. Chỉ số chính là macro-F1 vì dữ liệu mất cân bằng; accuracy và balanced accuracy "
        "được báo cáo kèm."
    )
    r.table(
        ["Mô hình", "Không gian tìm kiếm", "Tham số tốt nhất", "CV macro-F1 (3 fold)"],
        [
            ["Random Forest", "max_depth ∈ {None, 24}; min_samples_leaf ∈ {1, 2}",
             "max_depth = None, min_samples_leaf = 1, max_features = sqrt",
             vi(met["tuning"]["RandomForest"]["best_cv_macro_f1"], 4)],
            ["SVM (RBF)", "C ∈ {1, 10, 100}; gamma ∈ {scale, 0,01, 0,05}",
             "C = 10, gamma = scale", vi(met["tuning"]["SVM"]["best_cv_macro_f1"], 4)],
            ["MLP", "hidden ∈ {(64, 32), (128, 64)}; alpha ∈ {1e-4, 1e-3}",
             "hidden = (128, 64), alpha = 0,001", vi(met["tuning"]["NeuralNetwork"]["best_cv_macro_f1"], 4)],
        ],
        "Tinh chỉnh siêu tham số",
        widths=[3.6, 6.2, 5.0, 3.0], font_size=8.8, align_center_cols={3}, first_col_bold=True,
    )

    r.h2("5.2. Kết quả trên tập kiểm thử")
    r.table(
        ["Mô hình", "Accuracy", "Macro-F1", "Weighted-F1", "Balanced acc.", "CV macro-F1", "Thời gian fit (s)", "Kích thước (MB)"],
        [[
            name.replace("NeuralNetwork", "MLP").replace("RandomForest", "Random Forest"),
            vi(models[name]["accuracy"], 4), vi(models[name]["macro_f1"], 4),
            vi(models[name]["weighted_f1"], 4), vi(models[name]["balanced_accuracy"], 4),
            f"{vi(models[name]['cv_macro_f1_mean'], 4)} ± {vi(models[name]['cv_macro_f1_std'], 4)}",
            vi(models[name]["fit_seconds"], 1), vi(met["model_sizes_mb"][name], 2),
        ] for name in ["RandomForest", "SVM", "NeuralNetwork"]],
        "So sánh ba mô hình trên tập kiểm thử (2.709 mẫu)",
        widths=[2.8, 1.9, 1.9, 2.0, 2.1, 3.0, 2.0, 2.0], font_size=8.2,
        align_center_cols={1, 2, 3, 4, 5, 6, 7}, first_col_bold=True,
    )
    r.p(
        f"Baseline dự đoán lớp đa số chỉ đạt accuracy {pct(met['baseline_majority']['accuracy'])} và "
        f"macro-F1 {vi(met['baseline_majority']['macro_f1'], 3)}; cả ba mô hình đều vượt rất xa. "
        f"SVM có macro-F1 cao nhất trên tập kiểm thử ({pct(models['SVM']['macro_f1'])}), MLP thứ hai "
        f"({pct(models['NeuralNetwork']['macro_f1'])}), Random Forest thấp nhất "
        f"({pct(models['RandomForest']['macro_f1'])})."
    )
    r.figure("fig16_model_comparison.png", "So sánh độ chính xác và kiểm định chéo của ba mô hình", 15.5)
    r.figure("fig17_confusion_svm.png", "Ma trận nhầm lẫn của SVM (số mẫu và tỉ lệ theo hàng)", 14.5)

    r.h2("5.3. Lựa chọn mô hình tốt nhất")
    r.p(
        "SVM RBF (C = 10, gamma = 'scale') được chọn vì: (i) macro-F1 trên tập kiểm thử cao nhất; "
        "(ii) độ chính xác cân bằng cao nhất; (iii) mô hình nhỏ (0,27 MB, chỉ ~2.000 vector hỗ trợ), "
        "dự đoán nhanh (~0,11 ms/mẫu), phù hợp triển khai; (iv) xác suất dự đoán được hiệu chuẩn "
        "tốt (ECE = 0,010). MLP có CV trung bình cao hơn một chút nhưng kém ổn định hơn trên tập "
        "kiểm thử và khó diễn giải; Random Forest thấp hơn gần 0,5 điểm và nặng 11,3 MB."
    )
    r.note(
        "Cách chọn cuối cùng: SVM RBF + 16 đặc trưng + class_weight='balanced' + chia phân tầng 80/20 "
        "sau khi loại trùng. Đây là cấu hình được dùng cho hệ thống ảnh."
    )

    r.h2("5.4. Kết quả theo từng lớp")
    r.table(
        ["Lớp", "Precision", "Recall", "F1", "Số mẫu"],
        [[C.CLASS_VI[row.Class], vi(row.Precision, 4), vi(row.Recall, 4), vi(row.F1, 4), vi_int(row.Support)]
         for row in per_class.itertuples()],
        "Precision / Recall / F1 của SVM theo từng lớp",
        widths=[3.2, 3.0, 3.0, 3.0, 2.5], font_size=9, align_center_cols={1, 2, 3, 4},
        first_col_bold=True,
    )
    r.figure("fig18_per_class.png", "Precision, Recall và F1 theo lớp của SVM", 14.5)
    r.p(
        "Bombay đạt F1 tuyệt đối 1,00 nhờ kích thước khác biệt. Sira là lớp yếu nhất (F1 0,879, "
        "precision 0,867) vì chồng lấp với Dermason; Dermason có recall thấp (0,904) do một phần mẫu "
        "bị nhận nhầm thành Sira. Seker và Horoz đạt F1 trên 0,94."
    )

    # ------------------------------------------------------------------ 6
    r.h1("6. Đánh giá và lựa chọn đặc trưng")
    r.h2("6.1. Độ quan trọng của đặc trưng")
    r.p(
        "Bốn thước đo được dùng: permutation importance (giảm macro-F1 khi xáo trộn một đặc trưng trên "
        "tập kiểm thử), độ quan trọng giảm vẩn đục của Random Forest, mutual information và η² từ ANOVA. "
        "Mỗi thước đo có thiên lệch riêng; xếp hạng tổng hợp lấy trung bình hạng."
    )
    r.figure("fig11_feature_importance.png", "Bốn thước đo độ quan trọng của 16 đặc trưng", 16.0)
    imp_top = importance.head(10)
    r.table(
        ["Hạng TB", "Đặc trưng", "Nhóm", "Permutation (ΔF1)", "RF impurity", "MI", "η²"],
        [[vi(row.Rank_TB, 2), C.FEATURE_LABELS_VI[row.Feature], row.Nhom,
          vi(row.Permutation_mean, 4), vi(row.RF_impurity, 4), vi(row.MutualInfo, 3),
          vi(row.ANOVA_eta2, 3)] for row in imp_top.itertuples()],
        "Top 10 đặc trưng theo xếp hạng tổng hợp",
        widths=[1.7, 4.2, 3.0, 3.0, 2.5, 1.8, 1.8], font_size=8.8,
        align_center_cols={0, 3, 4, 5, 6}, first_col_bold=True,
    )
    r.p(
        "Perimeter đứng đầu bảng xếp hạng tổng hợp, tiếp theo là ConvexArea, MinorAxisLength và SF1. "
        "Permutation importance lại đánh giá cao Roundness (0,107), SF4 (0,097) và SF1 (0,053) — "
        "những đặc trưng hình dạng mà nếu xáo trộn sẽ phá vỡ quan hệ phi tuyến giữa kích thước và "
        "hình dạng. Sự khác biệt này là do đa cộng tuyến: khi nhiều biến cùng mang một thông tin, "
        "xáo trộn một biến có thể được các biến còn lại bù đắp, làm giảm điểm permutation của cả nhóm."
    )
    r.note(
        "Không nên kết luận 'chỉ cần Perimeter'. Các biến kích thước tương quan >0,99 nên thông tin "
        "bị chia sẻ; cần đánh giá theo nhóm (mục 6.2) và theo bộ đặc trưng tối giản (mục 6.3)."
    )

    r.h2("6.2. Ablation theo nhóm đặc trưng")
    r.table(
        ["Nhóm đặc trưng", "Số ĐT", "CV accuracy", "CV macro-F1", "Δ so với 16 ĐT"],
        [[row.Nhom_dac_trung, int(row.So_dac_trung), vi(row.CV_Accuracy, 4),
          f"{vi(row.CV_MacroF1, 4)} ± {vi(row.CV_MacroF1_std, 4)}", vi(row.Delta_vs_all, 4)]
         for row in ablation.itertuples()],
        "Ảnh hưởng của từng nhóm đặc trưng (SVM, 5-fold CV)",
        widths=[5.6, 1.8, 2.8, 3.6, 2.8], font_size=8.8, align_center_cols={1, 2, 3, 4},
        first_col_bold=True,
    )
    r.figure("fig12_group_ablation.png", "So sánh macro-F1 giữa các nhóm đặc trưng", 14.5)
    r.p(
        "Nhóm kích thước (6) đạt 0,9251; nhóm hình dạng cơ bản (6) chỉ 0,7420; nhóm hệ số hình dạng (4) "
        "đạt 0,9068; nhóm 10 đặc trưng hình dạng đạt 0,9413 — tương đương toàn bộ 16 đặc trưng. Nhóm "
        "6 phép đo độc lập đạt 0,9265. Như vậy thông tin hình dạng và kích thước bổ trợ cho nhau; "
        "bỏ hoàn toàn kích thước (chỉ giữ 8 đặc trưng bất biến tỉ lệ) làm mất gần 18 điểm macro-F1."
    )

    r.h2("6.3. Chọn lọc đặc trưng")
    r.p(
        "SelectKBest với f_classif được đặt bên trong pipeline và đánh giá bằng 3-fold CV, do đó việc "
        "chọn lọc được thực hiện lại trong từng fold (không rò rỉ). Hình 16 và Bảng 11 cho thấy độ "
        "chính xác tăng mạnh từ k = 4 lên k = 5 (vì 4 đặc trưng đầu đều là kích thước, thiếu hình dạng) "
        "và đạt đỉnh tại k = 16."
    )
    r.figure("fig13_feature_selection.png", "Đường cong chọn lọc đặc trưng theo số đặc trưng giữ lại", 14.5)
    sel_rows = selection[selection.k.isin([5, 6, 10, 13, 15, 16])]
    r.table(
        ["k", "CV macro-F1", "Test accuracy", "Đặc trưng được giữ"],
        [[int(row.k), vi(row.CV_MacroF1, 4), vi(row.Test_Accuracy, 4), row.Selected]
         for row in sel_rows.itertuples()],
        "Kết quả chọn lọc đặc trưng tại các giá trị k tiêu biểu",
        widths=[1.2, 2.6, 2.6, 9.5], font_size=7.8, align_center_cols={0, 1, 2},
    )
    r.p(
        "Mô hình tối giản với 5 đặc trưng (Area, Perimeter, MinorAxisLength, ConvexArea, "
        "EquivDiameter) đạt macro-F1 0,9208 — chỉ kém 2 điểm so với 16 đặc trưng, phù hợp nếu cần "
        "giảm chi phí đo. Tuy nhiên, trên tập kiểm thử mô hình 16 đặc trưng vẫn tốt hơn (0,9240 so "
        "với 0,9025). Bộ 15 đặc trưng (bỏ Extent) gần như tương đương 16 đặc trưng về CV "
        "(0,9407 so với 0,9413) nhưng giảm một phép đo; đây là lựa chọn 'tối giản thực dụng'."
    )

    # ------------------------------------------------------------------ 7
    r.h1("7. Phân tích sai số")
    r.h2("7.1. Tổng quan và các cặp nhầm lẫn")
    r.p(
        f"SVM phân loại sai 206/2.709 mẫu ({pct(1 - models['SVM']['accuracy'])}). Bảng 12 và Hình 17 "
        "cho thấy sai số tập trung vào cặp Dermason ↔ Sira: 53 mẫu Dermason bị đoán thành Sira "
        "(7,5% lớp) và 36 mẫu Sira bị đoán thành Dermason (6,8% lớp), chiếm 43% tổng số lỗi. "
        "Cặp Barbunya ↔ Cali đóng góp 25 lỗi; một số mẫu Dermason bị nhận thành Seker do kích thước "
        "nhỏ và hình dạng gần tròn."
    )
    r.table(
        ["Thực tế", "Dự đoán", "Số mẫu", "Tỉ lệ trong lớp thực tế"],
        [[C.CLASS_VI[row.true], C.CLASS_VI[row.pred], vi_int(row.count), pct(row.share_of_class)]
         for row in err_pairs.head(8).itertuples()],
        "Tám cặp nhầm lẫn phổ biến nhất của SVM",
        widths=[3.5, 3.5, 2.5, 4.5], font_size=9, align_center_cols={2, 3}, first_col_bold=True,
    )
    r.figure("fig19_error_analysis.png", "Các cặp nhầm lẫn phổ biến và tỉ lệ lỗi theo lớp", 15.5)
    r.table(
        ["Lớp", "Số mẫu", "Số lỗi", "Tỉ lệ lỗi"],
        [[C.CLASS_VI[row.Class], vi_int(row.Support), vi_int(row.Errors), pct(row.Error_rate)]
         for row in err_class.itertuples()],
        "Tỉ lệ lỗi theo từng lớp",
        widths=[4.0, 3.0, 3.0, 3.5], font_size=9, align_center_cols={1, 2, 3}, first_col_bold=True,
    )

    r.h2("7.2. Nguyên nhân")
    r.bullets([
        "Chồng lấp hình học: Dermason và Sira có cùng nhóm kích thước nhỏ, dạng oval và độ tròn gần "
        "nhau; Sira có xu hướng dài hơn một chút nhưng phân bố chồng lấp đáng kể.",
        "Thiếu thông tin màu sắc – vân bề mặt: bộ dữ liệu chỉ có hình thái; các giống khác màu nhưng "
        "cùng hình dạng sẽ không phân biệt được. Đây là giới hạn của dữ liệu, không phải của mô hình.",
        "Mẫu ngoại lệ và mẫu biên: các hạt có kích thước/hình dạng nằm ở vùng chuyển tiếp giữa hai lớp "
        "thường bị đoán sai; đây là những mẫu khó ngay cả với chuyên gia.",
        "Mất cân bằng lớp: dù đã dùng class_weight, lớp Sira (527 mẫu test) vẫn có recall thấp hơn "
        "các lớp lớn; lớp Bombay (104 mẫu) lại dễ vì đặc trưng quá khác biệt.",
        "Ảnh hưởng của phép đo: Perimeter và các đặc trưng suy dẫn nhạy với phân đoạn; sai số biên "
        "nhỏ có thể làm Roundness thay đổi đáng kể.",
    ])

    r.h2("7.3. Độ tin cậy và hiệu chuẩn")
    r.figure("fig20_confidence.png", "Đường cong hiệu chuẩn và phân bố độ tin cậy", 15.5)
    r.p(
        f"ECE = {vi(ana['ece'], 3)} cho thấy xác suất SVM khá đáng tin. Trong nhóm có độ tin cậy "
        "0,6–0,8, độ chính xác thực tế chỉ 62,6% (mô hình hơi tự tin); nhưng 80,2% số mẫu có độ tin "
        "cậy >0,9 và trong nhóm này độ chính xác đạt 98,2%. Vì vậy có thể dùng ngưỡng tin cậy để "
        "chuyển các mẫu không chắc chắn cho người kiểm tra lại — một cơ chế thực tế cho dây chuyền "
        "phân loại."
    )
    r.table(
        ["Khoảng tin cậy", "Số mẫu", "Độ chính xác", "Độ tin cậy TB"],
        [[row.Bin, vi_int(row.Count), pct(row.Accuracy), vi(row.Mean_confidence, 3)]
         for row in conf_bins.itertuples()],
        "Độ chính xác theo khoảng tin cậy của SVM",
        widths=[3.5, 2.5, 3.5, 4.0], font_size=9, align_center_cols={1, 2, 3}, first_col_bold=True,
    )

    r.h2("7.4. Ngoại lệ và lỗi")
    out = ana["outliers"]["outlier_any"]
    r.p(
        f"Mẫu bị gắn cờ ngoại lệ (IQR hoặc IsolationForest) có tỉ lệ lỗi {pct(out['err_outlier'])} "
        f"so với {pct(out['err_normal'])} ở mẫu thường (χ² = {vi(out['chi2'], 1)}, "
        f"p = {vi(out['p_value'], 1)}×10⁻¹⁷), tức ngoại lệ là dấu hiệu mạnh của mẫu khó. "
        "Tuy nhiên nếu chỉ dùng IsolationForest toàn cục, khác biệt không có ý nghĩa thống kê "
        f"(p = {vi(ana['outliers']['outlier_iforest']['p_value'], 2)}) vì Bombay — lớp hiếm nhưng rất "
        "dễ phân biệt — bị gắn cờ. Đây là bài học: phát hiện ngoại lệ phải đặt trong ngữ cảnh lớp."
    )

    r.h2("7.5. Đề xuất cải thiện và kết quả thử nghiệm")
    r.table(
        ["Phương án", "Accuracy", "Macro-F1", "Δ macro-F1"],
        [[row.Phuong_an, vi(row.accuracy, 4), vi(row.macro_f1, 4),
          ("+" if row.Delta_macroF1 > 0 else "") + vi(row.Delta_macroF1, 4)]
         for row in improve.itertuples()],
        "Thử nghiệm cải thiện mô hình",
        widths=[6.5, 3.2, 3.0, 3.0], font_size=9, align_center_cols={1, 2, 3}, first_col_bold=True,
    )
    r.p(
        "Soft-voting (RF + SVM + MLP) chỉ tăng 0,0008 macro-F1; thêm 4 đặc trưng tương tác tăng 0,0010. "
        "Mức cải thiện không đáng kể so với chi phí phức tạp, nên SVM giữ nguyên là lựa chọn cuối. "
        "Các hướng có tiềm năng hơn: (i) bổ sung đặc trưng màu sắc/vân bề mặt từ ảnh thô; (ii) thu thập "
        "thêm mẫu Sira/Dermason khó; (iii) bộ phân loại hai tầng chuyên biệt cho cặp Dermason–Sira; "
        "(iv) kiểm tra chủ động các mẫu có độ tin cậy 0,6–0,8; (v) hiệu chuẩn lại ảnh và phép đo "
        "Perimeter khi triển khai."
    )

    # ------------------------------------------------------------------ 8
    r.h1("8. Cân bằng dữ liệu huấn luyện và kiểm thử")
    r.h2("8.1. Vấn đề và chiến lược")
    r.p(
        "Tỉ lệ mất cân bằng 6,79:1 có thể khiến mô hình ưu tiên lớp đa số. Ba chiến lược được so sánh: "
        "(A) dùng toàn bộ dữ liệu, không hiệu chỉnh; (B) dùng toàn bộ dữ liệu với class_weight = "
        "'balanced'; (C) undersampling tập huấn luyện về 522 mẫu/lớp (3.654 mẫu). Tập kiểm thử tự nhiên "
        "giữ nguyên phân bố; thêm một tập kiểm thử cân bằng 104 mẫu/lớp (728 mẫu) để đo công bằng "
        "giữa các lớp."
    )
    r.h2("8.2. Kết quả")
    def strategy_name(name: str) -> str:
        return (
            name.replace("Đầy đủ – class_weight='balanced'", "Đầy đủ + class_weight")
            .replace("Đầy đủ – class_weight", "Đầy đủ + class_weight")
            .replace("Đầy đủ – không cân bằng", "Đầy đủ, không cân bằng")
            .replace("Undersampling – cân bằng", "Undersampling")
        )

    r.table(
        ["Chiến lược", "Test", "Accuracy", "Macro-F1", "Recall gap", "Recall Bombay"],
        [[strategy_name(row.Chien_luoc), row.Tap_kiem_thu, vi(row.Accuracy, 4),
          vi(row.Macro_F1, 4), vi(row.Recall_gap, 3), vi(row.Recall_BOMBAY, 3)]
         for row in bal[bal.Model == "SVM"].itertuples()],
        "So sánh ba chiến lược cân bằng với SVM",
        widths=[5.2, 2.6, 2.4, 2.4, 2.3, 2.5], font_size=8.6,
        align_center_cols={1, 2, 3, 4, 5}, first_col_bold=True,
    )
    r.figure("fig14_balanced_experiment.png", "Recall từng lớp và macro-F1 theo chiến lược cân bằng", 15.5)
    r.table(
        ["Chiến lược", "CV macro-F1 (5 fold)", "Độ lệch chuẩn"],
        [[strategy_name(row.Chien_luoc), vi(row.CV_MacroF1, 4), vi(row.CV_MacroF1_std, 4)]
         for row in bal_cv.itertuples()],
        "Kiểm định chéo 5 fold cho ba chiến lược (SVM)",
        widths=[7.0, 5.0, 3.5], font_size=9, align_center_cols={1, 2}, first_col_bold=True,
    )
    r.p(
        "Kết quả: macro-F1 gần như không đổi giữa (A) và (B) trên test tự nhiên (0,9347), nhưng "
        "class_weight thu hẹp khoảng cách recall giữa lớp tốt nhất và kém nhất từ 12,9 xuống 10,8 điểm "
        "phần trăm, chủ yếu nhờ tăng recall Sira từ 87,1% lên 89,2% (đổi lại Dermason giảm từ 92,4% "
        "xuống 90,4%). Undersampling làm macro-F1 giảm còn 0,9316 và CV còn 0,9366 — mất thông tin do "
        "vứt bỏ 2/3 dữ liệu."
    )
    r.p(
        "Vì vậy lựa chọn cuối là (B): giữ toàn bộ dữ liệu, dùng class_weight và chia phân tầng. Cách này "
        "vừa giảm thiên vị vừa tận dụng dữ liệu, phù hợp khi lớp thiểu số (Bombay) lại dễ phân biệt và "
        "không cần tăng cường mạnh. Tập kiểm thử cân bằng cho thấy thứ hạng mô hình không đổi, xác nhận "
        "kết luận không phụ thuộc phân bố test."
    )

    # ------------------------------------------------------------------ 9
    r.h1("9. Hệ thống nhận diện tự động qua ảnh")
    r.h2("9.1. Kiến trúc")
    r.p(
        "Hệ thống nhận ảnh tĩnh (JPG/PNG) và trả về nhãn lớp, xác suất, mặt nạ phân đoạn và ảnh chú "
        "thích; không yêu cầu camera thời gian thực. Luồng xử lý gồm 5 bước (Hình 20): phân đoạn hạt, "
        "đo vùng, hiệu chuẩn tỉ lệ, dự đoán bằng SVM, hậu xử lý và lưu kết quả."
    )
    r.figure("fig23_pipeline.png", "Kiến trúc hệ thống nhận diện ảnh đầu-cuối", 15.5)

    r.h2("9.2. Phân đoạn và trích xuất đặc trưng")
    r.p(
        "Nền được ước lượng bằng trung vị màu Lab của viền ảnh; khoảng cách màu giữa từng pixel và nền "
        "được chuẩn hoá và tách bằng Otsu, sau đó morphology mở/đóng để loại nhiễu. Các contour ngoài "
        "có diện tích hợp lệ được giữ lại, mỗi contour tạo một mặt nạ và được đo bằng "
        "skimage.measure.regionprops. Với mỗi vùng, 16 đặc trưng được tính theo đúng công thức của bộ "
        "dữ liệu (Bảng 2). Chu vi dùng ước lượng Crofton nhân hệ số hiệu chuẩn 1,025 để khớp quy ước "
        "đo của dữ liệu gốc; hệ số này được xác định bằng so sánh chu vi ellipse lý thuyết với chu vi "
        "trung bình từng lớp trong dữ liệu."
    )
    r.p(
        "Hệ thống xử lý được nhiều hạt trong cùng ảnh: mỗi hạt được dự đoán độc lập và đánh số. Ảnh "
        "chú thích và file CSV/JSON được lưu tự động. Nếu ảnh có vật tham chiếu (ví dụ đồng xu 25 mm), "
        "người dùng truyền --ref-mm và --ref-px để tính pixel/mm; khi đó hệ thống quy đổi kích thước "
        "về thang của bộ dữ liệu (giả định 26 pixel/mm) và dùng mô hình 16 đặc trưng."
    )

    r.h2("9.3. Hiệu chuẩn tỉ lệ")
    r.p(
        "Kích thước tuyệt đối phụ thuộc khoảng cách camera. Nếu không biết pixel/mm, hệ thống chỉ dùng "
        "8 đặc trưng bất biến tỉ lệ; mô hình tương ứng đạt 77,52% trên tập kiểm thử — thấp hơn đáng kể "
        "so với 92,40% khi có hiệu chuẩn. Vì vậy khuyến nghị chụp ảnh với vật tham chiếu hoặc cố định "
        "khoảng cách và hiệu chuẩn một lần. Giả định 26 pixel/mm của bộ dữ liệu tương ứng hạt đậu dài "
        "10–25 mm; sai số ±10% về tỉ lệ chỉ làm lệch nhẹ ranh giới kích thước, nhưng cần hiệu chuẩn "
        "lại khi đổi thiết bị."
    )

    r.h2("9.4. Kiểm thử trên ảnh mô phỏng")
    r.p(
        "Do bộ dữ liệu không kèm ảnh thô, 210 ảnh mô phỏng (30 ảnh/lớp) được dựng từ đặc trưng của các "
        "mẫu kiểm thử, có xoay ngẫu nhiên, biến dạng biên, vân và bóng đổ. Bảng 18 tóm tắt sai số đo "
        "và độ chính xác; Hình 21 là ma trận nhầm lẫn."
    )
    r.table(
        ["Chỉ số", "Giá trị"],
        [
            ["Số ảnh", vi_int(img["n_images"])],
            ["Phát hiện đúng hạt", pct(img["detection_rate"])],
            ["Sai số diện tích", pct(img["mean_errors"]["Area_err"])],
            ["Sai số trục dài", pct(img["mean_errors"]["Major_err"])],
            ["Sai số trục ngắn", pct(img["mean_errors"]["Minor_err"])],
            ["Sai số chu vi", pct(img["mean_errors"]["Perimeter_err"])],
            ["Sai số Extent", pct(img["mean_errors"]["Extent_err"])],
            ["Sai số Solidity", pct(img["mean_errors"]["Solidity_err"])],
            ["Sai số Roundness", pct(img["mean_errors"]["Roundness_err"])],
            ["Accuracy phân loại", pct(img["accuracy"])],
            ["Macro-F1 phân loại", vi(img["macro_f1"], 3)],
        ],
        "Kiểm thử hệ thống ảnh trên 210 ảnh mô phỏng",
        widths=[8.5, 5.0], font_size=9, align_center_cols={1}, first_col_bold=True,
    )
    r.figure("fig15_image_validation.png", "Sai số trích xuất và ma trận nhầm lẫn trên ảnh mô phỏng", 16.0)
    r.p(
        "Sai số kích thước rất thấp (diện tích 0,95%, trục 0,4–0,5%, chu vi 1,67%). Extent sai 6,27% "
        "vì hộp bao phụ thuộc góc xoay và biến dạng biên; Roundness sai 3,04% do nhạy với chu vi. "
        "Độ chính xác phân loại 80,48% thấp hơn mô hình bảng chủ yếu vì lớp Barbunya: chỉ 8/30 ảnh "
        "Barbunya được nhận đúng, phần lớn bị đoán thành Cali. Nguyên nhân là ảnh mô phỏng dùng biến "
        "dạng sin và một vết lõm nhỏ, chưa tái tạo được hình dạng thận đặc trưng của Barbunya "
        "(Roundness thực 0,80 so với 0,88 của ảnh mô phỏng). Đây là giới hạn của bộ sinh ảnh, không "
        "phải của mô hình; trên dữ liệu thật, Barbunya đạt F1 0,915."
    )
    r.note(
        "Kết quả trên ảnh mô phỏng chỉ mang tính kiểm tra kỹ thuật (phát hiện, đo đạc, luồng xử lý). "
        "Để đánh giá triển khai cần bộ ảnh thật có nhãn, chụp trong điều kiện chiếu sáng và nền thực tế."
    )

    r.h2("9.5. Minh hoạ và cách sử dụng")
    r.figure("fig22_image_demo.png", "Ví dụ: ảnh đầu vào → mặt nạ phân đoạn → kết quả nhận diện", 16.0)
    r.table(
        ["Lớp", "Dự đoán", "Độ tin cậy", "Top-2"],
        [[C.CLASS_VI[row.Class], C.CLASS_VI[row.pred], pct(row.confidence), row.top2]
         for row in demo.itertuples()],
        "Kết quả trên 7 ảnh minh hoạ (mỗi lớp một ảnh)",
        widths=[3.5, 3.5, 3.0, 3.5], font_size=9, align_center_cols={1, 2}, first_col_bold=True,
    )
    r.p("Chạy nhận diện một ảnh:")
    r.p("python -m src.predict_image duong_dan_anh.jpg --px-per-mm 26", italic=True,
        first_indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)
    r.p("Hoặc dùng vật tham chiếu (đồng xu 25 mm, đường kính 250 pixel trong ảnh):", first_indent=False,
        align=WD_ALIGN_PARAGRAPH.LEFT)
    r.p("python -m src.predict_image anh1.jpg anh2.jpg --ref-mm 25 --ref-px 250", italic=True,
        first_indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)
    r.p(
        "Kết quả được lưu vào reports/predictions/ gồm ảnh chú thích, mặt nạ và predictions.csv. "
        "Nếu bỏ qua hiệu chuẩn, chương trình in cảnh báo và dùng mô hình 8 đặc trưng bất biến tỉ lệ."
    )

    r.h2("9.6. Ứng dụng trong sản xuất và kiểm soát chất lượng")
    r.p(
        "Với ảnh tĩnh, hệ thống phù hợp cho kiểm tra lô hàng, kiểm định mẫu, phân loại tại bàn hoặc "
        "tích hợp vào dây chuyền có camera cố định chụp từng khay hạt. Thông lượng phụ thuộc vào phân "
        "đoạn ảnh (vài chục ms/hạt trên CPU) và có thể tăng bằng xử lý song song hoặc GPU. So với phân "
        "loại thủ công, hệ thống cho kết quả nhất quán, có log, truy xuất được và không mệt mỏi; "
        "độ chính xác 92,4% trên đặc trưng chuẩn là mức đủ tốt cho sàng lọc sơ bộ, kết hợp kiểm tra "
        "người ở các mẫu có độ tin cậy thấp."
    )
    r.p(
        "Điều kiện triển khai: nền tương phản, chiếu sáng khuếch tán, khoảng cách camera cố định, "
        "hiệu chuẩn pixel/mm, làm sạch bụi trên kính và ống kính. Các lớp trắng như Bombay cần nền "
        "màu tối để phân đoạn ổn định. Nên xây dựng bộ ảnh thật cho từng giống, từng mùa vụ và "
        "tái huấn luyện định kỳ để chống lệch phân bố."
    )

    # ------------------------------------------------------------------ 10
    r.h1("10. Tiềm năng ứng dụng trong nông nghiệp và chuỗi cung ứng")
    r.h2("10.1. Giá trị trong sản xuất và phân loại")
    r.bullets([
        "Đồng đều lô hàng: tự động loại hạt khác giống, hạt lép, hạt vỡ; tăng tỉ lệ hàng đạt chuẩn "
        "xuất khẩu và giảm khiếu nại.",
        "Tăng năng suất: một camera có thể kiểm tra hàng nghìn hạt/phút; giảm lao động chân tay và "
        "sai sót do mỏi mắt.",
        "Truy xuất nguồn gốc: lưu nhãn, xác suất, thời điểm và hình ảnh cho từng lô; hỗ trợ chứng nhận "
        "chất lượng và truy vết khi có sự cố.",
        "Kiểm soát giống: phát hiện lẫn giống trong lô giống/cấp hạt, bảo vệ giá trị thương mại.",
    ])
    r.h2("10.2. Tác động đến chuỗi cung ứng")
    r.p(
        "Phân loại tự động giúp chuẩn hoá chất lượng ngay tại điểm thu mua, giảm chi phí phân loại lại "
        "ở khâu sau và rút ngắn thời gian lưu kho. Dữ liệu phân loại theo lô tạo nền tảng cho định giá "
        "theo chất lượng, dự báo sản lượng và lập kế hoạch bán hàng. Về dài hạn, hệ thống có thể kết nối "
        "với ERP/MES để tự động ghi nhận lô, in nhãn và truy xuất khi cần."
    )
    r.p(
        "Chi phí triển khai gồm camera công nghiệp, hệ chiếu sáng, máy tính/edge device và công sức "
        "xây dựng bộ dữ liệu ảnh thật. Với quy mô vừa, một trạm kiểm tra ảnh tĩnh có thể hoàn vốn "
        "trong một vài vụ nếu giảm được tỉ lệ hàng loại và nhân công. Rủi ro chính là lệch phân bố "
        "giống/theo mùa, bụi bẩn và thay đổi ánh sáng — cần quy trình bảo trì và tái huấn luyện."
    )
    r.h2("10.3. Lộ trình triển khai đề xuất")
    r.bullets([
        "Giai đoạn 1: kiểm tra ảnh tĩnh tại phòng thí nghiệm, thu ảnh thật cho 7 giống, đánh giá lại "
        "độ chính xác và sai số phân đoạn.",
        "Giai đoạn 2: tích hợp camera cố định + chiếu sáng, chạy song song với phân loại thủ công để "
        "đối chiếu; thiết lập ngưỡng tin cậy và quy trình xử lý mẫu nghi ngờ.",
        "Giai đoạn 3: triển khai trên dây chuyền, kết nối dữ liệu với hệ thống quản lý, giám sát drift "
        "và tái huấn luyện định kỳ.",
    ])

    # ------------------------------------------------------------------ 11
    r.h1("11. Kết luận và hướng phát triển")
    r.h2("11.1. Kết luận")
    r.bullets([
        "Dữ liệu sạch, nhất quán: 0 giá trị khuyết, 0 vi phạm hợp lệ, 68 bản ghi trùng (toàn bộ Horoz) "
        "đã loại; 13.543 mẫu còn lại, chia phân tầng 80/20, không chồng lấp train–test.",
        "Kích thước là tín hiệu mạnh nhất ở cấp đặc trưng (Area η² = 0,928); hình dạng quyết định "
        "vùng chồng lấp. Mô hình cần cả hai: 16 đặc trưng đạt macro-F1 0,9413 (CV), chỉ 8 đặc trưng "
        "bất biến tỉ lệ giảm còn 0,7634.",
        "SVM RBF là mô hình tốt nhất: accuracy 92,40%, macro-F1 93,47%, balanced accuracy 93,58%, "
        "ECE 0,010; nhỏ và nhanh, phù hợp triển khai.",
        "Sai số tập trung ở Dermason ↔ Sira (43% tổng lỗi) do chồng lấp hình thái; ngoại lệ theo lớp "
        "có tỉ lệ lỗi 29,1% so với 6,7%.",
        "Cân bằng bằng class_weight giảm khoảng cách recall từ 12,9 xuống 10,8 điểm mà không mất "
        "macro-F1; undersampling không cần thiết.",
        "Hệ thống ảnh hoạt động đầu-cuối: phát hiện 100%, sai số kích thước <2%, phân loại 80,5% "
        "trên ảnh mô phỏng; cần ảnh thật để đánh giá triển khai.",
    ])
    r.h2("11.2. Hướng phát triển")
    r.bullets([
        "Thu thập ảnh thật cho 7 giống trong điều kiện sản xuất, xây dựng pipeline huấn luyện lại "
        "trên đặc trưng trích xuất từ ảnh thật.",
        "Bổ sung đặc trưng màu sắc (Lab/HSV), vân bề mặt (LBP, GLCM) và hình dạng sâu (CNN) để tách "
        "Dermason–Sira và Barbunya–Cali.",
        "Nghiên cứu bộ phân loại hai tầng: tầng 1 phân nhóm kích thước/hình dạng, tầng 2 chuyên biệt "
        "cho các cặp dễ nhầm.",
        "Đánh giá độ bất định (conformal prediction), phát hiện mẫu ngoài phân bố và cơ chế từ chối "
        "dự đoán khi độ tin cậy thấp.",
        "Tối ưu triển khai edge (ONNX/TensorRT), đo thông lượng thực tế và tích hợp với hệ thống "
        "quản lý chất lượng.",
    ])

    # ------------------------------------------------------------------ PHỤ LỤC
    r.page_break()
    r.h1("Phụ lục A. Cấu trúc dự án và cách chạy")
    r.h2("A.1. Cấu trúc thư mục")
    structure = [
        "BTNhom/",
        "├── DryBeanDataset/            # Dữ liệu gốc (ARFF, XLSX)",
        "├── src/                       # Mã nguồn",
        "│   ├── config.py              # Cấu hình, danh sách lớp, nhóm đặc trưng",
        "│   ├── data.py                # Đọc, làm sạch, chia tập, cân bằng",
        "│   ├── eda.py                 # Thống kê và biểu đồ khám phá",
        "│   ├── modeling.py            # Huấn luyện RF, SVM, MLP",
        "│   ├── balance.py             # Thí nghiệm cân bằng dữ liệu",
        "│   ├── feature_study.py       # Độ quan trọng, ablation, chọn lọc",
        "│   ├── model_analysis.py      # So sánh mô hình, sai số, cây quyết định",
        "│   ├── image_features.py      # Phân đoạn ảnh và trích xuất đặc trưng",
        "│   ├── predict_image.py       # CLI nhận diện ảnh",
        "│   ├── image_validation.py    # Kiểm thử trên ảnh mô phỏng",
        "│   ├── report_assets.py       # Sơ đồ pipeline",
        "│   └── report.py              # Sinh báo cáo DOCX",
        "├── data/processed/            # CSV đã làm sạch, train/test",
        "├── models/                    # Mô hình .joblib và metrics.json",
        "├── reports/figures/           # Biểu đồ",
        "├── reports/tables/            # Bảng kết quả",
        "├── reports/BaoCao_PhanLoaiDauKho.docx",
        "├── run_all.py                 # Chạy toàn bộ quy trình",
        "├── requirements.txt",
        "└── README.md",
    ]
    for line in structure:
        para = r.doc.add_paragraph()
        para.paragraph_format.space_after = Pt(0)
        para.paragraph_format.line_spacing = 1.0
        run = para.add_run(line)
        run.font.name = "Consolas"
        run.font.size = Pt(8.8)

    r.h2("A.2. Cài đặt và chạy")
    r.p("Yêu cầu Python 3.10+ (đã kiểm thử với Python 3.12). Trên Windows:", first_indent=False)
    for cmd in [
        "python -m venv .venv",
        ".venv\\Scripts\\activate",
        "pip install -r requirements.txt",
        "python run_all.py",
    ]:
        para = r.doc.add_paragraph()
        para.paragraph_format.left_indent = Cm(0.8)
        para.paragraph_format.space_after = Pt(2)
        run = para.add_run(cmd)
        run.font.name = "Consolas"
        run.font.size = Pt(9.5)
    r.p("Trên Linux/macOS dùng source .venv/bin/activate. Toàn bộ kết quả được ghi vào "
        "data/processed/, models/, reports/figures/, reports/tables/.", first_indent=False)
    r.p("Chạy riêng từng bước:", first_indent=False)
    for cmd in [
        "python -m src.data          # làm sạch + chia tập",
        "python -m src.eda           # thống kê + biểu đồ",
        "python -m src.modeling      # huấn luyện 3 mô hình",
        "python -m src.balance       # thí nghiệm cân bằng",
        "python -m src.feature_study # độ quan trọng + chọn lọc",
        "python -m src.model_analysis",
        "python -m src.image_validation",
        "python -m src.report",
    ]:
        para = r.doc.add_paragraph()
        para.paragraph_format.left_indent = Cm(0.8)
        para.paragraph_format.space_after = Pt(2)
        run = para.add_run(cmd)
        run.font.name = "Consolas"
        run.font.size = Pt(9.5)
    r.p("Nhận diện ảnh:", first_indent=False)
    for cmd in [
        "python -m src.predict_image anh.jpg --px-per-mm 26",
        "python -m src.predict_image anh1.jpg anh2.jpg --ref-mm 25 --ref-px 250",
    ]:
        para = r.doc.add_paragraph()
        para.paragraph_format.left_indent = Cm(0.8)
        para.paragraph_format.space_after = Pt(2)
        run = para.add_run(cmd)
        run.font.name = "Consolas"
        run.font.size = Pt(9.5)

    r.h2("A.3. Ghi chú kỹ thuật")
    r.bullets([
        "Bộ dữ liệu gốc dùng ARFF; chương trình đọc trực tiếp, không cần scipy.io.arff.",
        "Tên cột đã chuẩn hoá: AspectRatio, Roundness. Nhãn lớp viết hoa.",
        "Các mô hình được lưu bằng joblib; mô hình ảnh dùng best_model.joblib (16 ĐT) và "
        "model_shape.joblib (8 ĐT bất biến).",
        "Ảnh mô phỏng chỉ phục vụ kiểm tra kỹ thuật; không dùng để báo cáo độ chính xác thực tế.",
        "Khi chạy trên máy không có màn hình, matplotlib dùng backend Agg và thư mục .matplotlib "
        "trong dự án.",
    ])

    r.h1("Phụ lục B. Công thức và kiểm chứng")
    r.p(
        "Mười đặc trưng suy dẫn được kiểm chứng bằng cách tính lại từ 6 phép đo gốc trên toàn bộ "
        "13.543 mẫu. Sai số tương đối lớn nhất ≤ 8,9×10⁻¹⁶, xác nhận dữ liệu được tạo bởi đúng các "
        "công thức nêu ở Bảng 2. Điều này cũng giải thích vì sao 10/16 đặc trưng không mang thêm "
        "thông tin độc lập và vì sao phân tích độ quan trọng phải theo nhóm."
    )
    r.table(
        ["Đặc trưng", "Công thức", "Sai số tương đối lớn nhất"],
        [
            ["AspectRatio", "Major / Minor", "0"],
            ["Eccentricity", "√(1 − (Minor/Major)²)", "8,9×10⁻¹⁶"],
            ["Roundness", "4π·Area / Perimeter²", "0"],
            ["Compactness", "EquivDiameter / Major", "1,6×10⁻¹⁶"],
            ["Solidity", "Area / ConvexArea", "1,1×10⁻¹⁶"],
            ["EquivDiameter", "√(4·Area/π)", "2,7×10⁻¹⁶"],
            ["ShapeFactor1", "Major / Area", "2,1×10⁻¹⁶"],
            ["ShapeFactor2", "Area / Major³", "4,1×10⁻¹⁶"],
            ["ShapeFactor3", "4·Area / (π·Major²)", "2,2×10⁻¹⁶"],
            ["ShapeFactor4", "4·Area / (π·Major·Minor)", "3,4×10⁻¹⁶"],
        ],
        "Kiểm chứng các đặc trưng suy dẫn",
        widths=[4.0, 7.0, 4.5], font_size=9, align_center_cols={2}, first_col_bold=True,
    )

    r.h1("Tài liệu tham khảo")
    refs = [
        "Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer "
        "vision and machine learning techniques. Computers and Electronics in Agriculture, 174, 105507. "
        "https://doi.org/10.1016/j.compag.2020.105507",
        "UCI Machine Learning Repository. Dry Bean Dataset. "
        "https://archive.ics.uci.edu/dataset/602/dry+bean+dataset",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825–2830.",
        "van der Walt, S. et al. (2014). scikit-image: Image processing in Python. PeerJ, 2, e453.",
        "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
        "Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273–297.",
        "Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning. Springer.",
    ]
    for ref in refs:
        para = r.doc.add_paragraph()
        para.paragraph_format.left_indent = Cm(0.8)
        para.paragraph_format.first_line_indent = Cm(-0.8)
        para.paragraph_format.space_after = Pt(2)
        para.paragraph_format.line_spacing = 1.1
        run = para.add_run(ref)
        run.font.size = Pt(10)

    out = C.REPORT_DIR / "BaoCao_PhanLoaiDauKho.docx"
    r.save(out)
    return out


if __name__ == "__main__":
    setup_console()
    path = build_report()
    print(f"Đã tạo báo cáo: {path}")
