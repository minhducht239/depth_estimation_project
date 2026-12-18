"""Generate balanced HUST-branded Group 2 Progress Presentation (.pptx).

Produces `reports/tao_sinh_anh/slides/Bao_cao_Tien_do_Nhom_2_HUST.pptx` (17 main slides + 2 Backup
Q&A slides = 19 slides total) structured into 4 clear numbered sections:
  01. Tổng quan & Giải pháp (1.1 - 1.3)
  02. Dữ liệu & Đánh giá (2.1 - 2.3)
  03. Phân công (3.1)
  04. Kết quả thực nghiệm (4.1 - 4.7, balanced 2-1-1-1 across all 4 solutions)
  + Tài liệu tham khảo, Thank You, and Backup A1-A2.

Pure ML/CV/Deep Learning focus (zero MLOps jargon), with Presenter Notes
matching every single figure, table, and KPI box displayed on screen.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "reports" / "tao_sinh_anh" / "assets"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
MONITOR_DIR = PROJECT_ROOT / "monitoring" / "reports"
OUT_PPTX = PROJECT_ROOT / "reports" / "tao_sinh_anh" / "slides" / "Bao_cao_Tien_do_Nhom_2_HUST.pptx"

# Official HUST Color Palette
HUST_RED = RGBColor(0xB8, 0x1D, 0x24)
HUST_DARK_RED = RGBColor(0x8C, 0x12, 0x18)
HUST_GOLD = RGBColor(0xE8, 0xA8, 0x17)
SOFT_PINK = RGBColor(0xFC, 0xEE, 0xEF)
SOFT_GRAY = RGBColor(0xF5, 0xF6, 0xF8)
BORDER_GRAY = RGBColor(0xD8, 0xDC, 0xE2)
TEXT_DARK = RGBColor(0x1F, 0x29, 0x37)
TEXT_MUTED = RGBColor(0x4B, 0x55, 0x63)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN_BG = RGBColor(0xE6, 0xF4, 0xEA)
GREEN_TXT = RGBColor(0x13, 0x73, 0x33)
AMBER_BG = RGBColor(0xFE, 0xF7, 0xE0)
AMBER_TXT = RGBColor(0xB0, 0x60, 0x00)
BLUE_ACCENT = RGBColor(0x1A, 0x56, 0xDB)
TEAL_ACCENT = RGBColor(0x0E, 0x74, 0x90)
SLATE_HEADER = RGBColor(0x33, 0x41, 0x55)

FONT_NAME = "Segoe UI"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def set_notes(slide, text: str) -> None:
    """Attach Presenter Notes (Speaker Script) cleanly to a slide."""
    ntf = slide.notes_slide.notes_text_frame
    if ntf is not None:
        ntf.text = text.strip()


def set_cell_border(cell, color_hex: str = "D8DCE2", width_emu: str = "6350") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for existing in tc_pr.findall(qn(f"a:{edge}")):
            tc_pr.remove(existing)
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", width_emu)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solid_fill = OxmlElement("a:solidFill")
        srgb = OxmlElement("a:srgbClr")
        srgb.set("val", color_hex)
        solid_fill.append(srgb)
        ln.append(solid_fill)
        tc_pr.append(ln)


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    """Insert picture preserving exact aspect ratio, centered inside (left, top, max_w, max_h)."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if max_w / max_h > ratio:
        h = max_h
        w = h * ratio
    else:
        w = max_w
        h = w / ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    return slide.shapes.add_picture(
        str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h)
    )


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(1.0)
    else:
        shape.line.fill.background()
    if rounded and shape.adjustments:
        shape.adjustments[0] = 0.04
    return shape


def add_text_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: float = 13,
    bold: bool = False,
    color: RGBColor = TEXT_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    if text:
        for idx, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(2)
            run = p.add_run()
            run.text = line
            run.font.name = FONT_NAME
            run.font.size = Pt(font_size)
            run.font.bold = bold
            run.font.color.rgb = color
    return tf


def add_bullets(
    tf,
    items: list[tuple[str, str]],
    font_size: float = 12,
    space_after: float = 5,
    lead_color: RGBColor = HUST_RED,
    body_color: RGBColor = TEXT_DARK,
    bullet_char: str = "• ",
) -> None:
    """Populate text_frame with (bold_prefix, regular_text) bullet lines."""
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if bullet_char:
            r0 = p.add_run()
            r0.text = bullet_char
            r0.font.name = FONT_NAME
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = lead_color
        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = TEXT_DARK
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_NAME
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = body_color


def add_hust_chrome(
    prs: Presentation,
    title: str,
    page_label: str,
    section_tag: str = "",
    is_backup: bool = False,
    title_size: float = 19.5,
):
    """Create a blank content slide with official HUST crimson header, gold stripe, and footer."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = WHITE

    bar_color = SLATE_HEADER if is_backup else HUST_RED
    add_rect(slide, 0.0, 0.0, 13.333, 0.78, bar_color)
    add_rect(slide, 0.0, 0.80, 13.333, 0.055, HUST_GOLD)

    add_text_box(
        slide, 0.45, 0.16, 9.75, 0.50, text=title, font_size=title_size, bold=True, color=WHITE
    )
    if section_tag:
        add_text_box(
            slide,
            10.10,
            0.22,
            2.85,
            0.38,
            text=section_tag,
            font_size=10.2,
            bold=True,
            color=RGBColor(0xFD, 0xE6, 0x8A),
            align=PP_ALIGN.RIGHT,
        )

    logo_path = ASSETS_DIR / "p2_img1_Image12.png"
    if logo_path.exists():
        add_picture_fit(slide, logo_path, 0.35, 6.90, 2.30, 0.50)
    add_rect(slide, 2.80, 7.16, 9.65, 0.025, bar_color)
    add_text_box(
        slide,
        12.45,
        6.98,
        0.65,
        0.35,
        text=page_label,
        font_size=12,
        bold=True,
        color=bar_color,
        align=PP_ALIGN.RIGHT,
    )
    return slide


def add_styled_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: float = 10.5,
    header_size: float = 10.5,
    highlight_rows: set[int] | None = None,
    muted_rows: set[int] | None = None,
    col_aligns: list[PP_ALIGN] | None = None,
    header_color: RGBColor = HUST_RED,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = table_shape.table

    if col_widths is not None:
        for idx, w in enumerate(col_widths):
            table.columns[idx].width = Inches(w)

    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_color
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.05)
        cell.margin_bottom = Inches(0.05)
        set_cell_border(cell, "B81D24" if header_color == HUST_RED else "334155")
        tf = cell.text_frame
        tf.word_wrap = True
        for l_i, line in enumerate(h_text.split("\n")):
            p = tf.paragraphs[0] if l_i == 0 else tf.add_paragraph()
            p.alignment = col_aligns[c_idx] if col_aligns else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = line
            run.font.name = FONT_NAME
            run.font.size = Pt(header_size)
            run.font.bold = True
            run.font.color.rgb = WHITE

    highlight_rows = highlight_rows or set()
    muted_rows = muted_rows or set()
    for r_idx, row_vals in enumerate(rows):
        is_hl = r_idx in highlight_rows
        is_muted = r_idx in muted_rows
        if is_hl:
            bg_color = RGBColor(0xFD, 0xE2, 0xE4)
        elif is_muted:
            bg_color = SOFT_GRAY
        else:
            bg_color = SOFT_PINK if r_idx % 2 == 0 else WHITE
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_color
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            set_cell_border(cell, "E2C6C8" if header_color == HUST_RED else "CBD5E1")

            tf = cell.text_frame
            tf.word_wrap = True
            for l_i, line in enumerate(str(val).split("\n")):
                p = tf.paragraphs[0] if l_i == 0 else tf.add_paragraph()
                p.alignment = col_aligns[c_idx] if col_aligns else PP_ALIGN.LEFT
                p.space_after = Pt(1.5)
                run = p.add_run()
                run.text = line
                run.font.name = FONT_NAME
                run.font.size = Pt(font_size)
                run.font.bold = ((c_idx == 0) or is_hl) and not is_muted
                run.font.italic = is_muted
                if is_muted:
                    run.font.color.rgb = TEXT_MUTED
                elif is_hl and c_idx == 0:
                    run.font.color.rgb = HUST_DARK_RED
                else:
                    run.font.color.rgb = TEXT_DARK
    return table_shape


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[tuple[str, str]],
    accent_color: RGBColor = HUST_RED,
    bg_color: RGBColor = SOFT_GRAY,
    title_size: float = 12.5,
    body_size: float = 11.0,
    space_after: float = 5,
):
    add_rect(slide, left, top, width, height, bg_color, line_color=BORDER_GRAY, rounded=True)
    add_rect(slide, left, top, width, 0.08, accent_color)
    add_text_box(
        slide,
        left + 0.14,
        top + 0.13,
        width - 0.28,
        0.36,
        text=title,
        font_size=title_size,
        bold=True,
        color=accent_color,
    )
    tf = add_text_box(slide, left + 0.14, top + 0.50, width - 0.28, height - 0.58)
    add_bullets(tf, bullets, font_size=body_size, space_after=space_after, lead_color=accent_color)


def add_kpi_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    big_value: str,
    subtitle: str,
    accent_color: RGBColor = HUST_RED,
    bg_color: RGBColor = SOFT_PINK,
    value_size: float = 17,
):
    add_rect(slide, left, top, width, height, bg_color, line_color=accent_color, rounded=True)
    add_rect(slide, left, top, 0.10, height, accent_color)
    add_text_box(
        slide,
        left + 0.20,
        top + 0.08,
        width - 0.28,
        0.28,
        text=label,
        font_size=10.0,
        bold=True,
        color=accent_color,
    )
    add_text_box(
        slide,
        left + 0.20,
        top + 0.34,
        width - 0.28,
        0.44,
        text=big_value,
        font_size=value_size,
        bold=True,
        color=TEXT_DARK,
    )
    add_text_box(
        slide,
        left + 0.20,
        top + 0.78,
        width - 0.28,
        height - 0.84,
        text=subtitle,
        font_size=9.8,
        color=TEXT_MUTED,
    )


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # =========================================================================
    # SLIDE 1: TRANG BÌA (Official HUST Motif + Logo)
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = WHITE

    arc_path = ASSETS_DIR / "p2_img0_Image10.png"
    if arc_path.exists():
        add_picture_fit(s1, arc_path, 3.35, 0.0, 10.0, 7.5)
    logo_path = ASSETS_DIR / "p2_img1_Image12.png"
    if logo_path.exists():
        add_picture_fit(s1, logo_path, 0.55, 0.40, 4.3, 1.05)

    add_rect(s1, 0.60, 1.85, 3.55, 0.42, HUST_RED, rounded=True)
    add_text_box(
        s1,
        0.60,
        1.90,
        3.55,
        0.35,
        text="BÁO CÁO TIẾN ĐỘ BÀI TẬP LỚN",
        font_size=13,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s1,
        0.60,
        2.42,
        8.6,
        1.55,
        text="Ước lượng ảnh độ sâu từ ảnh màu RGB\nbằng mô hình tạo sinh",
        font_size=33,
        bold=True,
        color=HUST_RED,
    )
    add_rect(s1, 0.60, 4.02, 4.5, 0.06, HUST_GOLD)
    add_text_box(
        s1,
        0.60,
        4.25,
        6.5,
        0.38,
        text="NHÓM 2 — THÀNH VIÊN THỰC HIỆN",
        font_size=14,
        bold=True,
        color=HUST_DARK_RED,
    )
    members = [
        ("Hoàng Trần Minh Đức", "20250792E"),
        ("Phạm Đặng Mai Hương", "20251084E"),
        ("Nguyễn Đức Quang", "20250756E"),
        ("Phạm Đức Mạnh", "20225361"),
    ]
    for i, (name, mssv) in enumerate(members):
        y = 4.68 + i * 0.38
        add_text_box(
            s1, 0.65, y, 3.5, 0.34, text=f"•  {name}", font_size=14, bold=(i < 3), color=TEXT_DARK
        )
        add_text_box(s1, 4.15, y, 1.8, 0.34, text=mssv, font_size=14, bold=True, color=HUST_RED)

    add_text_box(
        s1,
        0.60,
        6.40,
        8.5,
        0.35,
        text="GitHub: https://github.com/minhducht239/depth_estimation_project",
        font_size=11,
        color=TEXT_MUTED,
    )
    set_notes(
        s1,
        "Em xin kính chào Thầy/Cô và các bạn. Hôm nay Nhóm 2 xin trình bày báo cáo tiến độ đề tài "
        "'Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh'. Bài trình bày gồm 4 phần mạch lạc: "
        "(1) Tổng quan bài toán & 4 giải pháp; (2) Dữ liệu, công cụ & chuẩn đánh giá; (3) Phân công công việc; "
        "và (4) Kết quả thực nghiệm của đầy đủ cả 4 giải pháp đến hiện tại.",
    )

    # =========================================================================
    # SLIDE 2: 1.1 ĐẶT VẤN ĐỀ & MỤC TIÊU ĐỀ TÀI
    # =========================================================================
    s2 = add_hust_chrome(prs, "1.1 Đặt vấn đề & Mục tiêu đề tài", "2", section_tag="01. TỔNG QUAN")
    add_card(
        s2,
        0.48,
        1.10,
        6.05,
        5.55,
        "1. BÀI TOÁN & HƯỚNG TIẾP CẬN TẠO SINH",
        [
            (
                "Bài toán: ",
                "Đầu vào 1 ảnh màu RGB 2D → Đầu ra bản đồ độ sâu dày đặc (khoảng cách camera tới từng pixel bề mặt).",
            ),
            (
                "Thách thức cốt lõi (Ill-posed): ",
                "Phép chiếu 3D → 2D làm mất chiều sâu Z và gây bất định thang đo (scale ambiguity — vật nhỏ ở gần giống vật lớn ở xa).",
            ),
            (
                "Gợi ý đơn mắt: ",
                "Mô hình phải học kích thước vật thể, phối cảnh đường thẳng, bóng đổ và quan hệ che khuất.",
            ),
            (
                "Hướng tiếp cận tạo sinh: ",
                "Coi RGB → Depth là bài toán sinh ảnh có điều kiện, tận dụng tri thức thị giác 3D từ các mô hình nền tảng lớn (Stable Diffusion).",
            ),
        ],
        accent_color=HUST_RED,
        bg_color=SOFT_PINK,
        title_size=13.2,
        body_size=11.8,
        space_after=10,
    )
    add_card(
        s2,
        6.80,
        1.10,
        6.05,
        5.55,
        "2. BỐN MỤC TIÊU CỐT LÕI CỦA NHÓM 2",
        [
            (
                "Mục tiêu 1 — Đa dạng cơ chế: ",
                "Triển khai 4 giải pháp tạo sinh (Pix2Pix, Marigold, DepthFM, Lotus) cùng Baseline hồi quy Depth Anything V2.",
            ),
            (
                "Mục tiêu 2 — Đánh giá công bằng: ",
                "Chấm điểm trên cùng bộ dữ liệu, cùng vùng cắt chuẩn (Eigen/Garg Crop) và cùng phép căn chỉnh Scale/Shift.",
            ),
            (
                "Mục tiêu 3 — Phân tích đánh đổi: ",
                "So sánh toàn diện độ chính xác, chất lượng biên, số bước lấy mẫu, tốc độ suy luận và VRAM.",
            ),
            (
                "Mục tiêu 4 — Ứng dụng thực tế: ",
                "Kiểm chứng trên ảnh tự chụp ngoài đời (real_photos/) và xây dựng Demo tái dựng 3D Point Cloud.",
            ),
        ],
        accent_color=BLUE_ACCENT,
        bg_color=SOFT_GRAY,
        title_size=13.2,
        body_size=11.8,
        space_after=10,
    )
    set_notes(
        s2,
        "Phần 1 — Tổng quan: nhắc lại nhanh bài toán nhóm đã chọn từ buổi đầu. Từ 1 ảnh RGB 2D dự đoán bản đồ "
        "độ sâu 3D là bài toán ngược đặt không chuẩn (ill-posed) vì mất chiều sâu Z và tồn tại bất định thang đo "
        "(scale ambiguity). Nhóm tiếp cận theo hướng sinh ảnh có điều kiện nhằm tận dụng tri thức thị giác từ các "
        "mô hình nền tảng lớn như Stable Diffusion, với 4 mục tiêu cụ thể ở cột phải.",
    )

    # =========================================================================
    # SLIDE 3: 1.2 BỐN GIẢI PHÁP TẠO SINH & LÝ DO CHỌN 2 MÔ HÌNH DIFFUSION
    # =========================================================================
    s3 = add_hust_chrome(
        prs,
        "1.2 Bốn giải pháp tạo sinh & Lý do chọn 2 mô hình Diffusion",
        "3",
        section_tag="01. TỔNG QUAN",
        title_size=19,
    )
    sol_cards = [
        (
            "1. Pix2Pix (cGAN)",
            HUST_RED,
            [
                (
                    "Generator: ",
                    "U-Net có skip connections giữ biên sắc nét, học có giám sát trực tiếp ra metric_depth.",
                ),
                ("Discriminator: ", "PatchGAN 70×70 phân biệt cặp (RGB, depth map) thật/giả."),
                ("Hàm mất mát: ", "L_cGAN + λ·L1 (λ = 100), suy luận 1 bước."),
            ],
        ),
        (
            "2. Marigold (Multi-step)",
            AMBER_TXT,
            [
                (
                    "Nền tảng: ",
                    "Latent Diffusion (Stable Diffusion), ghép latent RGB với nhiễu độ sâu.",
                ),
                ("Cơ chế: ", "Khử nhiễu lặp 10–50 bước dự đoán nhiễu ε + test-time ensemble."),
                ("Đặc điểm: ", "Tái tạo biên mảnh nhưng độ trễ tăng mạnh theo bước."),
            ],
        ),
        (
            "3. DepthFM (ODE)",
            TEAL_ACCENT,
            [
                (
                    "Flow Matching: ",
                    "Học trường vận tốc v_θ(x, t) đẩy phân phối ảnh sang latent độ sâu.",
                ),
                ("Quỹ đạo thẳng ODE: ", "dx/dt = v_θ(x, t) rút ngắn xuống chỉ còn 2–4 bước."),
                ("Đặc điểm: ", "Cân bằng giữa chất lượng tạo sinh và số bước lấy mẫu."),
            ],
        ),
        (
            "4. Lotus (1-step) & DA-V2",
            BLUE_ACCENT,
            [
                (
                    "Đột phá 1 bước: ",
                    "Đổi mục tiêu LDM sang dự đoán trực tiếp đích sạch x₀ (T = 1) + detail preserver.",
                ),
                (
                    "2 chế độ: ",
                    "Lotus-G (thêm nhiễu — tạo sinh) & Lotus-D (không nhiễu — hồi quy).",
                ),
                ("Baseline: ", "Depth Anything V2-Base (discriminative SOTA)."),
            ],
        ),
    ]
    for idx, (ctitle, col, buls) in enumerate(sol_cards):
        add_card(
            s3,
            0.45 + idx * 3.14,
            1.02,
            2.98,
            3.78,
            ctitle,
            buls,
            accent_color=col,
            bg_color=SOFT_GRAY,
            title_size=11.5,
            body_size=10.5,
            space_after=5,
        )

    add_rect(s3, 0.45, 4.98, 12.43, 1.72, SOFT_PINK, line_color=HUST_RED, rounded=True)
    add_rect(s3, 0.45, 4.98, 0.12, 1.72, HUST_RED)
    add_text_box(
        s3,
        0.72,
        5.08,
        7.55,
        0.34,
        text="GIẢI ĐÁP GÓP Ý: TẠI SAO CHỌN CẢ 2 MÔ HÌNH DIFFUSION (MARIGOLD & LOTUS)?",
        font_size=12,
        bold=True,
        color=HUST_DARK_RED,
    )
    tf3 = add_text_box(s3, 0.72, 5.42, 7.65, 1.22)
    add_bullets(
        tf3,
        [
            (
                "1. Bước nhảy 50 bước → 1 bước: ",
                "Marigold là multi-step ε-prediction (sụp ở 1 bước), còn Lotus là 1-step x₀-prediction giữ trọn chất lượng.",
            ),
            (
                "2. Đối chứng Tạo sinh vs Hồi quy: ",
                "Lotus cung cấp cặp Lotus-G (có nhiễu) & Lotus-D (không nhiễu) trên cùng kiến trúc để cô lập lợi ích của tính tạo sinh.",
            ),
        ],
        font_size=10.8,
        space_after=4,
    )
    add_rect(s3, 8.55, 5.14, 4.12, 1.40, WHITE, line_color=HUST_RED, rounded=True)
    add_text_box(
        s3,
        8.68,
        5.20,
        3.86,
        0.28,
        text="BẰNG CHỨNG THỰC NGHIỆM TẠI T = 1 BƯỚC (NYU)",
        font_size=9.5,
        bold=True,
        color=HUST_RED,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s3,
        8.68,
        5.50,
        1.85,
        0.65,
        text="47.2%\nMarigold (1 bước)",
        font_size=12.5,
        bold=True,
        color=AMBER_TXT,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s3,
        10.42,
        5.58,
        0.40,
        0.45,
        text="vs",
        font_size=12,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s3,
        10.72,
        5.50,
        1.85,
        0.65,
        text="95.0%\nLotus (1 bước)",
        font_size=12.5,
        bold=True,
        color=GREEN_TXT,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s3,
        8.68,
        6.22,
        3.86,
        0.26,
        text="(Chi tiết bảng ablation ở Slide 13 & Slide 14)",
        font_size=8.8,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )
    set_notes(
        s3,
        "Tóm tắt cơ chế 4 giải pháp nhóm triển khai: Pix2Pix (cGAN) học có giám sát bằng U-Net và PatchGAN; "
        "Marigold dùng Latent Diffusion lặp 10-50 bước dự đoán nhiễu epsilon; DepthFM dùng Flow Matching theo "
        "quỹ đạo thẳng ODE trong 2-4 bước; Lotus đổi mục tiêu sang 1 bước dự đoán trực tiếp đích sạch x0 kèm "
        "detail preserver với 2 bản Lotus-G/D, đi cùng baseline Depth Anything V2. Hộp KPI góc phải dưới giải đáp "
        "trực tiếp lý do chọn cả 2 mô hình Diffusion: ở 1 bước Marigold sụp còn 47.2% còn Lotus đạt ngay 95.0%.",
    )

    # =========================================================================
    # SLIDE 4: 1.3 SO SÁNH ƯU – NHƯỢC ĐIỂM CÁC GIẢI PHÁP (RGB → DEPTH)
    # =========================================================================
    s4 = add_hust_chrome(
        prs,
        "1.3 So sánh ưu – nhược điểm các giải pháp (RGB → Depth)",
        "4",
        section_tag="01. TỔNG QUAN",
    )
    add_styled_table(
        s4,
        0.45,
        1.05,
        12.43,
        5.05,
        headers=[
            "Mô hình & Nguồn gốc",
            "Điểm mạnh đối với bài toán độ sâu",
            "Điểm yếu đối với bài toán độ sâu",
        ],
        rows=[
            [
                "Pix2Pix (cGAN)\nIsola et al., CVPR'17",
                "• Học trực tiếp độ sâu mét (metric_depth) trên tập nhãn; suy luận 1 bước.\n• PatchGAN giữ biên tần số cao sắc nét hơn hồi quy L1 thuần.",
                "• Học có giám sát theo cặp (paired) nên phụ thuộc mạnh cỡ tập nhãn.\n• Khóa chặt miền train trong nhà, khó tổng quát zero-shot ngoài trời.",
            ],
            [
                "DepthFM (Flow Matching)\nGui et al., AAAI'25",
                "• Kế thừa Stable Diffusion v2.1 + quỹ đạo thẳng ODE rút gọn còn 1–4 bước.\n• Nắm bắt cấu trúc không gian tổng thể tốt trên cảnh tự nhiên.",
                "• Đầu ra tương đối (affine-invariant) cần căn chỉnh Scale/Shift.\n• Nhạy với cấu hình bước ODE / ensemble & tỷ lệ ảnh (đang tối ưu KITTI).",
            ],
            [
                "Lotus (G & D — 1-step)\nHe et al., ICLR'25",
                "• Đổi sang x₀-prediction trong 1 bước + detail preserver cho zero-shot mạnh.\n• Lotus-D (hồi quy) xác định & ổn định hơn Lotus-G (tạo sinh).",
                "• Chỉ xuất độ sâu tương đối (affine-invariant), cần căn chỉnh Scale/Shift.\n• Lotus-G (disparity 1/d) dễ khuếch đại nhiễu vùng xa lên RMSE.",
            ],
            [
                "Marigold (Multi-step)\nKe et al., CVPR'24",
                "• Kế thừa LDM Stable Diffusion + test-time ensembling cho zero-shot tốt\n  và tái tạo biên mảnh sắc nét.",
                "• ε-prediction đa bước + ensemble gây độ trễ lớn; sụp nếu ép về 1 bước (ICLR'25).\n• Đầu ra affine-invariant, cần căn chỉnh thang đo.",
            ],
        ],
        col_widths=[2.55, 4.94, 4.94],
        font_size=10.6,
        header_size=11.2,
    )
    add_rect(s4, 0.45, 6.24, 12.43, 0.46, GREEN_BG, line_color=GREEN_TXT, rounded=True)
    add_text_box(
        s4,
        0.65,
        6.31,
        12.05,
        0.34,
        text="→ Cơ sở: Tổng hợp cơ chế từ 4 bài báo gốc (CVPR'17, CVPR'24, AAAI'25, ICLR'25) & kiểm chứng thực nghiệm tại Slides 10–15.",
        font_size=10.8,
        bold=True,
        color=GREEN_TXT,
    )
    set_notes(
        s4,
        "Bảng so sánh ưu-nhược điểm được điều chỉnh sát bài toán RGB-to-Depth dựa trên 4 bài báo gốc (trích dẫn "
        "ngay cột 1) và kiểm chứng bằng số liệu thực nghiệm ở Phần 4 (Slides 10-15): Pix2Pix mạnh học độ sâu mét "
        "và sắc biên nhưng phụ thuộc miền train; DepthFM rút ngắn bước nhờ quỹ đạo thẳng ODE nhưng nhạy cấu hình "
        "bước và tỷ lệ ảnh; Lotus 1 bước zero-shot mạnh nhưng disparity của Lotus-G dễ khuếch đại nhiễu xa lên RMSE; "
        "Marigold chi tiết nhưng đánh đổi độ trễ lớn khi tăng bước/ensemble.",
    )

    # =========================================================================
    # SLIDE 5: 2.1 BỘ DỮ LIỆU THỰC NGHIỆM: NYU DEPTH V2, KITTI & ẢNH THỰC TẾ
    # =========================================================================
    s5 = add_hust_chrome(
        prs,
        "2.1 Bộ dữ liệu thực nghiệm: NYU Depth v2, KITTI & Ảnh thực tế",
        "5",
        section_tag="02. DỮ LIỆU & ĐÁNH GIÁ",
        title_size=19,
    )
    add_styled_table(
        s5,
        0.45,
        1.05,
        12.43,
        5.05,
        headers=[
            "Tiêu chí so sánh",
            "NYU Depth v2 (Trong nhà)",
            "KITTI Eigen Test (Ngoài trời)",
            "real_photos/ (Tự chụp)",
        ],
        rows=[
            [
                "Cảm biến đo",
                "Microsoft Kinect v1\n(ánh sáng cấu trúc hồng ngoại)",
                "Velodyne HDL-64E LiDAR\n(64 tia laser + camera stereo)",
                "Camera điện thoại\nthông thường",
            ],
            [
                "Quy mô & Chia tập",
                "1,449 ảnh: 715 train / 80 val\n/ 654 test (Eigen Split)",
                "652 ảnh test chuẩn học thuật\n(từ gói đánh giá Marigold/ETH)",
                "10–15 ảnh tự chụp\n(gương, kính, thiếu sáng)",
            ],
            [
                "Mật độ nhãn độ sâu",
                "Dày đặc 100%\n(đã nội suy lấp kín lỗ)",
                "Rất thưa: chỉ 15.3% có LiDAR\n(84.7% pixel = 0 khuyết)",
                "Không có ground-truth\n(đánh giá định tính)",
            ],
            [
                "Dải khoảng cách",
                "0.7 – 10 m\nTrung bình: 2.74 m",
                "2 – 80 m (xa gấp 8×)\nTrung bình: 15.67 m (gấp 5.7×)",
                "Đa dạng khoảng cách\nvà điều kiện ánh sáng",
            ],
            [
                "Khung hình & Vai trò",
                "Tỷ lệ 4:3 (480×640)\n→ Train Pix2Pix & chấm in-domain",
                "Siêu rộng 3.31:1 (~375×1242)\n→ Thử thách zero-shot cross-domain",
                "Tỷ lệ tự nhiên\n→ Kiểm chứng in-the-wild & Demo 3D",
            ],
        ],
        col_widths=[2.35, 3.55, 3.78, 2.75],
        font_size=10.8,
        header_size=11.0,
        highlight_rows={2, 3},
    )
    add_text_box(
        s5,
        0.48,
        6.22,
        12.35,
        0.42,
        text="Ghi chú: Thống kê đầy đủ phân vị (min, max, mean, median, p95, độ lệch chuẩn) trên toàn bộ 2,101 ảnh đặt tại Phụ lục A1.",
        font_size=10.2,
        color=TEXT_MUTED,
    )
    set_notes(
        s5,
        "Phần 2 — Dữ liệu & Đánh giá: 3 bộ dữ liệu phủ 3 vai trò khác biệt. NYU Depth v2 (Kinect, dày đặc 100%, "
        "0.7-10 m, TB 2.74 m, tỷ lệ 4:3) dùng train Pix2Pix và đánh giá in-domain. KITTI Eigen Test (652 ảnh LiDAR "
        "ngoài trời, xa gấp 5.7 lần tới 80 m, siêu rộng 3.31:1, rất thưa với 84.7% pixel khuyết) thử thách "
        "zero-shot cross-domain. real_photos/ kiểm chứng in-the-wild và dựng Demo 3D.",
    )

    # =========================================================================
    # SLIDE 6: 2.2 CÔNG CỤ TRIỂN KHAI & GIAO THỨC ĐÁNH GIÁ CÔNG BẰNG
    # =========================================================================
    s6 = add_hust_chrome(
        prs,
        "2.2 Công cụ triển khai & Giao thức đánh giá công bằng",
        "6",
        section_tag="02. DỮ LIỆU & ĐÁNH GIÁ",
    )
    add_card(
        s6,
        0.45,
        1.05,
        6.20,
        5.60,
        "HỆ SINH THÁI CÔNG CỤ",
        [
            (
                "PyTorch + AMP FP16: ",
                "Tự cài đặt & huấn luyện Pix2Pix từ đầu; suy luận thống nhất bằng hỗn hợp 16-bit giúp giảm VRAM và tăng tốc ~2×.",
            ),
            (
                "HF diffusers / transformers & CompVis/depth-fm: ",
                "Nạp checkpoint chính thức của Marigold, Lotus, DA-V2 và DepthFM đúng trọng số paper gốc, tách môi trường tránh xung đột.",
            ),
            (
                "h5py, OpenCV, NumPy, SciPy: ",
                "Đọc chuẩn dữ liệu khoa học float32/uint16 không nén mất bit, sửa xoay trục HDF5 và kiểm định KS-test.",
            ),
            (
                "Google Colab Pro (GPU L4) / Kaggle & Gradio + Plotly: ",
                "Huấn luyện, đánh giá trên GPU đám mây và xây dựng Demo tương tác tái dựng 3D Point Cloud.",
            ),
        ],
        accent_color=HUST_RED,
        bg_color=SOFT_GRAY,
        title_size=12.5,
        body_size=11.3,
        space_after=9,
    )
    eval_cards = [
        (
            "1. Eigen Crop (NYU Depth v2)",
            HUST_RED,
            [
                (
                    "Mục đích: ",
                    "Cắt bỏ viền mép nhiễu [45:471, 41:601] sinh ra do lệch trục camera RGB và cảm biến hồng ngoại Kinect.",
                )
            ],
        ),
        (
            "2. Garg Crop (KITTI Eigen Test)",
            AMBER_TXT,
            [
                (
                    "Mục đích: ",
                    "Bỏ ~40% vùng bầu trời không có tia LiDAR, tập trung mặt đường & vật cản (mật độ điểm hợp lệ tăng 15.3% → 26.8%).",
                )
            ],
        ),
        (
            "3. Căn chỉnh tuyến tính Scale/Shift (s > 0)",
            BLUE_ACCENT,
            [
                (
                    "Mục đích: ",
                    "Khớp s·ŷ + t (s > 0) đưa cả 3 đầu ra (metric_depth, depth tương đối, disparity 1/d) về cùng hệ mét mà không lật gần–xa.",
                )
            ],
        ),
    ]
    for idx, (etitle, ecol, ebul) in enumerate(eval_cards):
        add_card(
            s6,
            6.92,
            1.05 + idx * 1.92,
            5.96,
            1.76,
            etitle,
            ebul,
            accent_color=ecol,
            bg_color=SOFT_PINK if idx == 0 else SOFT_GRAY,
            title_size=12,
            body_size=11.0,
            space_after=3,
        )
    set_notes(
        s6,
        "Về công cụ, nhóm chọn theo đúng mục đích kỹ thuật: PyTorch + AMP FP16 giảm VRAM và tăng tốc ~2 lần; "
        "HF diffusers/transformers và CompVis/depth-fm giữ nguyên trọng số paper gốc; h5py/OpenCV/SciPy xử lý "
        "chuẩn float32/uint16 và kiểm định thống kê; Colab Pro/Kaggle chạy GPU và Gradio+Plotly dựng Demo 3D.\n"
        "Để chấm công bằng 5 mô hình, nhóm áp dụng Eigen Crop (NYU), Garg Crop (KITTI nâng điểm hợp lệ 15.3% -> 26.8%) "
        "và căn chỉnh Scale/Shift (s > 0).",
    )

    # =========================================================================
    # SLIDE 7: 2.3 HỆ THỐNG CHỈ SỐ ĐÁNH GIÁ ĐỊNH LƯỢNG & ĐỊNH TÍNH
    # =========================================================================
    s7 = add_hust_chrome(
        prs,
        "2.3 Hệ thống chỉ số đánh giá định lượng & định tính",
        "7",
        section_tag="02. DỮ LIỆU & ĐÁNH GIÁ",
    )
    add_styled_table(
        s7,
        0.45,
        1.05,
        12.43,
        5.55,
        headers=["Thang đo", "Công thức / Bản chất", "Lý do bắt buộc phải sử dụng"],
        rows=[
            [
                "AbsRel ↓\n(Sai số tương đối)",
                "(1/N) · Σ |dᵢ − d̂ᵢ| / dᵢ",
                "Công bằng gần–xa & không phụ thuộc đơn vị:\nSai 0.5 m ở vật cách 1 m là lỗi nặng 50%, nhưng ở 50 m chỉ là 1%.",
            ],
            [
                "RMSE ↓ (mét)\n(Sai số bình phương)",
                "√[ (1/N) · Σ (dᵢ − d̂ᵢ)² ]",
                "Phạt rất nặng các điểm ngoại lai lớn (outliers) ở vùng xa\nnhờ phép bình phương sai số theo đơn vị mét thực.",
            ],
            [
                "δ₁, δ₂, δ₃ ↑ (%)\n(Ngưỡng tỷ số)",
                "% pixel có max(d̂/d, d/d̂) < 1.25ᵏ\n(k = 1, 2, 3)",
                "Không bị vài % pixel gương/kính kéo lệch trung bình:\nĐo diện tích đạt chuẩn từ ngưỡng chặt δ₁ (<25%) đến δ₃ (<95%).",
            ],
            [
                "Latency & VRAM",
                "ms/ảnh (FPS) & Peak VRAM (GB)",
                "Đo đường biên đánh đổi Pareto (Chất lượng – Tốc độ – Tài nguyên)\n(nhóm sẽ chuẩn hóa đo trên cùng 1 GPU ở giai đoạn cuối).",
            ],
            [
                "Định tính &\n3D Point Cloud",
                "Bản đồ màu Inferno (2–98%)\n+ chiếu ngược tọa độ (X, Y, Z)",
                "Ảnh màu 2D nhìn mượt vẫn có thể cong tường hoặc sinh điểm bay\nlơ lửng ở biên (flying pixels) — xoay khối 3D kiểm chứng trung thực nhất.",
            ],
        ],
        col_widths=[2.35, 3.55, 6.53],
        font_size=10.8,
        header_size=11.2,
        highlight_rows={0, 1},
    )
    set_notes(
        s7,
        "Mỗi chỉ số bắt một loại lỗi riêng: AbsRel công bằng gần-xa (0.5 m ở 1 m là 50%, ở 50 m chỉ 1%); "
        "RMSE bình phương nên phạt nặng ngoại lai vùng xa; delta1/delta2/delta3 đo % diện tích đạt chuẩn tránh "
        "bị vài % pixel gương/kính kéo lệch; Latency/VRAM đo đường biên Pareto và 3D Point Cloud vạch trần lỗi "
        "cong tường hay flying pixels ở biên.",
    )

    # =========================================================================
    # SLIDE 8: 3.1 PHÂN CÔNG NHIỆM VỤ CHI TIẾT THEO TỪNG THÀNH VIÊN
    # =========================================================================
    s8 = add_hust_chrome(
        prs,
        "3.1 Phân công nhiệm vụ chi tiết theo từng thành viên",
        "8",
        section_tag="03. PHÂN CÔNG",
    )
    add_styled_table(
        s8,
        0.45,
        1.05,
        12.43,
        5.55,
        headers=["Thành viên", "Mô hình phụ trách", "Nhiệm vụ kỹ thuật & Sản phẩm"],
        rows=[
            [
                "Hoàng Trần Minh Đức\n(20250792E)",
                "Pix2Pix\n(Conditional GAN)",
                "• Xây dựng pipeline dữ liệu chung NYU & KITTI + script chấm chuẩn eval/evaluate.py\n• Huấn luyện Pix2Pix + 2 Ablation (L1-only, 512) + phân tích Cross-Domain KS-test\n• Tổ chức mã nguồn GitHub chung & xây dựng Demo Gradio + 3D Point Cloud",
            ],
            [
                "Phạm Đặng Mai Hương\n(20251084E)",
                "Lotus (G & D)\n+ Depth Anything V2",
                "• Benchmark đầy đủ Lotus-G, Lotus-D & DA-V2 trên NYU (654) & KITTI (652)\n• Viết báo cáo phân tích benchmark aligned & khắc phục chuẩn disparity cho DA-V2\n• Chạy Ablation Lotus-G (ens=5) trên 100 ảnh & biên tập Slide cuối kỳ",
            ],
            [
                "Nguyễn Đức Quang\n(20250756E)",
                "DepthFM\n(Flow Matching)",
                "• Benchmark đầy đủ DepthFM trên NYU (654) & KITTI (652) (depthfm.csv)\n• Ablation số bước & ensemble trên 100 ảnh + kiểm tra tỷ lệ ảnh KITTI\n• Chủ trì đo chuẩn hóa FPS / Latency / Peak VRAM trên cùng 1 GPU & viết eval/visualize.py",
            ],
            [
                "Phạm Đức Mạnh\n(20225361)",
                "Marigold\n(Multi-step Diffusion)",
                "• Benchmark Marigold (s10_e5) trên NYU (654) & KITTI (đang rà lại đúng 652 ảnh Eigen Test)\n• Ablation 6 cấu hình steps ∈ {1, 4, 10, 50}, ens ∈ {1, 5, 10} (nyu_ablation_100)\n• Thu thập 10–15 ảnh tự chụp real_photos/ & vẽ biểu đồ đánh đổi Pareto",
            ],
        ],
        col_widths=[2.65, 2.35, 7.43],
        font_size=10.8,
        header_size=11.2,
    )
    set_notes(
        s8,
        "Phần 3 — Phân công công việc: mỗi thành viên phụ trách 1 hướng mô hình đi kèm nhiệm vụ chung rõ ràng. "
        "Đức (20250792E): Pix2Pix, dữ liệu, evaluate.py và Demo 3D; Hương (20251084E): Lotus-G/D, DA-V2, báo cáo "
        "phân tích và slide; Quang (20250756E): DepthFM, chuẩn hóa đo GPU và visualize.py; Mạnh (20225361): "
        "Marigold, ablation 6 cấu hình, ảnh thực tế real_photos/ và biểu đồ Pareto.",
    )

    # =========================================================================
    # SLIDE 9: 4.1 TIỀN XỬ LÝ DỮ LIỆU & HỆ THỐNG ĐÁNH GIÁ CHUNG
    # =========================================================================
    s9 = add_hust_chrome(
        prs,
        "4.1 Tiền xử lý dữ liệu & Hệ thống đánh giá chung",
        "9",
        section_tag="04. KẾT QUẢ THỰC NGHIỆM",
    )
    add_card(
        s9,
        0.45,
        1.05,
        5.55,
        5.60,
        "4 BÀI TOÁN KỸ THUẬT ĐÃ XỬ LÝ TRIỆT ĐỂ",
        [
            (
                "1. Sửa xoay trục HDF5 NYU (h5py): ",
                "MATLAB lưu theo cột nên đọc Python bị xoay 90° → đã chuyển vị về (480, 640, 3) & xác minh khớp từng pixel.",
            ),
            (
                "2. Chống rò rỉ dữ liệu (data leakage): ",
                "Tách nội bộ 715 train / 80 val (seed=42) để chọn checkpoint best.pt; giữ sạch 100% tập 654 test.",
            ),
            (
                "3. Chuẩn hóa 652 ảnh KITTI: ",
                "Giải mã PNG uint16 / 256.0, lọc 84.7% pixel trống, hỗ trợ đủ 5 độ phân giải camera bằng Garg Crop theo tỷ lệ.",
            ),
            (
                "4. Chuẩn đầu ra chung & eval/evaluate.py: ",
                "Thống nhất định dạng .npy float32 + perf.json, hỗ trợ đủ 3 output_space (depth, disparity, metric_depth).",
            ),
        ],
        accent_color=HUST_RED,
        bg_color=SOFT_GRAY,
        title_size=12.2,
        body_size=11.0,
        space_after=8,
    )
    sanity_img = RESULTS_DIR / "data_sanity_check.png"
    add_rect(s9, 6.20, 1.05, 6.68, 5.60, WHITE, line_color=BORDER_GRAY, rounded=True)
    if sanity_img.exists():
        add_picture_fit(s9, sanity_img, 6.32, 1.15, 6.44, 5.05)
    add_text_box(
        s9,
        6.32,
        6.25,
        6.44,
        0.34,
        text="Hình kiểm chứng trực quan: NYU đứng thẳng khớp biên (trên) & KITTI LiDAR thưa (dưới)",
        font_size=10,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )
    set_notes(
        s9,
        "Phần 4 — Kết quả thực nghiệm: bắt đầu từ hạ tầng dữ liệu và đánh giá chung. Em đã sửa lỗi xoay 90 độ "
        "khi đọc HDF5 NYU (xác minh trực quan hình phải), tách nội bộ 715/80 chống data leakage cho 654 test, "
        "giải mã KITTI uint16/256.0 hỗ trợ đủ 5 kích thước camera, và chuẩn hóa eval/evaluate.py dùng chung cho cả nhóm.",
    )

    # =========================================================================
    # SLIDE 10: 4.2 PIX2PIX (cGAN) — HUẤN LUYỆN & ABLATION
    # =========================================================================
    s10 = add_hust_chrome(
        prs,
        "4.2 Pix2Pix (cGAN) — Huấn luyện & Ablation",
        "10",
        section_tag="04. KẾT QUẢ THỰC NGHIỆM",
    )
    add_styled_table(
        s10,
        0.45,
        1.05,
        12.43,
        2.70,
        headers=[
            "Cấu hình Pix2Pix\n(NVIDIA L4, AMP FP16)",
            "NYU Test direct\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
            "NYU Test aligned\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
            "KITTI aligned (652)\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
        ],
        rows=[
            [
                "pix2pix_nyu_256\n(cGAN + L1, 54.4M, 18.1p)",
                "0.2846  /  0.923 m  /  52.3%",
                "0.2120  /  0.660 m  /  68.7%",
                "0.4418  /  9.144 m  /  35.2%",
            ],
            [
                "pix2pix_nyu_256_l1only\n(L1-only, 54.4M, 17.6p)",
                "0.3033  /  0.975 m  /  48.9%",
                "0.2140  /  0.664 m  /  67.6%",
                "0.4419  /  9.233 m  /  34.8%",
            ],
            [
                "pix2pix_nyu_512\n(cGAN + L1, 67.0M, 41.1p)",
                "0.2878  /  0.949 m  /  50.2%",
                "0.2159  /  0.673 m  /  68.2%",
                "0.4682  /  9.444 m  /  32.3%",
            ],
        ],
        col_widths=[3.25, 3.06, 3.06, 3.06],
        font_size=11.2,
        header_size=10.8,
        highlight_rows={0},
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )
    add_card(
        s10,
        0.45,
        3.98,
        6.05,
        2.68,
        "ABLATION 1: VAI TRÒ ĐIỀU CHUẨN CỦA PATCHGAN",
        [
            (
                "Cải thiện định lượng: ",
                "cGAN+L1 giảm 6.2% AbsRel direct (0.3033 → 0.2846) và tăng +3.4% δ₁ (48.9% → 52.3%) so với L1-only.",
            ),
            (
                "Chống bão hòa sớm: ",
                "L1-only chạm đáy validation ngay epoch 25 rồi quá khớp mảng mờ; cGAN+L1 tiếp tục tối ưu đến epoch 170 (xem Phụ lục A2).",
            ),
        ],
        accent_color=HUST_RED,
        bg_color=SOFT_PINK,
        title_size=11.8,
        body_size=11.0,
        space_after=7,
    )
    add_card(
        s10,
        6.83,
        3.98,
        6.05,
        2.68,
        "ABLATION 2: ĐỘ PHÂN GIẢI 256×256 vs 512×512",
        [
            (
                "Quá khớp nhẹ ở 512×512: ",
                "Tăng 23% tham số (67.0M) & gấp 2.3× thời gian train (41.1 phút, best ep 105) nhưng aligned AbsRel kém hơn (0.2159 vs 0.2120).",
            ),
            (
                "Kết luận cấu hình: ",
                "pix2pix_nyu_256 (cGAN+L1) tối ưu nhất trên tập train 715 ảnh; khi suy luận chỉ giữ Generator (không tăng độ trễ).",
            ),
        ],
        accent_color=BLUE_ACCENT,
        bg_color=SOFT_GRAY,
        title_size=11.8,
        body_size=11.0,
        space_after=7,
    )
    set_notes(
        s10,
        "Giải pháp 1 — Pix2Pix (Đức): tự cài đặt U-Net + PatchGAN 70x70 và train đủ 3 cấu hình trên NVIDIA L4 "
        "(Adam lr=2e-4, beta1=0.5, chuẩn hóa [-1,1]). Bảng trên chứng minh 2 kết quả Ablation: (1) PatchGAN vừa "
        "giảm 6.2% AbsRel direct, tăng +3.4% delta1 so với L1-only, vừa đóng vai trò điều chuẩn cấu trúc giúp học "
        "tới epoch 170 thay vì bão hòa sớm ở epoch 25 (biểu đồ hội tụ đặt tại Phụ lục A2); (2) nâng lên 512x512 "
        "trên 715 ảnh train tốn gấp 2.3 lần thời gian (41.1 phút) nhưng bị quá khớp nhẹ -> bản 256 là tối ưu nhất.",
    )

    # =========================================================================
    # SLIDE 11: 4.3 PIX2PIX (cGAN) — ĐỊNH TÍNH NYU & CROSS-DOMAIN KITTI
    # =========================================================================
    s11 = add_hust_chrome(
        prs,
        "4.3 Pix2Pix (cGAN) — Định tính NYU & Cross-Domain KITTI",
        "11",
        section_tag="04. KẾT QUẢ THỰC NGHIỆM",
    )
    qual_img = RESULTS_DIR / "pix2pix_qualitative_comparison.png"
    kitti_img = RESULTS_DIR / "pix2pix_kitti_cross_domain.png"

    add_rect(s11, 0.45, 1.00, 6.25, 4.10, WHITE, line_color=BORDER_GRAY, rounded=True)
    if qual_img.exists():
        add_picture_fit(s11, qual_img, 0.55, 1.06, 6.05, 3.64)
    add_text_box(
        s11,
        0.55,
        4.74,
        6.05,
        0.30,
        text="Định tính NYU Test: cGAN+L1 sắc biên (#00554/#00972) vs L1-only nhòe biên",
        font_size=9.5,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    add_rect(s11, 6.88, 1.00, 6.00, 4.10, WHITE, line_color=BORDER_GRAY, rounded=True)
    if kitti_img.exists():
        add_picture_fit(s11, kitti_img, 6.98, 1.06, 5.80, 3.64)
    add_text_box(
        s11,
        6.98,
        4.74,
        5.80,
        0.30,
        text="Cross-Domain KITTI (cửa sổ trượt ngang trộn mượt cosine giữ tỷ lệ 3.31:1)",
        font_size=9.5,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    add_kpi_box(
        s11,
        0.45,
        5.26,
        3.95,
        1.44,
        "IN-DOMAIN NYU (ĐỊNH TÍNH)",
        "AbsRel 0.10 – 0.15",
        "Đạt ở phòng chuẩn (#00554, #00972); lỗi tập trung tại cửa sổ ngược sáng (#00188).",
        accent_color=GREEN_TXT,
        bg_color=GREEN_BG,
        value_size=16.5,
    )
    add_kpi_box(
        s11,
        4.68,
        5.26,
        4.00,
        1.44,
        "KS-TEST & PREDICTION COLLAPSE",
        "11/11 drift — Kẹt 2.58 m",
        "KS-test 200/200 ảnh (p < 0.002, Phụ lục A2); nhận nhầm bầu trời thành trần nhà gần.",
        accent_color=AMBER_TXT,
        bg_color=AMBER_BG,
        value_size=16.0,
    )
    add_kpi_box(
        s11,
        8.96,
        5.26,
        3.92,
        1.44,
        "ĐỘ TỤT CROSS-DOMAIN KITTI",
        "δ₁: 68.7%  →  35.2%",
        "Chứng minh giới hạn khóa miền của cGAN học có giám sát từ đầu.",
        accent_color=HUST_RED,
        bg_color=SOFT_PINK,
        value_size=16.5,
    )
    set_notes(
        s11,
        "Kiểm chứng định tính Pix2Pix: bên trái trên NYU Test, L1-only bị nhòe biên nặng trong khi cGAN+L1 giữ "
        "biên ghế, khung cửa sắc nét (đạt direct AbsRel 0.10-0.15 ở cảnh phòng chuẩn #00554, #00972; lỗi chủ yếu "
        "ở cửa sổ ngược sáng #00188). Bên phải khi chuyển miền sang KITTI, dù đã dùng cửa sổ trượt ngang trộn mượt "
        "cosine tránh méo tỷ lệ 3.31:1, delta1 vẫn sập 68.7% -> 35.2%. Kiểm định KS-test trên 200/200 ảnh xác nhận "
        "11/11 đặc trưng dịch chuyển (p < 0.002, chi tiết Phụ lục A2), đầu ra kẹt quanh 2.58 m và nhầm bầu trời thành trần nhà.",
    )

    # =========================================================================
    # SLIDE 12: 4.4 DEPTHFM (FLOW MATCHING) — KẾT QUẢ BENCHMARK
    # =========================================================================
    s12 = add_hust_chrome(
        prs,
        "4.4 DepthFM (Flow Matching) — Kết quả Benchmark",
        "12",
        section_tag="04. KẾT QUẢ THỰC NGHIỆM",
    )
    add_styled_table(
        s12,
        0.45,
        1.12,
        12.43,
        2.10,
        headers=[
            "Bộ dữ liệu đánh giá (Quang — 20250756E)",
            "Số ảnh (N)",
            "Alignment",
            "AbsRel ↓",
            "RMSE (m) ↓",
            "δ₁ ↑",
        ],
        rows=[
            ["NYU Depth v2 Test (Trong nhà)", "654", "depth", "0.0986", "0.360 m", "90.14%"],
            ["KITTI Eigen Test (Ngoài trời)", "652", "depth", "0.1830", "4.101 m", "69.81%"],
        ],
        col_widths=[4.15, 1.45, 1.55, 1.75, 1.78, 1.75],
        font_size=12.2,
        header_size=11.2,
        highlight_rows={0},
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
        ],
    )
    dfm_cards = [
        (
            "1. VƯỢT TRỘI PIX2PIX TRONG NHÀ",
            GREEN_TXT,
            GREEN_BG,
            [
                (
                    "Giảm 2.15× AbsRel: ",
                    "Đạt 0.0986 (so với 0.2120 của Pix2Pix) và δ₁ = 90.14% (+21.4%).",
                ),
                (
                    "Ý nghĩa: ",
                    "Tri thức tiền huấn luyện + quỹ đạo thẳng ODE nắm bắt cấu trúc phòng kín rất tốt.",
                ),
            ],
        ),
        (
            "2. SỤT GIẢM KHI RA NGOÀI TRỜI",
            AMBER_TXT,
            AMBER_BG,
            [
                (
                    "Độ tụt −20.33% δ₁: ",
                    "Trên KITTI đạt 69.81% (vẫn vượt Pix2Pix +34.6%, nhưng kém Lotus).",
                ),
                (
                    "Nguyên nhân nghi vấn: ",
                    "Ảnh siêu rộng 3.31:1 nhạy với bước resize vuông trước suy luận.",
                ),
            ],
        ),
        (
            "3. HƯỚNG TỐI ƯU VÒNG ABLATION",
            BLUE_ACCENT,
            SOFT_GRAY,
            [
                (
                    "Khảo sát bước lấy mẫu: ",
                    "Chạy Ablation steps ∈ {1, 2, 4, 10} & ensemble trên 100 ảnh.",
                ),
                (
                    "Cải thiện KITTI: ",
                    "Kiểm tra bảo toàn tỷ lệ khung hình & đo chuẩn hóa cùng 1 GPU.",
                ),
            ],
        ),
    ]
    for idx, (dtitle, dcol, dbg, dbul) in enumerate(dfm_cards):
        add_card(
            s12,
            0.45 + idx * 4.22,
            3.55,
            3.98,
            3.05,
            dtitle,
            dbul,
            accent_color=dcol,
            bg_color=dbg,
            title_size=11.5,
            body_size=11.0,
            space_after=8,
        )
    set_notes(
        s12,
        "Giải pháp 2 — DepthFM (Quang): trên 654 ảnh NYU Test đạt AbsRel = 0.0986, RMSE = 0.360 m và delta1 = 90.14% "
        "— thấp hơn Pix2Pix 2.15 lần về AbsRel. Trên 652 ảnh KITTI ngoài trời đạt delta1 = 69.81% (tụt -20.33%). "
        "Ở vòng ablation tiếp theo, Quang sẽ khảo sát số bước ODE và kiểm tra lại cách giữ tỷ lệ khung hình KITTI.",
    )

    # =========================================================================
    # SLIDE 13: 4.5 LOTUS (1-STEP) & DEPTH ANYTHING V2 — KẾT QUẢ BENCHMARK (Hương)
    # =========================================================================
    s13 = add_hust_chrome(
        prs,
        "4.5 Lotus (1-step) & Depth Anything V2 — Kết quả Benchmark",
        "13",
        section_tag="04. KẾT QUẢ THỰC NGHIỆM",
        title_size=19,
    )
    add_styled_table(
        s13,
        0.45,
        1.05,
        12.43,
        2.70,
        headers=[
            "Mô hình (Hương — 20251084E)",
            "Không gian",
            "NYU Test (654)\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
            "KITTI Test (652)\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
            "Độ tụt δ₁",
        ],
        rows=[
            [
                "Depth-Anything-V2-Base\n(Baseline Discriminative)",
                "disparity",
                "0.0576  /  0.286 m  /  95.89%",
                "0.0847  /  3.605 m  /  93.46%",
                "−2.43%",
            ],
            [
                "Lotus-G\n(1-step Diffusion tạo sinh)",
                "disparity",
                "0.0641  /  0.311 m  /  94.99%",
                "0.0851  /  4.006 m  /  92.24%",
                "−2.75%",
            ],
            [
                "Lotus-D\n(1-step Diffusion hồi quy)",
                "depth",
                "0.0654  /  0.271 m  /  94.82%",
                "0.0933  /  3.075 m  /  92.81%",
                "−2.01%",
            ],
        ],
        col_widths=[3.10, 1.45, 3.15, 3.25, 1.48],
        font_size=11.0,
        header_size=10.8,
        highlight_rows={0, 2},
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
        ],
    )
    add_card(
        s13,
        0.45,
        3.98,
        6.05,
        2.68,
        "ĐỐI CHỨNG LOTUS-G (SINH) vs LOTUS-D (HỒI QUY)",
        [
            (
                "Lotus-G bám sát Baseline về AbsRel: ",
                "KITTI AbsRel = 0.0851 (gần ngang DA-V2 0.0847), nhưng disparity 1/ẑ khuếch đại nhiễu vùng xa làm tăng RMSE (4.006 m).",
            ),
            (
                "Lotus-D vô địch toàn bảng về RMSE: ",
                "Đạt 0.271 m (NYU) và 3.075 m (KITTI — thấp hơn DA-V2 14.7%) cùng độ bền chuyển miền tốt nhất (−2.01%).",
            ),
        ],
        accent_color=GREEN_TXT,
        bg_color=GREEN_BG,
        title_size=11.8,
        body_size=10.8,
        space_after=7,
    )
    add_card(
        s13,
        6.83,
        3.98,
        6.05,
        2.68,
        "KIỂM CHỨNG VAI TRÒ KHÔNG GIAN CĂN CHỈNH (output_space)",
        [
            (
                "Sửa nhầm depth → disparity cho DA-V2: ",
                "Trên KITTI, AbsRel giảm mạnh từ 0.3101 → 0.0847 và δ₁ vọt từ 45.5% → 93.5% (NYU: 84.4% → 95.9%).",
            ),
            (
                "Bài học đánh giá: ",
                "Bắt buộc căn chỉnh đúng bản chất depth hay disparity (1/d) trước khi so sánh chéo mô hình.",
            ),
        ],
        accent_color=BLUE_ACCENT,
        bg_color=SOFT_GRAY,
        title_size=11.8,
        body_size=10.8,
        space_after=7,
    )
    set_notes(
        s13,
        "Giải pháp 3 — Lotus & Baseline Depth Anything V2 (Hương): hoàn thiện 100% trên 654 ảnh NYU và 652 ảnh KITTI. "
        "Chỉ trong 1 bước, Lotus-G/D đạt delta1 ~95% trên NYU và ~92.5% trên KITTI, bám rất sát baseline DA-V2. "
        "Đặc biệt đối chứng Lotus-G và Lotus-D cho thấy: Lotus-G ngang ngửa DA-V2 về AbsRel KITTI (0.0851 vs 0.0847), "
        "nhưng Lotus-D vô địch toàn bảng về RMSE (0.271 m NYU; 3.075 m KITTI — thấp hơn DA-V2 14.7%) và bền chuyển "
        "miền nhất (-2.01%) vì hồi quy trên depth tránh khuếch đại nhiễu 1/z vùng xa. Hộp phải minh chứng tầm quan "
        "trọng của việc chọn đúng không gian disparity cho DA-V2 (cứu KITTI từ 45.5% lên 93.5%).",
    )

    # =========================================================================
    # SLIDE 14: 4.6 MARIGOLD (MULTI-STEP) — KẾT QUẢ SƠ BỘ & ABLATION (Mạnh)
    # =========================================================================
    s14 = add_hust_chrome(
        prs,
        "4.6 Marigold (Multi-step) — Kết quả sơ bộ & Ablation",
        "14",
        section_tag="04. KẾT QUẢ THỰC NGHIỆM",
    )
    add_styled_table(
        s14,
        0.45,
        1.05,
        12.43,
        3.55,
        headers=[
            "Cấu hình Marigold v1.0 (Mạnh — 20225361)\n(nyu_ablation_100, Tesla T4)",
            "AbsRel ↓",
            "RMSE (m) ↓",
            "δ₁ ↑",
            "δ₃ ↑",
            "Latency (s/ảnh)",
        ],
        rows=[
            [
                "marigold_s1_e1  (1 bước, ens = 1)  — Sụp đổ",
                "0.3448",
                "0.935 m",
                "47.24%",
                "91.34%",
                "0.76 s",
            ],
            [
                "marigold_s4_e1  (4 bước, ens = 1)",
                "0.0777",
                "0.299 m",
                "91.79%",
                "99.49%",
                "1.21 s",
            ],
            [
                "marigold_s10_e1 (10 bước, ens = 1)",
                "0.0730",
                "0.286 m",
                "92.45%",
                "99.67%",
                "2.14 s",
            ],
            [
                "marigold_s50_e1 (50 bước, ens = 1)",
                "0.0715",
                "0.284 m",
                "92.95%",
                "99.67%",
                "8.33 s",
            ],
            [
                "marigold_s10_e5 (10 bước, ens = 5)",
                "0.0699",
                "0.274 m",
                "92.86%",
                "99.75%",
                "12.56 s",
            ],
            [
                "marigold_s10_e10 (10 bước, ens = 10)",
                "0.0690",
                "0.272 m",
                "93.05%",
                "99.75%",
                "23.27 s",
            ],
        ],
        col_widths=[4.45, 1.50, 1.65, 1.50, 1.50, 1.83],
        font_size=10.6,
        header_size=10.4,
        highlight_rows={0, 5},
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
        ],
    )
    add_card(
        s14,
        0.45,
        4.82,
        6.05,
        1.88,
        "BẰNG CHỨNG 2 MÔ HÌNH DIFFUSION & ĐÁNH ĐỔI ĐỘ TRỄ",
        [
            ("Sụp đổ ở 1 bước: ", "s1_e1 chỉ đạt δ₁ = 47.24% (so với 95.0% của Lotus 1 bước)."),
            (
                "Lợi ích giảm dần: ",
                "Tăng s10_e1 (2.14s) → s10_e10 (23.27s, chậm 10.9×) chỉ tăng +0.60% δ₁.",
            ),
        ],
        accent_color=HUST_RED,
        bg_color=SOFT_PINK,
        title_size=11.3,
        body_size=10.6,
        space_after=5,
    )
    add_card(
        s14,
        6.83,
        4.82,
        6.05,
        1.88,
        "KẾT QUẢ SƠ BỘ FULL TEST (s10_e5) & VIỆC CẦN CHỐT",
        [
            ("NYU Test (654 ảnh): ", "AbsRel = 0.0696, RMSE = 0.283 m, δ₁ = 93.96%."),
            (
                "KITTI (đang chuẩn hóa †): ",
                "Đang chạy trên 1,000 ảnh (δ₁ = 89.57%) → Mạnh sẽ chạy lại đúng 652 ảnh Eigen Test.",
            ),
        ],
        accent_color=AMBER_TXT,
        bg_color=AMBER_BG,
        title_size=11.3,
        body_size=10.6,
        space_after=5,
    )
    set_notes(
        s14,
        "Giải pháp 4 — Marigold (Mạnh): bảng ablation 6 cấu hình trên 100 ảnh NYU (Tesla T4) chứng minh trực tiếp "
        "góp ý về 2 mô hình Diffusion. Ở 1 bước (s1_e1), Marigold sụp xuống delta1 = 47.24%; cần tăng lên 4-10 bước "
        "mới ổn định; còn tăng từ s10_e1 (2.14 s) lên s10_e10 (23.27 s, chậm gấp 10.9 lần) chỉ nhích thêm +0.60% "
        "delta1. Trên toàn bộ 654 ảnh NYU Test (s10_e5), Marigold đạt 93.96%; riêng KITTI đang chạy trên 1,000 ảnh "
        "và Mạnh sẽ chạy lại đúng danh sách chuẩn 652 ảnh để chốt bảng cuối kỳ.",
    )

    # =========================================================================
    # SLIDE 15: 4.7 TỔNG HỢP & ĐỐI CHIẾU TOÀN NHÓM (NYU & KITTI)
    # =========================================================================
    s15 = add_hust_chrome(
        prs,
        "4.7 Tổng hợp & Đối chiếu toàn nhóm (NYU & KITTI)",
        "15",
        section_tag="04. KẾT QUẢ THỰC NGHIỆM",
    )
    add_styled_table(
        s15,
        0.45,
        1.05,
        12.43,
        4.85,
        headers=[
            "Mô hình",
            "Cơ chế (output_space)",
            "NYU Test (654)\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
            "KITTI Test (652)\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
            "Độ tụt δ₁\n(NYU→KITTI)",
        ],
        rows=[
            [
                "Depth-Anything-V2-Base",
                "Baseline Discriminative\n(disparity)",
                "0.0576  /  0.286 m  /  95.89%",
                "0.0847  /  3.605 m  /  93.46%",
                "−2.43%",
            ],
            [
                "Lotus-G",
                "1-step Diffusion sinh\n(disparity)",
                "0.0641  /  0.311 m  /  94.99%",
                "0.0851  /  4.006 m  /  92.24%",
                "−2.75%",
            ],
            [
                "Lotus-D",
                "1-step Diffusion hồi quy\n(depth)",
                "0.0654  /  0.271 m  /  94.82%",
                "0.0933  /  3.075 m  /  92.81%",
                "−2.01%",
            ],
            [
                "Marigold s10_e5 (sơ bộ)",
                "Multi-step Diffusion\n(depth)",
                "0.0696  /  0.283 m  /  93.96%",
                "0.1044  /  3.295 m  /  89.57% †",
                "−4.39% †",
            ],
            [
                "DepthFM",
                "Flow Matching\n(depth)",
                "0.0986  /  0.360 m  /  90.14%",
                "0.1830  /  4.101 m  /  69.81%",
                "−20.33%",
            ],
            [
                "Pix2Pix 256 (cGAN+L1)",
                "cGAN supervised NYU\n(metric_depth)",
                "0.2120  /  0.660 m  /  68.72%",
                "0.4418  /  9.144 m  /  35.18%",
                "−33.54%",
            ],
        ],
        col_widths=[2.65, 2.35, 3.00, 3.05, 1.38],
        font_size=10.5,
        header_size=10.5,
        highlight_rows={0, 2},
        muted_rows={3},
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.LEFT,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
        ],
    )
    add_text_box(
        s15,
        0.48,
        6.04,
        12.35,
        0.64,
        text="† Ghi chú minh bạch: Kết quả KITTI của Marigold đang ở mức sơ bộ (1,000 ảnh) — sẽ chạy lại đúng 652 ảnh Eigen Test.\n"
        "Lưu ý: Bảng trên là Aligned Evaluation (Scale/Shift); tốc độ FPS & Peak VRAM sẽ đo chuẩn hóa trên cùng 1 loại GPU ở giai đoạn chốt. Bảng đủ 5 chỉ số xem tại Phụ lục A1.",
        font_size=9.7,
        color=TEXT_MUTED,
    )
    set_notes(
        s15,
        "Bảng tổng hợp sắp xếp đúng theo thứ hạng độ chính xác: DA-V2-Base dẫn đầu AbsRel/delta1; cặp 1-step "
        "Diffusion Lotus-G & Lotus-D bám cực sát (vượt Pix2Pix 3.3-5.2 lần về AbsRel, đặc biệt Lotus-D vô địch "
        "RMSE trên cả 2 tập và bền chuyển miền nhất -2.01%); tiếp theo là Marigold (sơ bộ), DepthFM và Pix2Pix. "
        "Lưu ý học thuật: đây là kết quả Aligned Evaluation phản ánh chất lượng cấu trúc tương đối sau Scale/Shift; "
        "phần FPS & VRAM sẽ được Quang đo chuẩn hóa trên cùng 1 GPU để vẽ Pareto ở giai đoạn chốt.",
    )

    # =========================================================================
    # SLIDE 16: TÀI LIỆU THAM KHẢO
    # =========================================================================
    s16 = add_hust_chrome(prs, "Tài liệu tham khảo", "16", section_tag="TÀI LIỆU THAM KHẢO")
    add_card(
        s16,
        0.45,
        1.08,
        6.10,
        5.55,
        "1. CÁC BÀI BÁO MÔ HÌNH TRIỂN KHAI",
        [
            (
                "Pix2Pix (CVPR 2017): ",
                'Isola et al., "Image-to-Image Translation with Conditional Adversarial Networks" (arXiv:1611.07004).',
            ),
            (
                "Marigold (CVPR 2024): ",
                'Ke et al., "Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation" (arXiv:2312.02145).',
            ),
            (
                "DepthFM (AAAI 2025): ",
                'Gui et al., "DepthFM: Fast Generative Monocular Depth Estimation with Flow Matching" (arXiv:2403.13788).',
            ),
            (
                "Lotus (ICLR 2025): ",
                'He et al., "Lotus: Diffusion-based Visual Foundation Model for High-quality Dense Prediction" (arXiv:2409.18124).',
            ),
            (
                "Depth Anything V2 (NeurIPS 2024): ",
                'Yang et al., "Depth Anything V2" (arXiv:2406.09414).',
            ),
        ],
        accent_color=HUST_RED,
        bg_color=SOFT_PINK,
        title_size=12.5,
        body_size=10.8,
        space_after=9,
    )
    add_card(
        s16,
        6.78,
        1.08,
        6.10,
        5.55,
        "2. BỘ DỮ LIỆU & CHUẨN ĐÁNH GIÁ",
        [
            (
                "NYU Depth v2 (ECCV 2012): ",
                'Silberman et al., "Indoor Segmentation and Support Inference from RGBD Images".',
            ),
            (
                "KITTI Dataset (IJRR 2013): ",
                'Geiger et al., "Vision meets Robotics: The KITTI Dataset".',
            ),
            (
                "Eigen Split & Crop (NeurIPS 2014): ",
                'Eigen et al., "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network".',
            ),
            (
                "Garg Crop (ECCV 2016): ",
                'Garg et al., "Unsupervised CNN for Single View Depth Estimation".',
            ),
            (
                "Scale/Shift & Disparity (TPAMI 2022): ",
                'Ranftl et al., "Towards Robust Monocular Depth Estimation" (MiDaS).',
            ),
        ],
        accent_color=BLUE_ACCENT,
        bg_color=SOFT_GRAY,
        title_size=12.5,
        body_size=10.8,
        space_after=9,
    )
    set_notes(
        s16,
        "Danh mục đúng 5 bài báo mô hình nhóm trực tiếp triển khai cùng 5 bài báo nền tảng về bộ dữ liệu "
        "NYU Depth v2, KITTI và chuẩn đánh giá Eigen/Garg Crop, căn chỉnh Scale/Shift.",
    )

    # =========================================================================
    # SLIDE 17: THANK YOU ! (Official HUST Split Style)
    # =========================================================================
    s17 = prs.slides.add_slide(prs.slide_layouts[6])
    s17.background.fill.solid()
    s17.background.fill.fore_color.rgb = WHITE

    add_rect(s17, 0.0, 0.0, 4.85, 7.5, HUST_RED)
    add_rect(s17, 4.85, 0.0, 0.08, 7.5, HUST_GOLD)
    add_text_box(
        s17,
        0.45,
        2.70,
        3.95,
        1.1,
        text="HUST",
        font_size=60,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s17,
        0.35,
        3.85,
        4.15,
        0.9,
        text="ĐẠI HỌC BÁCH KHOA HÀ NỘI\nHANOI UNIVERSITY OF SCIENCE AND TECHNOLOGY",
        font_size=11,
        bold=True,
        color=RGBColor(0xFD, 0xE6, 0x8A),
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s17,
        0.35,
        6.75,
        4.15,
        0.4,
        text="ONE LOVE. ONE FUTURE.",
        font_size=12,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s17,
        5.4,
        2.65,
        7.4,
        1.0,
        text="THANK YOU !",
        font_size=48,
        bold=True,
        color=HUST_RED,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s17,
        5.4,
        3.85,
        7.4,
        0.65,
        text="Cảm ơn Thầy/Cô và các bạn đã lắng nghe — Nhóm 2 sẵn sàng Q&A",
        font_size=15,
        color=TEXT_DARK,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s17,
        5.4,
        4.70,
        7.4,
        0.40,
        text="GitHub: https://github.com/minhducht239/depth_estimation_project",
        font_size=12,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )
    set_notes(
        s17,
        "Trên đây là toàn bộ báo cáo tiến độ của Nhóm 2. Nhóm em rất mong nhận được góp ý và sẵn sàng trả lời "
        "câu hỏi của Thầy/Cô và các bạn. (Phụ lục A1: bảng đủ 5 chỉ số & thống kê 2,101 ảnh; Phụ lục A2: biểu đồ "
        "đường cong hội tụ Pix2Pix & kiểm định KS-test Drift).",
    )

    # =========================================================================
    # BACKUP SLIDE A1 (SLIDE 18): BẢNG ĐỦ 5 CHỈ SỐ & THỐNG KÊ 2,101 ẢNH
    # =========================================================================
    sa1 = add_hust_chrome(
        prs,
        "Phụ lục A1: Bảng đầy đủ 5 chỉ số (δ₁, δ₂, δ₃) & Thống kê 2,101 ảnh",
        "A1",
        section_tag="PHỤ LỤC Q&A",
        is_backup=True,
        title_size=18.5,
    )
    add_styled_table(
        sa1,
        0.45,
        0.98,
        12.43,
        3.22,
        headers=[
            "Mô hình (aligned)",
            "NYU AbsRel / RMSE",
            "NYU δ₁ / δ₂ / δ₃",
            "KITTI AbsRel / RMSE",
            "KITTI δ₁ / δ₂ / δ₃",
        ],
        rows=[
            [
                "Depth-Anything-V2-Base",
                "0.0576 / 0.286 m",
                "95.89% / 98.79% / 99.61%",
                "0.0847 / 3.605 m",
                "93.46% / 98.87% / 99.69%",
            ],
            [
                "Lotus-G (disparity)",
                "0.0641 / 0.311 m",
                "94.99% / 98.70% / 99.58%",
                "0.0851 / 4.006 m",
                "92.24% / 98.39% / 99.64%",
            ],
            [
                "Lotus-D (depth)",
                "0.0654 / 0.271 m",
                "94.82% / 98.70% / 99.65%",
                "0.0933 / 3.075 m",
                "92.81% / 98.80% / 99.66%",
            ],
            [
                "Marigold s10_e5 (sơ bộ †)",
                "0.0696 / 0.283 m",
                "93.96% / 98.54% / 99.63%",
                "0.1044 / 3.295 m †",
                "89.57% / 98.12% / 99.43% †",
            ],
            [
                "DepthFM (depth)",
                "0.0986 / 0.360 m",
                "90.14% / 97.57% / 99.24%",
                "0.1830 / 4.101 m",
                "69.81% / 90.82% / 96.54%",
            ],
            [
                "Pix2Pix 256 (cGAN+L1)",
                "0.2120 / 0.660 m",
                "68.72% / 90.30% / 96.91%",
                "0.4418 / 9.144 m",
                "35.18% / 64.96% / 83.90%",
            ],
        ],
        col_widths=[2.70, 2.15, 2.75, 2.15, 2.68],
        font_size=9.5,
        header_size=9.8,
        muted_rows={3},
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
        ],
        header_color=SLATE_HEADER,
    )
    add_text_box(
        sa1,
        0.45,
        4.30,
        12.43,
        0.30,
        text="Thống kê phân bố độ sâu thực đo trên toàn bộ 2,101 ảnh:",
        font_size=10.5,
        bold=True,
        color=SLATE_HEADER,
    )
    add_styled_table(
        sa1,
        0.45,
        4.62,
        12.43,
        2.12,
        headers=[
            "Tập con dữ liệu",
            "Số ảnh",
            "Min – Max (m)",
            "Mean ± Std (m)",
            "Median / p95 (m)",
            "Mật độ hợp lệ",
        ],
        rows=[
            [
                "NYU train_715 / val_80",
                "715 / 80",
                "0.713 – 9.991",
                "2.819±0.838 / 3.048±0.983",
                "2.753 / 4.447",
                "100.00% (Eigen)",
            ],
            [
                "NYU test (654) / abl_100",
                "654 / 100",
                "0.713 – 9.987",
                "2.740±0.768 / 2.695±0.730",
                "2.660 / 4.408",
                "100.00% (<1.6% lệch)",
            ],
            [
                "KITTI Eigen Test (5 cỡ ảnh)",
                "652",
                "2.012 – 79.996",
                "15.672 ± 2.899",
                "11.810 / 39.620",
                "15.28% full / 26.79% Garg",
            ],
        ],
        col_widths=[2.65, 1.25, 1.85, 2.75, 1.95, 1.98],
        font_size=9.4,
        header_size=9.6,
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
        ],
        header_color=SLATE_HEADER,
    )
    set_notes(
        sa1,
        "Phụ lục A1 dùng khi giảng viên hỏi chi tiết chỉ số delta2, delta3 hoặc thống kê phân vị p95, độ lệch chuẩn "
        "của 2,101 ảnh NYU và KITTI.",
    )

    # =========================================================================
    # BACKUP SLIDE A2 (SLIDE 19): BIỂU ĐỒ HỘI TỤ PIX2PIX & KIỂM ĐỊNH KS-TEST
    # =========================================================================
    sa2 = add_hust_chrome(
        prs,
        "Phụ lục A2: Đường cong hội tụ Pix2Pix & Kiểm định KS-Test",
        "A2",
        section_tag="PHỤ LỤC Q&A",
        is_backup=True,
        title_size=18.5,
    )
    curves_img = RESULTS_DIR / "pix2pix_training_curves.png"
    drift_img = MONITOR_DIR / "drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png"

    add_rect(sa2, 0.45, 1.00, 6.20, 4.90, WHITE, line_color=BORDER_GRAY, rounded=True)
    if curves_img.exists():
        add_picture_fit(sa2, curves_img, 0.55, 1.10, 6.00, 4.30)
    add_text_box(
        sa2,
        0.55,
        5.45,
        6.00,
        0.38,
        text="Đường cong học tập Pix2Pix: L1-only bão hòa sớm ep 25 vs cGAN+L1 ep 170",
        font_size=9.5,
        bold=True,
        color=SLATE_HEADER,
        align=PP_ALIGN.CENTER,
    )

    add_rect(sa2, 6.83, 1.00, 6.05, 4.90, WHITE, line_color=BORDER_GRAY, rounded=True)
    if drift_img.exists():
        add_picture_fit(sa2, drift_img, 6.93, 1.10, 5.85, 4.30)
    add_text_box(
        sa2,
        6.93,
        5.45,
        5.85,
        0.38,
        text="KS-test 2 mẫu (200 NYU vs 200 KITTI): 11/11 đặc trưng drift (p < 0.002)",
        font_size=9.5,
        bold=True,
        color=SLATE_HEADER,
        align=PP_ALIGN.CENTER,
    )
    add_rect(sa2, 0.45, 6.04, 12.43, 0.66, SOFT_GRAY, line_color=SLATE_HEADER, rounded=True)
    add_text_box(
        sa2,
        0.65,
        6.12,
        12.05,
        0.52,
        text="Bổ sung minh chứng trực quan cho Slide 10 (vai trò điều chuẩn cấu trúc của PatchGAN) & Slide 11 (Covariate Shift và Prediction Collapse kẹt 2.58 ± 0.24 m trên KITTI).",
        font_size=10.5,
        bold=True,
        color=SLATE_HEADER,
    )
    set_notes(
        sa2,
        "Phụ lục A2 lưu 2 biểu đồ định lượng chi tiết của Pix2Pix (đường cong validation ep 25 vs ep 170 và "
        "phân bố kiểm định KS-test 11 đặc trưng NYU vs KITTI) để chiếu ngay khi giảng viên hỏi sâu.",
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(
        f"[OK] Saved {len(prs.slides)}-slide balanced HUST presentation -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)"
    )
    return OUT_PPTX


if __name__ == "__main__":
    build_presentation()
