"""Generate HUST-branded Group 2 Progress Presentation (.pptx).

Produces `reports/Bao_cao_Tien_do_Nhom_2_HUST.pptx` (19 uncluttered widescreen
16:9 main slides + 3 Backup Q&A slides = 22 slides total) styled with official
HUST crimson/gold branding, strictly matching every number in Speaker Scripts
(embedded into PowerPoint Presenter Notes) with visual tables, charts, or KPIs.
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
ASSETS_DIR = PROJECT_ROOT / "reports" / "assets"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
MONITOR_DIR = PROJECT_ROOT / "monitoring" / "reports"
OUT_PPTX = PROJECT_ROOT / "reports" / "Bao_cao_Tien_do_Nhom_2_HUST.pptx"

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
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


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
        lines = text.split("\n")
        for idx, line in enumerate(lines):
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
    subtitle_tag: str = "",
    is_backup: bool = False,
    title_size: float = 20,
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
        slide, 0.45, 0.15, 10.25, 0.52, text=title, font_size=title_size, bold=True, color=WHITE
    )
    if subtitle_tag:
        add_text_box(
            slide,
            10.60,
            0.22,
            2.35,
            0.40,
            text=subtitle_tag,
            font_size=10.5,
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
    title_size: float = 13,
    body_size: float = 11.2,
    space_after: float = 4,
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
):
    add_rect(slide, left, top, width, height, bg_color, line_color=accent_color, rounded=True)
    add_rect(slide, left, top, 0.10, height, accent_color)
    add_text_box(
        slide,
        left + 0.20,
        top + 0.10,
        width - 0.28,
        0.30,
        text=label,
        font_size=10.5,
        bold=True,
        color=accent_color,
    )
    add_text_box(
        slide,
        left + 0.20,
        top + 0.36,
        width - 0.28,
        0.46,
        text=big_value,
        font_size=18,
        bold=True,
        color=TEXT_DARK,
    )
    add_text_box(
        slide,
        left + 0.20,
        top + 0.80,
        width - 0.28,
        height - 0.86,
        text=subtitle,
        font_size=10.2,
        bold=False,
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
        "'Ước lượng ảnh độ sâu từ ảnh màu RGB bằng mô hình tạo sinh'. Bài trình bày gồm 3 phần: "
        "(1) tóm tắt đề tài kèm giải đáp đủ 6 góp ý từ buổi đầu; (2) phân công chi tiết từng thành viên; "
        "và (3) các kết quả thực nghiệm nhóm đã hoàn thành tính đến hiện tại.",
    )

    # =========================================================================
    # SLIDE 2: ĐẶT VẤN ĐỀ & MỤC TIÊU ĐỀ TÀI (Tóm tắt Slide 3–5 buổi đầu)
    # =========================================================================
    s2 = add_hust_chrome(prs, "Đặt vấn đề & Mục tiêu đề tài", "2", subtitle_tag="TÓM TẮT BUỔI 1")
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
        title_size=13.5,
        body_size=12,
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
        title_size=13.5,
        body_size=12,
        space_after=10,
    )
    set_notes(
        s2,
        "Tóm tắt nhanh nội dung buổi 1: bài toán của nhóm là ước lượng bản đồ độ sâu dày đặc từ một ảnh "
        "RGB đơn. Khi chiếu cảnh 3D xuống ảnh 2D, chiều sâu Z bị mất nên đây là bài toán ngược đặt không "
        "chuẩn (ill-posed) và có bất định thang đo (scale ambiguity) — đòi hỏi mô hình phải học ngữ cảnh "
        "như phối cảnh, kích thước, bóng đổ và che khuất. Nhóm tiếp cận theo hướng sinh ảnh có điều kiện "
        "để tận dụng tri thức thị giác từ các mô hình lớn như Stable Diffusion, hướng tới 4 mục tiêu ở cột phải.",
    )

    # =========================================================================
    # SLIDE 3: TÓM TẮT 4 GIẢI PHÁP & LÝ DO CHỌN 2 MÔ HÌNH DIFFUSION
    # =========================================================================
    s3 = add_hust_chrome(
        prs, "Tóm tắt 4 Giải pháp & Lý do chọn 2 mô hình Diffusion", "3", subtitle_tag="GÓP Ý 1 / 6"
    )
    sol_cards = [
        (
            "1. Pix2Pix (cGAN — Đức)",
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
            "2. Marigold (Multi-step — Mạnh)",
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
            "3. DepthFM (ODE — Quang)",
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
            "4. Lotus (1-step — Hương)",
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

    # Bottom highlight strip answering "Why 2 Diffusion models?" with exact KPI callout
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
    # Right KPI callout box right inside the strip so speaker's numbers are visible!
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
        text="(Chi tiết bảng ablation ở Slide 16 & Phụ lục A2)",
        font_size=8.8,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )
    set_notes(
        s3,
        "Tóm tắt 4 giải pháp đã nêu buổi đầu (nhóm đã tách rõ thành 4 cơ chế và sửa lỗi chính tả depth map): "
        "Pix2Pix dùng U-Net và PatchGAN 70x70 học có giám sát; Marigold dùng Latent Diffusion lặp 10-50 bước "
        "dự đoán nhiễu epsilon; DepthFM dùng Flow Matching theo quỹ đạo thẳng ODE trong 2-4 bước; còn Lotus "
        "rút gọn Latent Diffusion xuống 1 bước dự đoán trực tiếp đích sạch x0 kèm detail preserver.\n"
        "Đây cũng trả lời góp ý tại sao chọn cả 2 mô hình Diffusion: như hộp KPI ở góc phải dưới, khi ép xuống "
        "1 bước thì Marigold sụp còn 47.2% trong khi Lotus đạt ngay 95.0%, đồng thời cặp Lotus-G và Lotus-D "
        "cho phép đối chứng trực tiếp tính tạo sinh với hồi quy.",
    )

    # =========================================================================
    # SLIDE 4: ĐIỂM MẠNH / YẾU SÁT BÀI TOÁN RGB → DEPTH (gắn citation 4 paper)
    # =========================================================================
    s4 = add_hust_chrome(
        prs,
        "Điểm mạnh / yếu điều chỉnh sát bài toán RGB → Depth",
        "4",
        subtitle_tag="GÓP Ý 2 & 3 / 6",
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
        text="→ Cơ sở: Tổng hợp cơ chế từ 4 bài báo gốc (CVPR'17, CVPR'24, AAAI'25, ICLR'25) & kiểm chứng thực nghiệm Nhóm 2 tại Slides 10–16.",
        font_size=10.8,
        bold=True,
        color=GREEN_TXT,
    )
    set_notes(
        s4,
        "Tiếp thu góp ý thứ 2 và thứ 3 của Thầy/Cô, nhóm đã viết lại bảng mạnh-yếu bám sát đặc thù bài toán "
        "ước lượng độ sâu, dựa trên cơ chế của 4 bài báo gốc (trích dẫn ngay cột 1) và kiểm chứng bằng thực "
        "nghiệm ở phần sau: Pix2Pix (Isola et al., CVPR'17) mạnh học trực tiếp độ sâu mét và sắc biên hơn L1, "
        "nhưng vì học có giám sát theo cặp nên phụ thuộc miền train; DepthFM (Gui et al., AAAI'25) rút ngắn "
        "bước nhờ quỹ đạo thẳng ODE nhưng vẫn xuất affine-invariant và nhạy cấu hình bước ODE cùng tỷ lệ ảnh "
        "(nhóm đang tối ưu thêm cho KITTI); Lotus (He et al., ICLR'25) đột phá 1 bước x0-prediction với Lotus-D "
        "ổn định hơn Lotus-G, nhưng bản dùng disparity (1/d) dễ khuếch đại nhiễu vùng xa lên RMSE; còn Marigold "
        "(Ke et al., CVPR'24) chi tiết nhưng tốn độ trễ lớn do lặp nhiều bước và ensemble. Toàn bộ nhận định "
        "này sẽ được chứng minh trực tiếp bằng số liệu tại Slides 10-16.",
    )

    # =========================================================================
    # SLIDE 5: LÝ DO CHỌN 3 BỘ DỮ LIỆU & KHÁC BIỆT CỐT LÕI
    # =========================================================================
    s5 = add_hust_chrome(
        prs, "Lý do chọn 3 Bộ dữ liệu — Khác biệt cốt lõi", "5", subtitle_tag="GÓP Ý 4 / 6"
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
        "Giải đáp góp ý tại sao chọn 3 bộ dữ liệu và chúng khác gì nhau: 3 tập đảm nhiệm 3 vai trò hoàn toàn "
        "không trùng lặp. NYU Depth v2 đo bằng Kinect trong nhà có nhãn dày đặc 100%, tầm gần 0.7-10 m "
        "(trung bình 2.74 m), tỷ lệ 4:3, dùng để train có giám sát Pix2Pix và đánh giá in-domain. Ngược lại, "
        "KITTI Eigen Test (652 ảnh) đo bằng LiDAR ngoài trời có tầm xa gấp 5.7 lần (2-80 m, trung bình 15.67 m), "
        "khung hình siêu rộng 3.31:1 và rất thưa với 84.7% pixel khuyết — đây là bài kiểm tra khắt khe cho "
        "zero-shot cross-domain. Cuối cùng real_photos/ kiểm chứng in-the-wild và dựng Demo 3D.",
    )

    # =========================================================================
    # SLIDE 6: CÔNG CỤ TRIỂN KHAI & CHUẨN ĐÁNH GIÁ CÔNG BẰNG
    # =========================================================================
    s6 = add_hust_chrome(
        prs, "Công cụ triển khai & Chuẩn đánh giá công bằng", "6", subtitle_tag="GÓP Ý 5 & 6 / 6"
    )
    add_card(
        s6,
        0.45,
        1.05,
        6.20,
        5.60,
        "HỆ SINH THÁI CÔNG CỤ (CHỌN ĐÚNG MỤC ĐÍCH)",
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
                "Colab Pro CLI, Hydra, Pytest, Docker, ONNX, Gradio: ",
                "Đảm bảo 4 thành viên làm việc độc lập nhưng tái lập 100% và triển khai Demo 3D.",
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
        "Về góp ý công cụ, nhóm lựa chọn theo đúng mục đích kỹ thuật: PyTorch + AMP FP16 (tính toán hỗn hợp "
        "16-bit giảm VRAM, tăng tốc ~2 lần) để tự cài đặt Pix2Pix và suy luận thống nhất; diffusers, transformers "
        "và repo chính thức CompVis/depth-fm giữ đúng trọng số paper gốc; h5py và OpenCV xử lý chuẩn float32/uint16 "
        "không mất độ chính xác; cùng Colab Pro CLI, Hydra, Pytest, ONNX để tái lập 100%.\n"
        "Để chấm công bằng 5 mô hình, nhóm áp dụng 3 chuẩn cột phải: Eigen Crop bỏ viền lệch trục Kinect, "
        "Garg Crop bỏ ~40% bầu trời trống LiDAR nâng tỷ lệ điểm hợp lệ từ 15.3% lên 26.8%, và căn chỉnh "
        "Scale/Shift (s > 0) đưa cả depth tương đối lẫn thị sai nghịch đảo disparity (1/d) về cùng hệ mét.",
    )

    # =========================================================================
    # SLIDE 7: Ý NGHĨA & LÝ DO DÙNG ĐỒNG THỜI CÁC CHỈ SỐ ĐÁNH GIÁ
    # =========================================================================
    s7 = add_hust_chrome(
        prs, "Ý nghĩa & Lý do dùng đồng thời các chỉ số đánh giá", "7", subtitle_tag="GÓP Ý 6 / 6"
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
        "Lý do nhóm dùng đồng thời nhiều thang đo vì mỗi chỉ số bắt một loại lỗi riêng: AbsRel chia cho "
        "khoảng cách thật d nên công bằng gần-xa — như ví dụ trên bảng, sai 0.5 m ở 1 m là lỗi nặng 50%, "
        "nhưng ở 50 m chỉ là 1%; RMSE bình phương sai số nên phạt rất nặng các ngoại lai vùng xa (outliers); "
        "bộ ngưỡng delta1, delta2, delta3 đo trực tiếp phần trăm diện tích ảnh đạt chuẩn (<25%, <56%, <95%) "
        "để không bị vài phần trăm pixel gương/kính kéo lệch trung bình; còn Latency/VRAM và 3D Point Cloud "
        "kiểm chứng tốc độ thực tế cùng lỗi hình học như cong tường hay flying pixels ở biên.",
    )

    # =========================================================================
    # SLIDE 8: PHÂN CÔNG CHI TIẾT & TIẾN ĐỘ TỪNG THÀNH VIÊN
    # =========================================================================
    s8 = add_hust_chrome(
        prs, "Phân công chi tiết & Tiến độ từng thành viên", "8", subtitle_tag="TRỌNG TÂM TIẾN ĐỘ"
    )
    add_styled_table(
        s8,
        0.45,
        1.05,
        12.43,
        5.55,
        headers=[
            "Thành viên (MSSV)",
            "Mô hình phụ trách",
            "Nhiệm vụ kỹ thuật & Sản phẩm bàn giao",
            "Tiến độ",
        ],
        rows=[
            [
                "Hoàng Trần Minh Đức\n(20250792E)",
                "Pix2Pix\n(Conditional GAN)",
                "• Pipeline dữ liệu chung NYU & KITTI + script chấm chuẩn eval/evaluate.py\n• Train Pix2Pix + 2 Ablation (L1-only, 512) + phân tích KS-test Drift\n• Hạ tầng Repo, CI/CD, Docker, ONNX (2.34×) & Demo Gradio 3D",
                "~85%\n(Còn Demo 3D)",
            ],
            [
                "Phạm Đặng Mai Hương\n(20251084E)",
                "Lotus (G & D)\n+ Depth Anything V2",
                "• Benchmark đầy đủ Lotus-G, Lotus-D & DA-V2 trên NYU (654) & KITTI (652)\n• Viết báo cáo phân tích benchmark aligned & sửa lỗi disparity DA-V2\n• Ablation Lotus-G (ens=5) trên 100 ảnh & biên tập Slide cuối kỳ",
                "~85%\n(Còn Ablation\nens=5)",
            ],
            [
                "Nguyễn Đức Quang\n(20250756E)",
                "DepthFM\n(Flow Matching)",
                "• Benchmark đầy đủ DepthFM trên NYU (654) & KITTI (652) (depthfm.csv)\n• Ablation số bước & ensemble trên 100 ảnh + kiểm tra tỷ lệ ảnh KITTI\n• Chuẩn hóa đo FPS/Latency/VRAM cùng 1 GPU & viết eval/visualize.py",
                "~70%\n(Xong benchmark\nchính)",
            ],
            [
                "Phạm Đức Mạnh\n(20225361)",
                "Marigold\n(Multi-step Diffusion)",
                "• Benchmark Marigold (s10_e5) trên NYU (654) & KITTI (đang rà lại đúng 652 ảnh)\n• Ablation 6 cấu hình steps ∈ {1,4,10,50}, ens ∈ {1,5,10} (nyu_ablation_100)\n• Thu thập 10–15 ảnh real_photos/ & vẽ biểu đồ Pareto",
                "Đang hoàn thiện\n(Rà KITTI 652 &\nreal_photos)",
            ],
        ],
        col_widths=[2.55, 2.25, 5.73, 1.90],
        font_size=10.5,
        header_size=11.0,
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER],
    )
    set_notes(
        s8,
        "Khắc phục góp ý bảng phân công buổi đầu, nhóm đã tách rạch ròi đầu mối từng mô hình đi kèm hạ tầng chung: "
        "Em (Đức - 20250792E) phụ trách Pix2Pix, dữ liệu, script chấm chung và MLOps — đạt ~85%, còn app Demo 3D. "
        "Bạn Hương (20251084E) phụ trách Lotus-G/D và Baseline Depth Anything V2 — đạt ~85%, đã xong toàn bộ benchmark "
        "chính NYU & KITTI kèm báo cáo. Bạn Quang (20250756E) phụ trách DepthFM, chuẩn hóa GPU và trực quan hóa — "
        "đạt ~70%, đã xong benchmark chính NYU & KITTI. Bạn Mạnh (20225361) phụ trách Marigold, ảnh thực tế và Pareto — "
        "đã có số liệu sơ bộ NYU và 6 điểm ablation, hiện đang chạy lại đúng chuẩn 652 ảnh KITTI.",
    )

    # =========================================================================
    # SLIDE 9: KẾT QUẢ 1 — PIPELINE DỮ LIỆU & ĐÁNH GIÁ CHUNG (Đức)
    # =========================================================================
    s9 = add_hust_chrome(
        prs,
        "Kết quả 1: Pipeline dữ liệu & Hệ thống đánh giá chung",
        "9",
        subtitle_tag="ĐỨC — 20250792E",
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
                "4. Data Contract & eval/evaluate.py: ",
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
        "Đi sâu vào kết quả đã thực hiện: đầu tiên về dữ liệu và đánh giá, em đã xử lý 4 bài toán cốt lõi. "
        "Thứ nhất, chuyển vị mảng HDF5 h5py sửa lỗi xoay 90 độ của NYU, kiểm chứng trực quan như hình bên phải "
        "ảnh RGB và bản đồ độ sâu đứng thẳng, khớp từng pixel. Thứ hai, tách riêng 715 train / 80 val nội bộ "
        "để chống rò rỉ dữ liệu test (data leakage), giữ nguyên 654 ảnh test sạch 100%. Thứ ba, chuẩn hóa 652 ảnh "
        "KITTI (uint16 / 256.0), lọc 84.7% pixel trống và xử lý đủ 5 kích thước camera. Cuối cùng, chuẩn hóa "
        "Data Contract giúp cả 4 thành viên chấm chung 1 script evaluate.py.",
    )

    # =========================================================================
    # SLIDE 10: KẾT QUẢ 2A — HUẤN LUYỆN & 2 ABLATION PIX2PIX: BẢNG SỐ LIỆU
    # =========================================================================
    s10 = add_hust_chrome(
        prs,
        "Kết quả 2A: Huấn luyện & Ablation Pix2Pix — Bảng số liệu",
        "10",
        subtitle_tag="ĐỨC — 20250792E",
    )
    add_styled_table(
        s10,
        0.45,
        1.08,
        12.43,
        2.75,
        headers=[
            "Cấu hình Pix2Pix\n(NVIDIA L4, AMP FP16)",
            "NYU Test direct\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
            "NYU Test aligned\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
            "KITTI aligned (652)\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
        ],
        rows=[
            [
                "pix2pix_nyu_256\n(cGAN + L1, 54.4M)",
                "0.2846  /  0.923 m  /  52.3%",
                "0.2120  /  0.660 m  /  68.7%",
                "0.4418  /  9.144 m  /  35.2%",
            ],
            [
                "pix2pix_nyu_256_l1only\n(L1-only, 54.4M)",
                "0.3033  /  0.975 m  /  48.9%",
                "0.2140  /  0.664 m  /  67.6%",
                "0.4419  /  9.233 m  /  34.8%",
            ],
            [
                "pix2pix_nyu_512\n(cGAN + L1, 67.0M)",
                "0.2878  /  0.949 m  /  50.2%",
                "0.2159  /  0.673 m  /  68.2%",
                "0.4682  /  9.444 m  /  32.3%",
            ],
        ],
        col_widths=[3.25, 3.06, 3.06, 3.06],
        font_size=11.5,
        header_size=11.0,
        highlight_rows={0},
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )
    add_card(
        s10,
        0.45,
        4.10,
        6.05,
        2.45,
        "ABLATION 1: VAI TRÒ CỦA PATCHGAN (cGAN+L1 vs L1-only)",
        [
            (
                "Giảm 6.2% AbsRel direct: ",
                "Từ 0.3033 xuống 0.2846; tăng +3.4% δ₁ (48.9% → 52.3%) và giảm RMSE 0.975 → 0.923 m.",
            ),
            (
                "Ý nghĩa: ",
                "Nhánh PatchGAN 70×70 (2.77M) ép cấu trúc cục bộ trung thực hơn hẳn hồi quy L1 thuần.",
            ),
        ],
        accent_color=HUST_RED,
        bg_color=SOFT_PINK,
        title_size=12,
        body_size=11.5,
        space_after=8,
    )
    add_card(
        s10,
        6.83,
        4.10,
        6.05,
        2.45,
        "ABLATION 2: ĐỘ PHÂN GIẢI 256×256 vs 512×512",
        [
            (
                "Quá khớp nhẹ ở 512×512: ",
                "Tăng tham số lên 67.0M (+23%) trên tập train nhỏ 715 ảnh làm aligned AbsRel tăng nhẹ (0.2120 → 0.2159).",
            ),
            (
                "Kết luận chọn cấu hình: ",
                "pix2pix_nyu_256 (cGAN+L1) tối ưu nhất cả in-domain lẫn cross-domain.",
            ),
        ],
        accent_color=BLUE_ACCENT,
        bg_color=SOFT_GRAY,
        title_size=12,
        body_size=11.5,
        space_after=8,
    )
    set_notes(
        s10,
        "Với Phương án 1 Pix2Pix, em tự cài đặt U-Net Generator (54.4M tham số ở 256, 67.0M ở 512) kết hợp "
        "PatchGAN 70x70 (2.77M) và train đủ 3 cấu hình trên GPU NVIDIA L4. Như bảng số liệu phía trên, "
        "pix2pix_nyu_256 (cGAN+L1) tốt nhất ở tất cả các cột: so với L1-only, nhánh PatchGAN giảm 6.2% AbsRel "
        "direct (0.3033 xuống 0.2846) và tăng +3.4% delta1 (48.9% lên 52.3%); còn nâng lên 512 trên 715 ảnh "
        "train gây quá khớp nhẹ khiến độ chính xác thấp hơn bản 256.",
    )

    # =========================================================================
    # SLIDE 11: KẾT QUẢ 2B — ĐƯỜNG CONG HỌC TẬP & ĐIỀU CHUẨN PATCHGAN
    # =========================================================================
    s11 = add_hust_chrome(
        prs,
        "Kết quả 2B: Đường cong học tập & Vai trò điều chuẩn PatchGAN",
        "11",
        subtitle_tag="ĐỨC — 20250792E",
    )
    curves_img = RESULTS_DIR / "pix2pix_training_curves.png"
    add_rect(s11, 0.45, 1.00, 12.43, 4.18, WHITE, line_color=BORDER_GRAY, rounded=True)
    if curves_img.exists():
        add_picture_fit(s11, curves_img, 0.58, 1.08, 12.17, 4.02)

    add_kpi_box(
        s11,
        0.45,
        5.32,
        6.05,
        1.38,
        "VAI TRÒ ĐIỀU CHUẨN CẤU TRÚC CỦA PATCHGAN",
        "Epoch 25 (L1-only)  →  Epoch 170 (cGAN+L1)",
        "L1-only bão hòa sớm ở epoch 25 thành mảng mờ; cGAN+L1 tiếp tục tối ưu đến epoch 170 (18.1 phút).",
        accent_color=HUST_RED,
        bg_color=SOFT_PINK,
    )
    add_kpi_box(
        s11,
        6.83,
        5.32,
        6.05,
        1.38,
        "CHI PHÍ HUẤN LUYỆN 512×512 TRÊN 715 ẢNH",
        "41.1 phút (gấp 2.3×) — Best Val Epoch 105",
        "Tăng gấp 4× diện tích ảnh & +23% tham số nhưng không cải thiện độ chính xác trên tập test.",
        accent_color=AMBER_TXT,
        bg_color=AMBER_BG,
    )
    set_notes(
        s11,
        "Nguyên nhân đằng sau kết quả bảng vừa rồi thể hiện rất rõ trên đường cong học tập này: đường L1-only "
        "tuy train loss giảm sâu nhưng chạm đáy validation ngay từ epoch 25 rồi chững lại vì chỉ học trung bình "
        "mờ. Trong khi đó nhánh đối kháng PatchGAN đóng vai trò điều chuẩn cấu trúc, giúp cGAN+L1 (256) tiếp tục "
        "tiến bộ tới tận epoch 170 chỉ trong 18.1 phút. Còn bản 512 tốn 41.1 phút (gấp 2.3 lần) nhưng dừng ở "
        "epoch 105 và không thắng được bản 256.",
    )

    # =========================================================================
    # SLIDE 12: KẾT QUẢ 3A — ĐỊNH TÍNH PIX2PIX TRÊN NYU TEST
    # =========================================================================
    s12 = add_hust_chrome(
        prs,
        "Kết quả 3A: Đánh giá định tính Pix2Pix trên NYU Test",
        "12",
        subtitle_tag="ĐỨC — 20250792E",
    )
    qual_img = RESULTS_DIR / "pix2pix_qualitative_comparison.png"
    add_rect(s12, 0.45, 1.00, 12.43, 4.35, WHITE, line_color=BORDER_GRAY, rounded=True)
    if qual_img.exists():
        add_picture_fit(s12, qual_img, 0.55, 1.06, 12.23, 4.23)

    add_card(
        s12,
        0.45,
        5.46,
        6.05,
        1.26,
        "cGAN+L1 SẮC BIÊN vs L1-only NHÒE BIÊN (OVER-SMOOTHING)",
        [
            (
                "Phòng chuẩn (#00554, #00972): ",
                "cGAN+L1 giữ rõ lưng ghế, khung cửa, đạt direct AbsRel 0.10–0.15; L1-only bị hòa mờ.",
            ),
        ],
        accent_color=GREEN_TXT,
        bg_color=GREEN_BG,
        title_size=11.0,
        body_size=10.5,
        space_after=2,
    )
    add_card(
        s12,
        6.83,
        5.46,
        6.05,
        1.26,
        "CA LỖI ĐIỂN HÌNH CỦA MÔ HÌNH HỌC TỪ ĐẦU",
        [
            (
                "Ngược sáng & phản xạ (#00188): ",
                "Cửa sổ chói sáng và bề mặt tối mất kết cấu dễ gây sai độ sâu cục bộ.",
            ),
        ],
        accent_color=AMBER_TXT,
        bg_color=AMBER_BG,
        title_size=11.0,
        body_size=10.5,
        space_after=2,
    )
    set_notes(
        s12,
        "Kiểm chứng bằng hình ảnh trực quan trên 4 ảnh NYU Test: cột L1-only bị nhòe biên (over-smoothing) "
        "rất nặng — lưng ghế, khung cửa và giá sách hòa mờ vào nền; trong khi cGAN+L1 (256) giữ được đường biên "
        "sắc nét, đạt direct AbsRel chỉ 0.10-0.15 ở các cảnh phòng tiêu chuẩn như #00554 và #00972. Các ca lỗi "
        "chủ yếu rơi vào cửa sổ ngược sáng mạnh (#00188) và bề mặt tối phản xạ.",
    )

    # =========================================================================
    # SLIDE 13: KẾT QUẢ 3B — CROSS-DOMAIN KITTI & KIỂM ĐỊNH KS-TEST
    # =========================================================================
    s13 = add_hust_chrome(
        prs,
        "Kết quả 3B: Cross-Domain Shift (NYU → KITTI) & KS-Test",
        "13",
        subtitle_tag="ĐỨC — 20250792E",
    )
    kitti_img = RESULTS_DIR / "pix2pix_kitti_cross_domain.png"
    drift_img = MONITOR_DIR / "drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png"

    add_rect(s13, 0.45, 1.00, 6.25, 4.10, WHITE, line_color=BORDER_GRAY, rounded=True)
    if kitti_img.exists():
        add_picture_fit(s13, kitti_img, 0.55, 1.08, 6.05, 3.62)
    add_text_box(
        s13,
        0.55,
        4.74,
        6.05,
        0.30,
        text="Ảnh KITTI (cửa sổ trượt ngang trộn mượt cosine giữ nguyên tỷ lệ 3.31:1)",
        font_size=9.5,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    add_rect(s13, 6.88, 1.00, 6.00, 4.10, WHITE, line_color=BORDER_GRAY, rounded=True)
    if drift_img.exists():
        add_picture_fit(s13, drift_img, 6.98, 1.08, 5.80, 3.62)
    add_text_box(
        s13,
        6.98,
        4.74,
        5.80,
        0.30,
        text="Kiểm định KS-test 2 mẫu trên 200 ảnh NYU vs 200 ảnh KITTI",
        font_size=9.5,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    # 3 crisp KPI boxes right below matching spoken numbers
    add_kpi_box(
        s13,
        0.45,
        5.26,
        3.95,
        1.44,
        "COVARIATE SHIFT (KS-TEST)",
        "11 / 11 đặc trưng drift",
        "Tất cả đặc trưng RGB & hình học lệch mạnh (p < 0.002).",
        accent_color=HUST_RED,
        bg_color=SOFT_PINK,
    )
    add_kpi_box(
        s13,
        4.68,
        5.26,
        4.00,
        1.44,
        "PREDICTION COLLAPSE",
        "Kẹt quanh 2.58 ± 0.24 m",
        "Không vươn tới 80 m; nhận nhầm bầu trời sáng thành trần nhà gần.",
        accent_color=AMBER_TXT,
        bg_color=AMBER_BG,
    )
    add_kpi_box(
        s13,
        8.96,
        5.26,
        3.92,
        1.44,
        "ĐỘ TỤT CHÍNH XÁC CROSS-DOMAIN",
        "δ₁: 68.7%  →  35.2%",
        "Chứng minh điểm yếu khóa miền của cGAN supervised từ đầu.",
        accent_color=BLUE_ACCENT,
        bg_color=SOFT_GRAY,
    )
    set_notes(
        s13,
        "Khi đưa Pix2Pix sang chạy cross-domain trên KITTI, dù em đã áp dụng cửa sổ trượt ngang trộn mượt "
        "cosine để loại bỏ lỗi ép méo tỷ lệ 3.31:1, delta1 vẫn sụp từ 68.7% xuống 35.2%. Để chứng minh định lượng "
        "nguyên nhân, em chạy kiểm định thống kê Kolmogorov-Smirnov (KS-test) 2 mẫu trên 200 ảnh NYU và 200 ảnh "
        "KITTI như biểu đồ bên phải: cả 11/11 đặc trưng đều dịch chuyển mạnh (p < 0.002) — Covariate Shift — "
        "khiến đầu ra Pix2Pix bị sụp đổ phân phối (Prediction Collapse), kẹt quanh 2.58 +/- 0.24 m thay vì vươn "
        "tới 80 m và nhận nhầm bầu trời sáng thành trần nhà gần.",
    )

    # =========================================================================
    # SLIDE 14: KẾT QUẢ 4 — BENCHMARK DEPTHFM (Quang)
    # =========================================================================
    s14 = add_hust_chrome(
        prs, "Kết quả 4: Benchmark DepthFM — Flow Matching", "14", subtitle_tag="QUANG — 20250756E"
    )
    add_styled_table(
        s14,
        0.45,
        1.12,
        12.43,
        2.10,
        headers=[
            "Bộ dữ liệu đánh giá",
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
        col_widths=[3.85, 1.55, 1.65, 1.78, 1.80, 1.80],
        font_size=12.5,
        header_size=11.5,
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
                    "Kiểm tra lại giữ nguyên tỷ lệ khung hình & đo chuẩn hóa cùng 1 GPU.",
                ),
            ],
        ),
    ]
    for idx, (dtitle, dcol, dbg, dbul) in enumerate(dfm_cards):
        add_card(
            s14,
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
        s14,
        "Tiếp theo là phần triển khai DepthFM (Flow Matching) của bạn Quang (20250756E). Flow Matching học "
        "trường vận tốc đi theo quỹ đạo thẳng ODE giúp sinh độ sâu nhanh trong vài bước. Trên 654 ảnh NYU Test, "
        "DepthFM đạt AbsRel = 0.0986, RMSE = 0.360 m và delta1 = 90.14% — thấp hơn Pix2Pix 2.15 lần về AbsRel. "
        "Sang 652 ảnh KITTI ngoài trời, mô hình đạt delta1 = 69.81% (tụt -20.33% so với NYU). Ở vòng Ablation "
        "tiếp theo, bạn Quang sẽ khảo sát số bước steps và kiểm tra cách giữ nguyên tỷ lệ khung hình rộng trên KITTI.",
    )

    # =========================================================================
    # SLIDE 15: KẾT QUẢ 5A — BẢNG ĐỐI CHIẾU TỔNG HỢP TOÀN NHÓM (3 chỉ số gọn)
    # =========================================================================
    s15 = add_hust_chrome(
        prs,
        "Kết quả 5A: Bảng đối chiếu tổng hợp toàn nhóm (NYU & KITTI)",
        "15",
        subtitle_tag="HƯƠNG, QUANG, ĐỨC",
    )
    add_styled_table(
        s15,
        0.45,
        1.05,
        12.43,
        4.95,
        headers=[
            "Mô hình (Phụ trách)",
            "Cơ chế (output_space)",
            "NYU Test (654)\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
            "KITTI Test (652)\nAbsRel ↓ / RMSE ↓ / δ₁ ↑",
            "Độ tụt δ₁\n(NYU→KITTI)",
        ],
        rows=[
            [
                "Depth-Anything-V2-Base\n(Hương)",
                "Baseline Discriminative\n(disparity)",
                "0.0576  /  0.286 m  /  95.89%",
                "0.0847  /  3.605 m  /  93.46%",
                "−2.43%",
            ],
            [
                "Lotus-G\n(Hương)",
                "1-step Diffusion sinh\n(disparity)",
                "0.0641  /  0.311 m  /  94.99%",
                "0.0851  /  4.006 m  /  92.24%",
                "−2.75%",
            ],
            [
                "Lotus-D\n(Hương)",
                "1-step Diffusion hồi quy\n(depth)",
                "0.0654  /  0.271 m  /  94.82%",
                "0.0933  /  3.075 m  /  92.81%",
                "−2.01%",
            ],
            [
                "DepthFM\n(Quang)",
                "Flow Matching\n(depth)",
                "0.0986  /  0.360 m  /  90.14%",
                "0.1830  /  4.101 m  /  69.81%",
                "−20.33%",
            ],
            [
                "Pix2Pix 256 (cGAN+L1)\n(Đức)",
                "cGAN supervised NYU\n(metric_depth)",
                "0.2120  /  0.660 m  /  68.72%",
                "0.4418  /  9.144 m  /  35.18%",
                "−33.54%",
            ],
            [
                "Marigold s10_e5 (sơ bộ)\n(Mạnh)",
                "Multi-step Diffusion\n(depth)",
                "0.0696  /  0.283 m  /  93.96%",
                "0.1044  /  3.295 m  /  89.57% †",
                "−4.39% †",
            ],
        ],
        col_widths=[2.70, 2.35, 2.95, 3.05, 1.38],
        font_size=10.5,
        header_size=10.5,
        highlight_rows={0, 2},
        muted_rows={5},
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
        6.12,
        12.35,
        0.55,
        text="† Ghi chú minh bạch: Số liệu KITTI sơ bộ của Marigold đang chạy trên 1,000 ảnh — Mạnh sẽ chạy lại đúng tập chuẩn 652 ảnh Eigen Test.\n"
        "Phần FPS & Peak VRAM sẽ đo chuẩn hóa trên cùng 1 loại GPU ở bước chốt cuối kỳ. Bảng đủ 5 chỉ số (δ₁, δ₂, δ₃) xem tại Phụ lục A1.",
        font_size=9.8,
        color=TEXT_MUTED,
    )
    set_notes(
        s15,
        "Đây là bảng đối chiếu tổng hợp độ chính xác toàn nhóm đến hiện tại (phần FPS/VRAM sẽ đo chuẩn hóa "
        "trên cùng 1 GPU ở bước cuối). Thứ hạng phân tầng rất rõ: dẫn đầu là Baseline Depth-Anything-V2-Base, "
        "bám cực sát là cặp 1-step Diffusion Lotus-G và Lotus-D của bạn Hương (delta1 đạt 94.8-95.0% trên NYU "
        "và 92.2-92.8% trên KITTI, bỏ xa Pix2Pix 3.3 lần đến 5.2 lần về AbsRel), tiếp theo là Marigold (sơ bộ), "
        "DepthFM và cuối cùng là Pix2Pix học từ đầu. Riêng cột KITTI của Marigold đang ghi chú chạy trên 1,000 "
        "ảnh và sẽ được chuẩn hóa về đúng 652 ảnh.",
    )

    # =========================================================================
    # SLIDE 16: KẾT QUẢ 5B — GIẢI MÃ 3 PHÁT HIỆN LỚN & CHỨNG MINH GÓP Ý
    # =========================================================================
    s16 = add_hust_chrome(
        prs,
        "Kết quả 5B: Giải mã 3 Phát hiện lớn & Chứng minh các góp ý",
        "16",
        subtitle_tag="HƯƠNG & ĐỨC",
    )
    # 3 large, scannable vertical proof columns with big KPI header + crisp explanation
    proof_cols = [
        (
            "PHÁT HIỆN 1 — CHỨNG MINH 2 DIFFUSION",
            "47.2%  →  95.0%",
            "Marigold (1 bước) vs Lotus (1 bước)",
            HUST_RED,
            SOFT_PINK,
            [
                (
                    "Marigold (ε-pred): ",
                    "Ép xuống 1 bước sụp còn δ₁ = 47.2% (AbsRel 0.3448); cần 10 bước × 5 ensemble mới đạt 93.96%.",
                ),
                (
                    "Lotus (x₀-pred): ",
                    "Đạt ngay δ₁ = 95.0% (AbsRel 0.0641) chỉ trong 1 bước duy nhất.",
                ),
                (
                    "Trả lời góp ý 1: ",
                    "Khẳng định sự khác biệt bản chất giữa 2 thế hệ Diffusion (chi tiết Phụ lục A2).",
                ),
            ],
        ),
        (
            "PHÁT HIỆN 2 — LOTUS-G vs LOTUS-D",
            "RMSE 3.075 m",
            "Lotus-D vô địch RMSE (−14.7% vs DA-V2)",
            GREEN_TXT,
            GREEN_BG,
            [
                (
                    "Lotus-G (disparity): ",
                    "Thắng AbsRel (0.0851 KITTI ≈ DA-V2 0.0847), nhưng nghịch đảo 1/ẑ ở 40–80 m khuếch đại nhiễu lên RMSE (4.006 m).",
                ),
                (
                    "Lotus-D (depth): ",
                    "Vô địch RMSE trên cả NYU (0.271 m) & KITTI (3.075 m), bền chuyển miền nhất (tụt −2.01%).",
                ),
                ("Ý nghĩa: ", "Minh chứng sống lý do bắt buộc đo đồng thời AbsRel và RMSE."),
            ],
        ),
        (
            "PHÁT HIỆN 3 — DATA CONTRACT",
            "45.5%  →  93.5%",
            "DA-V2 KITTI sau khi sửa disparity",
            BLUE_ACCENT,
            SOFT_GRAY,
            [
                (
                    "Trước khi sửa: ",
                    "Chấm nhầm DA-V2 theo depth khiến KITTI AbsRel vọt lên 0.3101 (δ₁ chỉ 45.5%).",
                ),
                (
                    "Sau khi sửa đúng disparity: ",
                    "AbsRel KITTI giảm ngay về 0.0847 và δ₁ vọt lên 93.5%.",
                ),
                (
                    "Ý nghĩa: ",
                    "Chứng minh tính sống còn của việc khai báo đúng output_space (chi tiết Phụ lục A3).",
                ),
            ],
        ),
    ]
    for idx, (plabel, pbig, psub, pcol, pbg, pbuls) in enumerate(proof_cols):
        x = 0.45 + idx * 4.22
        add_kpi_box(s16, x, 1.05, 3.98, 1.48, plabel, pbig, psub, accent_color=pcol, bg_color=pbg)
        add_card(
            s16,
            x,
            2.68,
            3.98,
            3.98,
            "PHÂN TÍCH CƠ CHẾ & CHỨNG MINH",
            pbuls,
            accent_color=pcol,
            bg_color=WHITE,
            title_size=11.0,
            body_size=10.8,
            space_after=8,
        )
    set_notes(
        s16,
        "Từ bảng tổng hợp vừa chiếu, nhóm chốt lại 3 phát hiện khoa học đắt giá nhất cũng là bằng chứng trực tiếp "
        "cho các góp ý buổi đầu:\n"
        "1. Chứng minh lý do 2 mô hình Diffusion: Ablation sơ bộ cho thấy ở 1 bước Marigold sụp còn 47.2%, phải "
        "chạy tới 10 bước x 5 ensemble mới đạt 93.96%, trong khi Lotus 1 bước đạt ngay 95.0%.\n"
        "2. Đối chứng Lotus-G (tạo sinh) vs Lotus-D (hồi quy): Lotus-G bám sát DA-V2 về AbsRel (0.0851 vs 0.0847), "
        "nhưng Lotus-D vô địch toàn bảng về RMSE (0.271 m NYU; 3.075 m KITTI — thấp hơn DA-V2 14.7%) và bền "
        "chuyển miền nhất (-2.01%), vì hồi quy trực tiếp trên depth không bị khuếch đại nhiễu 1/z ở vùng xa 40-80 m.\n"
        "3. Tính sống còn của Data Contract: Khi Hương sửa DA-V2 từ depth sang đúng disparity, KITTI nhảy vọt từ "
        "45.5% lên 93.5%.",
    )

    # =========================================================================
    # SLIDE 17: HẠ TẦNG KỸ THUẬT & ĐẢM BẢO TÁI LẬP MLOPS (Đức)
    # =========================================================================
    s17 = add_hust_chrome(
        prs, "Hạ tầng kỹ thuật & Đảm bảo tái lập MLOps", "17", subtitle_tag="ĐỨC — 20250792E"
    )
    mlops_cards = [
        (
            "1. QUẢN LÝ CẤU HÌNH & PIPELINE (Hydra + DVC)",
            HUST_RED,
            [
                (
                    "Hydra YAML: ",
                    "Tách cấu hình cgan_l1, l1_only, cgan_l1_512 — đổi thí nghiệm bằng 1 dòng lệnh, cố định seed=42.",
                ),
                (
                    "DVC DAG (dvc.yaml): ",
                    "Liên kết dữ liệu → train → evaluate → drift monitor, tự tái chạy đúng bước thay đổi.",
                ),
            ],
        ),
        (
            "2. KIỂM THỬ & CI/CD XANH 100%",
            GREEN_TXT,
            [
                (
                    "Pytest & Coverage: ",
                    "17/17 unit tests đạt chuẩn (74% coverage), kiểm tra phong cách mã với ruff.",
                ),
                (
                    "3 GitHub Actions & pre-commit: ",
                    "CI kiểm thử, tự build Docker kiểm tra /health, CML xuất bảng (đã tự bắt lỗi thiếu tqdm & chặn ảnh > 2 MB).",
                ),
            ],
        ),
        (
            "3. TRIỂN KHAI FASTAPI & TỐI ƯU ONNX RUNTIME",
            BLUE_ACCENT,
            [
                (
                    "API dịch vụ: ",
                    "FastAPI (/health, /predict, /metrics) hỗ trợ cả checkpoint .pt lẫn .onnx.",
                ),
                (
                    "Tăng tốc CPU 2.34×: ",
                    "ONNX FP32 giảm độ trễ từ 232.9 ms → 99.6 ms (sai lệch 0.000002 m); nén INT8 sai số trung bình chỉ 2.7 mm.",
                ),
            ],
        ),
        (
            "4. TỰ ĐỘNG HÓA HUẤN LUYỆN COLAB PRO",
            AMBER_TXT,
            [
                (
                    "scripts/colab_sync.py: ",
                    "Tự đóng gói mã sạch, đẩy lên GPU NVIDIA L4, train, kéo checkpoint và tắt máy tự động.",
                ),
                (
                    "Tối ưu chi phí: ",
                    "Toàn bộ 3 lần huấn luyện L4 + chuẩn bị dữ liệu chỉ tiêu tốn 5.63 Compute Units.",
                ),
            ],
        ),
    ]
    positions = [(0.45, 1.05), (6.80, 1.05), (0.45, 3.92), (6.80, 3.92)]
    for (mtitle, mcol, mbul), (mx, my) in zip(mlops_cards, positions, strict=True):
        add_card(
            s17,
            mx,
            my,
            6.08,
            2.68,
            mtitle,
            mbul,
            accent_color=mcol,
            bg_color=SOFT_GRAY,
            title_size=12,
            body_size=11.0,
            space_after=7,
        )
    set_notes(
        s17,
        "Song song với thực nghiệm mô hình, để mã nguồn cả nhóm tái lập hoàn toàn và phục vụ Demo, em đã xây "
        "dựng hạ tầng MLOps chuẩn: cấu hình thí nghiệm bằng Hydra YAML và DVC; bộ 17/17 unit tests Pytest đạt "
        "74% coverage cùng 3 GitHub Actions (CI, Docker /health, CML) và pre-commit đã tự bắt được lỗi thiếu thư "
        "viện tqdm trong Docker và file ảnh vượt 2 MB. Ngoài ra em đóng gói FastAPI và xuất ONNX Runtime tăng "
        "tốc suy luận CPU 2.34 lần (232.9 ms xuống 99.6 ms) và nén INT8 sai lệch trung bình chỉ 2.7 mm; toàn bộ "
        "3 lần train L4 tự động chỉ tốn 5.63 Compute Units.",
    )

    # =========================================================================
    # SLIDE 18: KẾ HOẠCH HOÀN THIỆN GIAI ĐOẠN CUỐI
    # =========================================================================
    s18 = add_hust_chrome(
        prs, "Kế hoạch hoàn thiện giai đoạn cuối", "18", subtitle_tag="LỘ TRÌNH VỀ ĐÍCH"
    )
    roadmap = [
        (
            "PHẠM ĐỨC MẠNH (20225361)",
            AMBER_TXT,
            [
                (
                    "Chốt Marigold KITTI: ",
                    "Chạy lại Marigold s10_e5 đúng danh sách 652 ảnh kitti_test.txt (thay vì 1,000 ảnh).",
                ),
                (
                    "Ảnh thực tế & Pareto: ",
                    "Thu thập 10–15 ảnh real_photos/ (gương, kính, thiếu sáng) và vẽ biểu đồ đánh đổi Pareto.",
                ),
            ],
        ),
        (
            "NGUYỄN ĐỨC QUANG (20250756E)",
            TEAL_ACCENT,
            [
                (
                    "Ablation DepthFM: ",
                    "Hoàn thiện ablation steps ∈ {1,2,4,10} trên 100 ảnh và kiểm tra tỷ lệ khung hình KITTI.",
                ),
                (
                    "Chuẩn hóa hiệu năng & Hình: ",
                    "Chủ trì đo lại FPS / Latency / Peak VRAM trên cùng 1 loại GPU cho 5 mô hình; viết eval/visualize.py.",
                ),
            ],
        ),
        (
            "PHẠM ĐẶNG MAI HƯƠNG (20251084E)",
            BLUE_ACCENT,
            [
                (
                    "Ablation Lotus-G: ",
                    "Chạy bổ sung Lotus-G (ens=5) so sánh với ens=1 & Lotus-D trên nyu_ablation_100.txt.",
                ),
                (
                    "Hoàn thiện báo cáo cuối: ",
                    "Ghi rõ phiên bản checkpoint và biên tập bộ Slide bảo vệ cuối kỳ.",
                ),
            ],
        ),
        (
            "HOÀNG TRẦN MINH ĐỨC (20250792E)",
            HUST_RED,
            [
                (
                    "Demo Gradio + 3D: ",
                    "Xây dựng ứng dụng demo/app.py tái dựng 3D Point Cloud tương tác & quay video dự phòng 30–60s.",
                ),
                (
                    "Chốt tổng hợp: ",
                    "Chạy eval/evaluate.py hợp nhất bảng kết quả cuối kỳ và tổng duyệt Q&A toàn nhóm.",
                ),
            ],
        ),
    ]
    for (rtitle, rcol, rbul), (rx, ry) in zip(roadmap, positions, strict=True):
        add_card(
            s18,
            rx,
            ry,
            6.08,
            2.68,
            rtitle,
            rbul,
            accent_color=rcol,
            bg_color=SOFT_GRAY,
            title_size=12,
            body_size=11.0,
            space_after=7,
        )
    set_notes(
        s18,
        "Trong giai đoạn hoàn thiện sắp tới, mỗi thành viên đã có mốc bàn giao chốt rất cụ thể: bạn Mạnh chạy "
        "lại Marigold đúng 652 ảnh KITTI, gom 10-15 ảnh real_photos/ và vẽ biểu đồ Pareto; bạn Quang hoàn thiện "
        "Ablation DepthFM, chủ trì đo chuẩn hóa FPS/Latency/Peak VRAM trên cùng 1 loại GPU cho cả 5 mô hình và "
        "viết eval/visualize.py; bạn Hương bổ sung Ablation Lotus-G (ens=5) và biên tập slide cuối kỳ; còn em "
        "xây dựng Demo Gradio + 3D Point Cloud và tổng hợp bảng chốt cuối kỳ.",
    )

    # =========================================================================
    # SLIDE 19: THANK YOU & Q&A (Official HUST Split Style)
    # =========================================================================
    s19 = prs.slides.add_slide(prs.slide_layouts[6])
    s19.background.fill.solid()
    s19.background.fill.fore_color.rgb = WHITE

    add_rect(s19, 0.0, 0.0, 4.85, 7.5, HUST_RED)
    add_rect(s19, 4.85, 0.0, 0.08, 7.5, HUST_GOLD)
    add_text_box(
        s19,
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
        s19,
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
        s19,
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
        s19,
        5.4,
        2.50,
        7.4,
        1.0,
        text="THANK YOU !",
        font_size=48,
        bold=True,
        color=HUST_RED,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s19,
        5.4,
        3.70,
        7.4,
        0.65,
        text="Cảm ơn Thầy/Cô và các bạn đã lắng nghe — Nhóm 2 sẵn sàng trả lời Q&A",
        font_size=15,
        color=TEXT_DARK,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s19,
        5.4,
        4.55,
        7.4,
        0.40,
        text="GitHub: https://github.com/minhducht239/depth_estimation_project",
        font_size=12,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s19,
        5.4,
        5.30,
        7.4,
        0.40,
        text="(Phụ lục Q&A chi tiết nằm ở các Slide A1–A3 phía sau)",
        font_size=10.5,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )
    set_notes(
        s19,
        "Trên đây là toàn bộ báo cáo tiến độ của Nhóm 2. Nhóm em rất mong nhận được góp ý và sẵn sàng trả lời "
        "các câu hỏi của Thầy/Cô và các bạn. Em xin cảm ơn! (Nhắc: Phụ lục A1 = bảng đủ 5 chỉ số & thống kê "
        "2,101 ảnh; A2 = bảng 6 cấu hình Ablation Marigold; A3 = bảng đối chiếu sửa disparity của DA-V2).",
    )

    # =========================================================================
    # BACKUP SLIDE A1 (SLIDE 20): BẢNG ĐỦ 5 CHỈ SỐ & THỐNG KÊ 2,101 ẢNH
    # =========================================================================
    sa1 = add_hust_chrome(
        prs,
        "Phụ lục A1: Bảng đầy đủ 5 chỉ số (δ₁, δ₂, δ₃) & Thống kê 2,101 ảnh",
        "A1",
        subtitle_tag="PHỤ LỤC Q&A",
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
            [
                "Marigold s10_e5 (sơ bộ †)",
                "0.0696 / 0.283 m",
                "93.96% / 98.54% / 99.63%",
                "0.1044 / 3.295 m †",
                "89.57% / 98.12% / 99.43% †",
            ],
        ],
        col_widths=[2.70, 2.15, 2.75, 2.15, 2.68],
        font_size=9.5,
        header_size=9.8,
        muted_rows={5},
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
        text="Thống kê phân bố độ sâu thực đo trên toàn bộ 2,101 ảnh (từ scripts/prepare_data.py):",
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
        "Phụ lục A1 dùng khi giảng viên hỏi chi tiết chỉ số delta2, delta3 hoặc thống kê phân bố p95, độ lệch chuẩn "
        "của 2,101 ảnh NYU và KITTI. Đặc biệt tập ablation_100 có mean 2.695 m lệch <1.6% so với tập 654 test.",
    )

    # =========================================================================
    # BACKUP SLIDE A2 (SLIDE 21): BẢNG ABLATION MARIGOLD (6 cấu hình)
    # =========================================================================
    sa2 = add_hust_chrome(
        prs,
        "Phụ lục A2: Bằng chứng Ablation Marigold (1 bước → 50 bước × 10 ens)",
        "A2",
        subtitle_tag="PHỤ LỤC Q&A",
        is_backup=True,
        title_size=18.5,
    )
    add_styled_table(
        sa2,
        0.45,
        1.10,
        12.43,
        3.85,
        headers=[
            "Cấu hình Marigold v1.0\n(nyu_ablation_100, Tesla T4)",
            "AbsRel ↓",
            "RMSE (m) ↓",
            "δ₁ ↑",
            "δ₂ ↑",
            "δ₃ ↑",
            "Latency (s/ảnh)",
        ],
        rows=[
            [
                "marigold_s1_e1 (1 bước, ens=1)",
                "0.3448",
                "0.935",
                "47.24%",
                "78.41%",
                "91.34%",
                "0.76 s",
            ],
            [
                "marigold_s4_e1 (4 bước, ens=1)",
                "0.0777",
                "0.299",
                "91.79%",
                "98.21%",
                "99.49%",
                "1.21 s",
            ],
            [
                "marigold_s10_e1 (10 bước, ens=1)",
                "0.0730",
                "0.286",
                "92.45%",
                "98.56%",
                "99.67%",
                "2.14 s",
            ],
            [
                "marigold_s50_e1 (50 bước, ens=1)",
                "0.0715",
                "0.284",
                "92.95%",
                "98.62%",
                "99.67%",
                "8.33 s",
            ],
            [
                "marigold_s10_e5 (10 bước, ens=5)",
                "0.0699",
                "0.274",
                "92.86%",
                "98.73%",
                "99.75%",
                "12.56 s",
            ],
            [
                "marigold_s10_e10 (10 bước, ens=10)",
                "0.0690",
                "0.272",
                "93.05%",
                "98.79%",
                "99.75%",
                "23.27 s",
            ],
        ],
        col_widths=[3.65, 1.35, 1.45, 1.40, 1.40, 1.40, 1.78],
        font_size=10.8,
        header_size=10.5,
        highlight_rows={0, 5},
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
        ],
        header_color=SLATE_HEADER,
    )
    add_card(
        sa2,
        0.45,
        5.18,
        12.43,
        1.52,
        "KẾT LUẬN TỪ BẢNG ABLATION MARIGOLD (marigold_all_ablation.csv)",
        [
            (
                "Sụp đổ ở 1 bước: ",
                "s1_e1 chỉ đạt δ₁ = 47.24% (AbsRel = 0.3448) — chứng minh ε-prediction bắt buộc cần nhiều bước khử nhiễu.",
            ),
            (
                "Lợi ích giảm dần & đánh đổi độ trễ: ",
                "Tăng từ s10_e1 (2.14s) lên s10_e10 (23.27s, chậm gấp 10.9×) chỉ cải thiện δ₁ thêm +0.60%.",
            ),
        ],
        accent_color=SLATE_HEADER,
        bg_color=SOFT_GRAY,
        title_size=11.5,
        body_size=10.8,
        space_after=4,
    )
    set_notes(
        sa2,
        "Phụ lục A2 trích nguyên bản từ marigold_all_ablation.csv trên Tesla T4 (100 ảnh NYU ablation): chứng minh "
        "rõ rệt 2 điểm — Marigold sụp ở 1 bước (47.24%) và đánh đổi độ trễ cực lớn ở ensemble 10 (23.27 s/ảnh).",
    )

    # =========================================================================
    # BACKUP SLIDE A3 (SLIDE 22): ĐỐI CHIẾU OUTPUT_SPACE (DA-V2 depth vs disparity)
    # =========================================================================
    sa3 = add_hust_chrome(
        prs,
        "Phụ lục A3: Tác động của không gian căn chỉnh (DA-V2 depth vs disparity)",
        "A3",
        subtitle_tag="PHỤ LỤC Q&A",
        is_backup=True,
        title_size=18.5,
    )
    add_styled_table(
        sa3,
        0.45,
        1.18,
        12.43,
        2.95,
        headers=[
            "Thí nghiệm Depth-Anything-V2-Base",
            "Tập dữ liệu",
            "Không gian căn chỉnh",
            "AbsRel ↓",
            "RMSE (m) ↓",
            "δ₁ ↑",
            "δ₃ ↑",
        ],
        rows=[
            [
                "Lần chạy 1 (final_benchmark_summary.csv)",
                "NYU (654)",
                "depth (nhầm)",
                "0.1317",
                "0.428",
                "84.36%",
                "97.47%",
            ],
            [
                "Lần chạy 2 (final_benchmark_summary_2.csv)",
                "NYU (654)",
                "disparity (đúng)",
                "0.0576",
                "0.286",
                "95.89%",
                "99.61%",
            ],
            [
                "Lần chạy 1 (final_benchmark_summary.csv)",
                "KITTI (652)",
                "depth (nhầm)",
                "0.3101",
                "6.717",
                "45.52%",
                "88.77%",
            ],
            [
                "Lần chạy 2 (final_benchmark_summary_2.csv)",
                "KITTI (652)",
                "disparity (đúng)",
                "0.0847",
                "3.605",
                "93.46%",
                "99.69%",
            ],
        ],
        col_widths=[3.85, 1.55, 2.05, 1.25, 1.30, 1.22, 1.21],
        font_size=10.5,
        header_size=10.2,
        highlight_rows={1, 3},
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
        ],
        header_color=SLATE_HEADER,
    )
    add_card(
        sa3,
        0.45,
        4.42,
        12.43,
        2.22,
        "GIẢI THÍCH TOÁN HỌC (DÙNG KHI TRẢ LỜI PHẢN BIỆN)",
        [
            (
                "Khác biệt bản chất: ",
                "depth d tăng theo khoảng cách (gần nhỏ, xa lớn); disparity ~ 1/d giảm theo khoảng cách (gần lớn, xa nhỏ).",
            ),
            (
                "Tại sao KITTI lỗi nặng hơn NYU khi nhầm? ",
                "Đường cong 1/d bị cong phi tuyến mạnh hơn nhiều trên dải 2–80 m (tỷ số 40×) so với 0.7–10 m (14×) của NYU, khiến phép khớp tuyến tính s·ŷ + t (s > 0) không thể khớp được.",
            ),
            (
                "Bài học kỹ thuật: ",
                "Bắt buộc khai báo chính xác output_space trong Data Contract của eval/evaluate.py trước khi so sánh chéo mô hình.",
            ),
        ],
        accent_color=SLATE_HEADER,
        bg_color=SOFT_GRAY,
        title_size=11.8,
        body_size=11.0,
        space_after=7,
    )
    set_notes(
        sa3,
        "Phụ lục A3 chứng minh định lượng tác động của việc chọn đúng output_space (depth vs disparity) bằng "
        "chính 2 file CSV thực nghiệm của bạn Hương: trên KITTI (2-80 m), sửa về đúng disparity giảm AbsRel "
        "từ 0.3101 xuống 0.0847 và tăng delta1 từ 45.52% lên 93.46%.",
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(
        f"[OK] Saved {len(prs.slides)}-slide HUST presentation -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)"
    )
    return OUT_PPTX


if __name__ == "__main__":
    build_presentation()
