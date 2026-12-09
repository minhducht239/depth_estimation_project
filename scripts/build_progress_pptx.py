"""Generate HUST-branded Group 2 Progress Presentation (.pptx).

Produces `reports/Bao_cao_Tien_do_Nhom_2_HUST.pptx` (15 widescreen 16:9 slides)
styled with official HUST crimson/gold branding, addressing all 6 instructor
feedback items from the first presentation and integrating verified experimental
results from Hoàng Trần Minh Đức (20250792E) & Phạm Đặng Mai Hương (20251084E).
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

FONT_NAME = "Segoe UI"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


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
    font_size: int = 13,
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
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.name = FONT_NAME
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tf


def add_bullets(
    tf,
    items: list[tuple[str, str]],
    font_size: int = 12,
    space_after: int = 5,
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


def add_hust_chrome(prs: Presentation, title: str, page_num: int, subtitle_tag: str = ""):
    """Create a blank content slide with official HUST crimson header, gold stripe, and footer."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # Pure white background
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = WHITE

    # Top crimson bar + gold accent stripe
    add_rect(slide, 0.0, 0.0, 13.333, 0.78, HUST_RED)
    add_rect(slide, 0.0, 0.80, 13.333, 0.055, HUST_GOLD)

    # Header title
    add_text_box(slide, 0.45, 0.14, 10.6, 0.55, text=title, font_size=21, bold=True, color=WHITE)
    if subtitle_tag:
        add_text_box(
            slide,
            10.7,
            0.22,
            2.25,
            0.4,
            text=subtitle_tag,
            font_size=11,
            bold=True,
            color=RGBColor(0xFD, 0xE6, 0x8A),
            align=PP_ALIGN.RIGHT,
        )

    # Footer: Official HUST logo + crimson rule + page number
    logo_path = ASSETS_DIR / "p2_img1_Image12.png"
    if logo_path.exists():
        add_picture_fit(slide, logo_path, 0.35, 6.90, 2.3, 0.50)
    add_rect(slide, 2.80, 7.16, 9.75, 0.025, HUST_RED)
    add_text_box(
        slide,
        12.55,
        6.98,
        0.55,
        0.35,
        text=str(page_num),
        font_size=12,
        bold=True,
        color=HUST_RED,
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
    font_size: int = 10,
    header_size: int = 10,
    highlight_rows: set[int] | None = None,
    col_aligns: list[PP_ALIGN] | None = None,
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

    # Header row
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = HUST_RED
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.05)
        cell.margin_bottom = Inches(0.05)
        set_cell_border(cell, "B81D24")
        p = cell.text_frame.paragraphs[0]
        p.alignment = col_aligns[c_idx] if col_aligns else PP_ALIGN.LEFT
        run = p.add_run()
        run.text = h_text
        run.font.name = FONT_NAME
        run.font.size = Pt(header_size)
        run.font.bold = True
        run.font.color.rgb = WHITE

    # Data rows
    highlight_rows = highlight_rows or set()
    for r_idx, row_vals in enumerate(rows):
        is_hl = r_idx in highlight_rows
        bg_color = RGBColor(0xFD, 0xE2, 0xE4) if is_hl else (SOFT_PINK if r_idx % 2 == 0 else WHITE)
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_color
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            set_cell_border(cell, "E2C6C8")

            tf = cell.text_frame
            tf.word_wrap = True
            lines = str(val).split("\n")
            for l_i, line in enumerate(lines):
                p = tf.paragraphs[0] if l_i == 0 else tf.add_paragraph()
                p.alignment = col_aligns[c_idx] if col_aligns else PP_ALIGN.LEFT
                p.space_after = Pt(1.5)
                run = p.add_run()
                run.text = line
                run.font.name = FONT_NAME
                run.font.size = Pt(font_size)
                run.font.bold = (c_idx == 0) or is_hl
                run.font.color.rgb = HUST_DARK_RED if (is_hl and c_idx == 0) else TEXT_DARK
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
    title_size: int = 13,
    body_size: int = 11,
):
    add_rect(slide, left, top, width, height, bg_color, line_color=BORDER_GRAY, rounded=True)
    add_rect(slide, left, top, width, 0.08, accent_color)
    add_text_box(
        slide,
        left + 0.14,
        top + 0.14,
        width - 0.28,
        0.38,
        text=title,
        font_size=title_size,
        bold=True,
        color=accent_color,
    )
    tf = add_text_box(slide, left + 0.14, top + 0.52, width - 0.28, height - 0.60)
    add_bullets(tf, bullets, font_size=body_size, space_after=4, lead_color=accent_color)


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # =========================================================================
    # SLIDE 1: COVER SLIDE (Official HUST Motif + Logo)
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

    # Red badge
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

    # Group 2 members block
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
        ("Phạm Đức Mạnh", "20225361"),
        ("Nguyễn Đức Quang", "20250756E"),
    ]
    for i, (name, mssv) in enumerate(members):
        y = 4.68 + i * 0.38
        add_text_box(
            s1, 0.65, y, 3.4, 0.34, text=f"•  {name}", font_size=14, bold=(i < 2), color=TEXT_DARK
        )
        add_text_box(s1, 4.10, y, 1.8, 0.34, text=mssv, font_size=14, bold=True, color=HUST_RED)

    add_text_box(
        s1,
        0.60,
        6.40,
        8.5,
        0.35,
        text="GitHub: https://github.com/minhducht239/depth_estimation_project",
        font_size=11,
        bold=False,
        color=TEXT_MUTED,
    )

    # =========================================================================
    # SLIDE 2: TÓM TẮT ĐỀ TÀI & LÝ DO CHỌN 2 MÔ HÌNH DIFFUSION
    # =========================================================================
    s2 = add_hust_chrome(
        prs, "01. TÓM TẮT ĐỀ TÀI & LÝ DO CHỌN 4 CƠ CHẾ TẠO SINH", 2, "Giải đáp: 2 mô hình Diffusion"
    )

    add_text_box(
        s2,
        0.45,
        0.96,
        12.4,
        0.45,
        text="Bài toán: Từ 1 ảnh màu RGB đơn → dự đoán bản đồ độ sâu (Depth Map) dày đặc theo từng pixel (bài toán ngược ill-posed, bất định thang đo).",
        font_size=13,
        bold=True,
        color=TEXT_DARK,
    )

    cards_s2 = [
        (
            "1. Pix2Pix (cGAN)",
            HUST_RED,
            [
                (
                    "Cơ chế: ",
                    "Học có giám sát từ đầu bằng cặp (RGB, Depth) với U-Net + PatchGAN 70×70.",
                ),
                (
                    "Đặc trưng: ",
                    "Suy luận 1 bước siêu nhanh, xuất trực tiếp metric depth [0, 10m].",
                ),
                ("Phụ trách: ", "Hoàng Trần Minh Đức"),
            ],
        ),
        (
            "2. Marigold (Multi-step)",
            RGBColor(0xC2, 0x41, 0x0C),
            [
                (
                    "Cơ chế: ",
                    "Latent Diffusion lặp nhiều bước (10–50 steps), dự đoán nhiễu ε + ensemble.",
                ),
                (
                    "Đặc trưng: ",
                    "Kế thừa tri thức Stable Diffusion; ưu tiên độ chi tiết & biên mịn.",
                ),
                ("Phụ trách: ", "Phạm Đức Mạnh"),
            ],
        ),
        (
            "3. DepthFM (Flow Matching)",
            BLUE_ACCENT,
            [
                ("Cơ chế: ", "Học trường vận tốc (ODE quỹ đạo thẳng) chuyển ảnh sang độ sâu."),
                ("Đặc trưng: ", "Giảm mạnh xuống 2–4 bước; cân bằng chất lượng – tốc độ."),
                ("Phụ trách: ", "Nguyễn Đức Quang"),
            ],
        ),
        (
            "4. Lotus (1-step Diffusion)",
            GREEN_TXT,
            [
                (
                    "Cơ chế: ",
                    "Dự đoán trực tiếp latent sạch x₀ chỉ trong 1 bước + detail preserver.",
                ),
                (
                    "Đặc trưng: ",
                    "Gồm Lotus-G (sinh) & Lotus-D (hồi quy) + Baseline Depth Anything V2.",
                ),
                ("Phụ trách: ", "Phạm Đặng Mai Hương"),
            ],
        ),
    ]
    for idx, (ctitle, ccol, cbul) in enumerate(cards_s2):
        add_card(
            s2,
            0.45 + idx * 3.16,
            1.48,
            2.98,
            2.85,
            ctitle,
            cbul,
            accent_color=ccol,
            title_size=12,
            body_size=11,
        )

    # Bottom callout box: WHY 2 DIFFUSION MODELS?
    add_rect(s2, 0.45, 4.55, 12.43, 2.15, SOFT_PINK, line_color=HUST_RED, rounded=True)
    add_text_box(
        s2,
        0.65,
        4.66,
        12.0,
        0.38,
        text="TẠI SAO NHÓM CHỌN CẢ 2 MÔ HÌNH DIFFUSION (MARIGOLD & LOTUS)?",
        font_size=14,
        bold=True,
        color=HUST_RED,
    )
    tf_why = add_text_box(s2, 0.65, 5.06, 12.0, 1.55)
    add_bullets(
        tf_why,
        [
            (
                "1. Khác biệt bản chất mục tiêu & số bước khử nhiễu: ",
                "Marigold là Multi-step ε-prediction (khử nhiễu lặp 10–50 bước + ensemble → rất chậm), còn Lotus là 1-step x₀-prediction (rút gọn còn 1 bước duy nhất). Đặt cạnh nhau giúp đo chính xác bước tiến từ Diffusion nhiều bước sang 1 bước.",
            ),
            (
                "2. Thí nghiệm đối chứng 'Tạo sinh vs. Hồi quy' trên cùng 1 kiến trúc: ",
                "Lotus cung cấp đồng thời Lotus-G (có nhiễu đầu vào — chế độ sinh) và Lotus-D (không nhiễu — hồi quy trực tiếp), giúp kiểm chứng trực tiếp tính tạo sinh cải thiện gì cho bản đồ độ sâu.",
            ),
            (
                "3. Đối chiếu cùng Baseline phi tạo sinh (Depth Anything V2-Base): ",
                "Đặt cả 4 cơ chế tạo sinh lên cùng bàn cân với mô hình discriminative hiện đại nhất.",
            ),
        ],
        font_size=11.5,
        space_after=5,
    )

    # =========================================================================
    # SLIDE 3: ĐIỂM MẠNH / YẾU CHO BÀI TOÁN RGB->DEPTH & CHỨNG MINH
    # =========================================================================
    s3 = add_hust_chrome(
        prs,
        "02. ĐIỂM MẠNH / YẾU THEO BÀI TOÁN RGB → DEPTH & CHỨNG MINH",
        3,
        "Đã chứng minh thực nghiệm",
    )

    add_styled_table(
        s3,
        0.40,
        1.00,
        12.53,
        5.75,
        headers=[
            "Mô hình / Cơ chế",
            "Điểm mạnh đối với bài toán độ sâu",
            "Điểm yếu đối với bài toán độ sâu",
            "Chứng minh (Số liệu thực nghiệm & Cơ sở)",
        ],
        rows=[
            [
                "Pix2Pix\n(cGAN supervised)",
                "• Học trực tiếp độ sâu mét (metric depth) đúng miền.\n• Suy luận 1 bước cực nhanh, nhẹ.\n• PatchGAN giữ biên vật thể sắc nét hơn hồi quy L1 thuần.",
                "• Khóa chặt trong miền huấn luyện (0–10m phòng kín), không zero-shot sang ngoài trời.\n• Dễ lệch thang đo toàn cục khi ánh sáng thay đổi; phụ thuộc cỡ tập nhãn.",
                "ĐÃ CHỨNG MINH:\n• Ablation NYU: cGAN+L1 giảm 6.2% AbsRel direct, tăng +3.4% δ₁ so với L1-only.\n• KITTI cross-domain: δ₁ sập 68.7% → 35.2%; KS-test chỉ ra dự đoán kẹt ở 2.58m.",
            ],
            [
                "Lotus (G & D)\n(1-step Diffusion)",
                "• Kế thừa tri thức 3D từ Stable Diffusion → zero-shot rất mạnh cả indoor & outdoor chỉ với 1 bước.\n• Lotus-G mạnh AbsRel; Lotus-D ổn định, ít ngoại lai vùng xa (RMSE thấp nhất).",
                "• Chỉ xuất độ sâu tương đối (affine-invariant), cần căn chỉnh Scale/Shift để ra mét.\n• Lotus-G (disparity) bị khuếch đại nhiễu vùng xa 40–80m làm tăng RMSE.",
                "ĐÃ CHỨNG MINH:\n• NYU: δ₁ = 95.0%, AbsRel = 0.0641 (giảm 3.3× so với Pix2Pix).\n• KITTI: Lotus-G AbsRel = 0.0851 (ngang DA-V2 0.0847); Lotus-D vô địch RMSE = 3.075m, tụt δ₁ ít nhất (-2.01%).",
            ],
            [
                "Marigold\n(Multi-step Diffusion)",
                "• Khử nhiễu lặp nhiều bước + ensemble tái tạo biên vật mảnh, chi tiết mịn & bền trên cảnh phức tạp (kính, vật nhỏ).",
                "• Độ trễ rất cao (lặp 10–50 bước UNet × nhiều lần ensemble) → khó chạy thời gian thực.\n• Chỉ xuất độ sâu tương đối.",
                "Cơ sở: Ke et al. (CVPR 2024).\nĐang kiểm chứng định lượng bằng Ablation steps ∈ {1,4,10,50} & ensemble ∈ {1,5,10} (Mạnh).",
            ],
            [
                "DepthFM\n(Flow Matching)",
                "• Học quỹ đạo thẳng (ODE) giúp đạt chất lượng gần Diffusion nhiều bước chỉ trong 2–4 bước.",
                "• Chất lượng nhạy với bộ giải ODE và số bước lấy mẫu; đầu ra chỉ là độ sâu tương đối.",
                "Cơ sở: Gui et al. (AAAI 2025).\nĐang kiểm chứng định lượng bằng Ablation 1-step vs 2/4/10-step (Quang).",
            ],
        ],
        col_widths=[1.85, 3.45, 3.45, 3.78],
        font_size=10,
        header_size=11,
        highlight_rows={0, 1},
    )

    # =========================================================================
    # SLIDE 4: LÝ DO CHỌN BỘ DỮ LIỆU — KHÁC BIỆT CỐT LÕI (THỰC ĐO 2,101 ẢNH)
    # =========================================================================
    s4 = add_hust_chrome(
        prs,
        "03. LÝ DO CHỌN BỘ DỮ LIỆU — KHÁC BIỆT CỐT LÕI GIỮA 3 NGUỒN",
        4,
        "Số liệu thực đo 2,101 ảnh",
    )

    add_styled_table(
        s4,
        0.40,
        1.00,
        12.53,
        5.15,
        headers=[
            "Tiêu chí so sánh",
            "NYU Depth v2 (Trong nhà)",
            "KITTI Eigen Test (Ngoài trời)",
            "real_photos/ (Ảnh tự chụp)",
        ],
        rows=[
            [
                "Cảm biến & Vật lý đo",
                "Microsoft Kinect v1\n(ánh sáng cấu trúc hồng ngoại)",
                "Velodyne HDL-64E LiDAR (64 tia laser)\n+ camera stereo trên xe tự hành",
                "Camera điện thoại thông thường\n(không có cảm biến độ sâu)",
            ],
            [
                "Quy mô & Chia tập",
                "1,449 cặp (Eigen Split): 715 train / 80 val nội bộ / 654 test (+ 100 ảnh Ablation seed=42)",
                "652 cặp test chuẩn học thuật\n(từ gói benchmark Marigold/ETH thay vì 190GB thô)",
                "10–15 ảnh tự thu thập (trong nhà, ngoài trời, gương/kính, thiếu sáng)",
            ],
            [
                "Mật độ nhãn độ sâu",
                "Dày đặc 100.00% trong Eigen Crop\n(đã nội suy lấp kín lỗ Kinect)",
                "Rất thưa: chỉ 15.28% toàn ảnh có LiDAR\n(84.72% pixel = 0 khuyết; Garg Crop: 26.79%)",
                "Không có ground-truth\n(đánh giá định tính & Demo 3D)",
            ],
            [
                "Dải khoảng cách thực đo",
                "0.71 – 9.99 m\nMean: 2.74 m | Median: 2.66 m | p95: 4.41 m",
                "2.01 – 80.00 m (tầm đo xa gấp 8×)\nMean: 15.67 m (gấp 5.7×) | p95: 39.62 m (gấp 9.0×)",
                "Đa dạng khoảng cách thực tế\ntừ cận cảnh đến khung cảnh rộng",
            ],
            [
                "Hình học khung hình",
                "Cố định 480 × 640 (tỷ lệ 1.33 : 1)",
                "5 biến thể hiệu chỉnh quanh 375 × 1242\n(tỷ lệ siêu rộng 3.31 : 1 — gấp 2.48× NYU)",
                "Tỷ lệ dọc/ngang tự nhiên của smartphone",
            ],
            [
                "Vai trò bổ trợ nhau",
                "Huấn luyện có giám sát Pix2Pix & chấm độ chính xác in-domain trong nhà",
                "Kiểm tra tổng quát hóa zero-shot ngoài trời (KS-test: 8/8 đặc trưng RGB dịch chuyển mạnh)",
                "Kiểm chứng độ bền in-the-wild (gương, kính, thiếu sáng) & Demo 3D",
            ],
        ],
        col_widths=[2.15, 3.65, 3.85, 2.88],
        font_size=10,
        header_size=11,
        highlight_rows={3, 5},
    )

    add_rect(s4, 0.40, 6.24, 12.53, 0.54, SOFT_GRAY, line_color=BORDER_GRAY, rounded=True)
    add_text_box(
        s4,
        0.55,
        6.32,
        12.2,
        0.40,
        text="→ Kết luận: 3 tập dữ liệu KHÔNG trùng lặp vai trò mà phủ kín 3 chiều đánh giá: In-domain có giám sát (NYU) → Zero-shot khác miền (KITTI) → Ứng dụng thực tế (real_photos).",
        font_size=11.5,
        bold=True,
        color=HUST_DARK_RED,
    )

    # =========================================================================
    # SLIDE 5: CÔNG CỤ TRIỂN KHAI & CHUẨN ĐÁNH GIÁ CÔNG BẰNG
    # =========================================================================
    s5 = add_hust_chrome(
        prs, "04. CÔNG CỤ TRIỂN KHAI & CHUẨN HÓA ĐÁNH GIÁ CÔNG BẰNG", 5, "Công cụ & Giao thức"
    )

    add_text_box(
        s5,
        0.40,
        0.94,
        7.6,
        0.35,
        text="A. Hệ sinh thái công cụ & Lý do lựa chọn",
        font_size=13.5,
        bold=True,
        color=HUST_RED,
    )
    add_styled_table(
        s5,
        0.40,
        1.32,
        7.65,
        5.35,
        headers=["Nhóm công cụ", "Vai trò cụ thể", "Vì sao lựa chọn?"],
        rows=[
            [
                "PyTorch + AMP FP16",
                "Cài đặt & train Pix2Pix từ đầu; chạy infer 5 mô hình",
                "Linh hoạt thiết kế U-Net/PatchGAN; FP16 tăng tốc ~2× & giảm VRAM",
            ],
            [
                "HF Diffusers &\nTransformers",
                "Nạp checkpoint chính thức Marigold, Lotus, DA-V2",
                "Chuẩn hóa pipeline, đúng trọng số paper gốc",
            ],
            [
                "h5py, OpenCV,\nNumPy, SciPy",
                "Fix trục HDF5 NYU, đọc PNG 16-bit KITTI, KS-test",
                "Xử lý chính xác float32/uint16, không nén mất bit",
            ],
            [
                "Colab Pro (L4) +\ngoogle-colab-cli",
                "Train 3 bản Pix2Pix & benchmark GPU từ CLI",
                "Tự động đẩy source & tắt VM tiết kiệm (chỉ 5.63 CU)",
            ],
            [
                "Hydra, Pytest, CI,\nDocker, ONNX, Gradio",
                "Quản lý cấu hình ablation, kiểm thử, tối ưu & Demo 3D",
                "Đảm bảo 4 thành viên tái lập 100% & chấm chung 1 chuẩn",
            ],
        ],
        col_widths=[1.85, 2.75, 3.05],
        font_size=10,
        header_size=10.5,
    )

    add_text_box(
        s5,
        8.25,
        0.94,
        4.7,
        0.35,
        text="B. Tại sao cần Crop & Scale/Shift?",
        font_size=13.5,
        bold=True,
        color=HUST_RED,
    )
    add_card(
        s5,
        8.25,
        1.32,
        4.68,
        1.65,
        "1. Eigen Crop (NYU) & Garg Crop (KITTI)",
        [
            (
                "Eigen [45:471, 41:601]: ",
                "Loại viền mép nhiễu do lệch trục camera RGB & hồng ngoại Kinect.",
            ),
            (
                "Garg [0.41H:0.99H]: ",
                "Loại ~40% vùng trời không có LiDAR; tập trung mặt đường & vật cản.",
            ),
        ],
        accent_color=HUST_RED,
        title_size=11.5,
        body_size=10,
    )
    add_card(
        s5,
        8.25,
        3.10,
        4.68,
        1.78,
        "2. Căn chỉnh Scale/Shift (s·ŷ + t, s > 0)",
        [
            (
                "Lý do: ",
                "Marigold/DepthFM/Lotus/DA-V2 xuất độ sâu tương đối (không có đơn vị mét).",
            ),
            (
                "Bình phương tối thiểu: ",
                "Đưa mọi mô hình về cùng hệ mét (s > 0 để không lật gần–xa).",
            ),
        ],
        accent_color=BLUE_ACCENT,
        title_size=11.5,
        body_size=10,
    )
    add_card(
        s5,
        8.25,
        5.00,
        4.68,
        1.67,
        "3. Chuẩn hóa 3 output_space",
        [
            ("metric_depth (Pix2Pix): ", "Chấm cả direct (mét) & aligned."),
            (
                "depth vs disparity (1/d): ",
                "Tự khớp đúng không gian tránh lỗi phi tuyến như DA-V2.",
            ),
        ],
        accent_color=GREEN_TXT,
        title_size=11.5,
        body_size=10,
    )

    # =========================================================================
    # SLIDE 6: Ý NGHĨA & LÝ DO DÙNG ĐỒNG THỜI CÁC CHỈ SỐ ĐÁNH GIÁ
    # =========================================================================
    s6 = add_hust_chrome(
        prs,
        "05. Ý NGHĨA & LÝ DO DÙNG ĐỒNG THỜI CÁC CHỈ SỐ ĐÁNH GIÁ",
        6,
        "Giải đáp: Chỉ số đánh giá",
    )

    add_styled_table(
        s6,
        0.40,
        1.00,
        12.53,
        5.05,
        headers=["Chỉ số", "Bản chất / Công thức", "Vì sao bắt buộc phải đo? (Bắt loại lỗi nào?)"],
        rows=[
            [
                "AbsRel ↓\n(Sai số tương đối)",
                "(1/N) · Σ |d − d̂| / d",
                "Công bằng theo khoảng cách & không phụ thuộc đơn vị: sai 0.5m ở vật cách 1m là lỗi nặng (50%), nhưng ở 50m chỉ là 1%. So sánh được cả NYU lẫn KITTI.",
            ],
            [
                "RMSE ↓\n(Đơn vị: mét)",
                "√[ (1/N) · Σ (d − d̂)² ]",
                "Phạt rất nặng các lỗi ngoại lai lớn (outliers) ở vùng xa nhờ bình phương sai số.\n(Minh chứng thật: Lotus-G thắng AbsRel nhưng Lotus-D thắng đậm RMSE 3.075m vs 4.006m trên KITTI!)",
            ],
            [
                "δ₁, δ₂, δ₃ ↑\n(Ngưỡng tỷ số)",
                "% pixel có max(d̂/d, d/d̂) < 1.25ᵏ\n(k = 1, 2, 3)",
                "Tránh bị vài % pixel lỗi nặng kéo lệch trung bình — đo trực tiếp % diện tích đạt chuẩn:\n• δ₁ (<1.25, sai <25%): ngưỡng chặt; • δ₂ (<1.56): cấu trúc tổng; • δ₃ (<1.95): bắt lỗi sụp đổ.",
            ],
            [
                "Latency (FPS)\n& Peak VRAM",
                "Thời gian/ảnh (ms) &\nBộ nhớ GPU đỉnh (GB)",
                "Phản ánh bản chất đánh đổi Chất lượng – Tốc độ – Tài nguyên (biểu đồ Pareto) giữa 4 cơ chế tạo sinh (sẽ đo chuẩn hóa cùng 1 loại GPU ở giai đoạn sau).",
            ],
            [
                "Định tính &\n3D Point Cloud",
                "Colormap Inferno (2–98%)\n& chiếu ngược (X, Y, Z)",
                "Bản đồ 2D nhìn mượt vẫn có thể bị cong tường hoặc sinh 'flying pixels' ở biên vật thể — xoay đám mây điểm 3D phơi bày trung thực nhất chất lượng hình học.",
            ],
        ],
        col_widths=[2.05, 3.05, 7.43],
        font_size=10.5,
        header_size=11,
        highlight_rows={0, 1, 2},
    )

    add_rect(s6, 0.40, 6.18, 12.53, 0.58, SOFT_PINK, line_color=HUST_RED, rounded=True)
    add_text_box(
        s6,
        0.55,
        6.27,
        12.2,
        0.42,
        text="→ Kết hợp đủ 3 nhóm: Chính xác (AbsRel + RMSE + δ₁..δ₃) + Hiệu năng (Latency + VRAM) + Hình học 3D giúp đánh giá toàn diện, không bỏ sót bất kỳ điểm yếu nào.",
        font_size=11.5,
        bold=True,
        color=HUST_DARK_RED,
    )

    # =========================================================================
    # SLIDE 7: PHÂN CÔNG CHI TIẾT & TIẾN ĐỘ TỪNG THÀNH VIÊN
    # =========================================================================
    s7 = add_hust_chrome(
        prs,
        "06. PHÂN CÔNG CHI TIẾT CÔNG VIỆC & TIẾN ĐỘ TỪNG THÀNH VIÊN",
        7,
        "Cập nhật phân công rõ ràng",
    )

    add_styled_table(
        s7,
        0.35,
        0.98,
        12.63,
        5.15,
        headers=[
            "Thành viên (MSSV)",
            "Mô hình phụ trách",
            "Nhiệm vụ kỹ thuật riêng",
            "Sản phẩm bàn giao",
            "Tiến độ",
        ],
        rows=[
            [
                "Hoàng Trần Minh Đức\n(20250792E)",
                "Pix2Pix\n(cGAN)",
                "• Pipeline dữ liệu NYU v2 & KITTI\n• Script chấm chung evaluate.py\n• Repo chung, CI/CD, Docker, ONNX, Drift\n• Demo Gradio + 3D Point Cloud",
                "• Dữ liệu sạch + splits cố định\n• 3 checkpoint Pix2Pix + Ablation\n• Hệ thống đánh giá & MLOps\n• Demo 3D (giai đoạn cuối)",
                "~85%\n(Xong Data, Eval, Pix2Pix Full + Ablation; còn Demo 3D)",
            ],
            [
                "Phạm Đặng Mai Hương\n(20251084E)",
                "Lotus (G & D)\n+ Depth Anything V2\n(Baseline)",
                "• Benchmark Lotus-G, Lotus-D & DA-V2 trên toàn bộ NYU (654) & KITTI (652)\n• Ablation Lotus-G (ens=1,5) vs Lotus-D\n• Tổng hợp bảng số liệu & Slide HUST",
                "• final_benchmark_summary_2.csv (đủ 3 model trên NYU & KITTI)\n• Dữ liệu Ablation Lotus\n• Bộ Slide báo cáo cuối kỳ",
                "~80%\n(Xong 100% benchmark 3 model; còn Ablation ens=5 & Slide cuối)",
            ],
            [
                "Phạm Đức Mạnh\n(20225361)",
                "Marigold\n(Multi-step Diffusion)",
                "• Benchmark Marigold (s10, e5) NYU & KITTI\n• Ablation steps {1,4,10,50} & ens {1,5,10}\n• Thu thập real_photos/ & biểu đồ Pareto",
                "• preds/marigold_* (.npy + perf.json)\n• Dữ liệu Ablation Marigold\n• Bộ ảnh thật & biểu đồ Pareto",
                "[Cập nhật %]\nĐang triển khai",
            ],
            [
                "Nguyễn Đức Quang\n(20250756E)",
                "DepthFM\n(Flow Matching)",
                "• Benchmark DepthFM (s2/4, e4) NYU & KITTI\n• Ablation 1-step vs multi-step & ens\n• Chuẩn hóa FPS/VRAM cùng 1 GPU\n• Viết eval/visualize.py (lưới biên)",
                "• preds/depthfm_* (.npy + perf.json)\n• Bảng hiệu năng cùng 1 GPU\n• Lưới trực quan & phân tích lỗi",
                "[Cập nhật %]\nĐang triển khai",
            ],
        ],
        col_widths=[2.05, 1.75, 3.55, 3.18, 2.10],
        font_size=9.5,
        header_size=10.5,
        highlight_rows={0, 1},
    )

    add_rect(s7, 0.35, 6.22, 12.63, 0.54, GREEN_BG, line_color=GREEN_TXT, rounded=True)
    add_text_box(
        s7,
        0.55,
        6.30,
        12.2,
        0.38,
        text="✓ Mốc đạt được: Đã hoàn tất 100% dữ liệu chung, hệ thống đánh giá, và benchmark độ chính xác đầy đủ cho 4/6 mô hình (Pix2Pix, Lotus-G, Lotus-D, DA-V2-Base).",
        font_size=11.5,
        bold=True,
        color=GREEN_TXT,
    )

    # =========================================================================
    # SLIDE 8: KẾT QUẢ 1 — PIPELINE DỮ LIỆU & ĐÁNH GIÁ CHUNG (Đức)
    # =========================================================================
    s8 = add_hust_chrome(
        prs, "07. KẾT QUẢ 1 — PIPELINE DỮ LIỆU & HỆ THỐNG ĐÁNH GIÁ CHUNG", 8, "Hoàng Trần Minh Đức"
    )

    tf_s8 = add_text_box(s8, 0.42, 1.05, 6.0, 5.65)
    add_bullets(
        tf_s8,
        [
            (
                "Khóa dữ liệu NYU Depth v2 (1,449 cặp, 480×640): ",
                "Giải nén từ file gốc 2.8 GB, lọc bỏ rawDepths bị thủng lỗ, sửa lỗi xoay trục HDF5 (C,W,H) → (480,640,3) để ảnh đứng thẳng đúng chiều.",
            ),
            (
                "Tách tập chống rò rỉ dữ liệu test: ",
                "Chia đúng Eigen Split (795/654, 0% trùng), tách tiếp nội bộ 715 train / 80 val (seed=42) để chọn best.pt, giữ 654 test sạch 100%; cố định 100 ảnh nyu_ablation_100.txt.",
            ),
            (
                "Chuẩn hóa KITTI Eigen Test (652 cặp uint16): ",
                "Bảo toàn PNG 16-bit gốc (d = uint16 / 256.0), lọc 84.72% pixel LiDAR khuyết, hỗ trợ đủ 5 biến thể kích thước bằng Garg Crop theo tỷ lệ.",
            ),
            (
                "Cửa sổ trượt ngang trộn cosine cho ảnh siêu rộng: ",
                "Tự trượt khung vuông H×H dọc ảnh KITTI (1242×375) rồi trộn mượt cosine để không ép méo phối cảnh khi suy luận Pix2Pix.",
            ),
            (
                "Hệ thống chấm điểm chung eval/evaluate.py: ",
                "Đọc chuẩn Data Contract (preds/<config>/*.npy + perf.json), hỗ trợ cả 3 output_space (depth, disparity, metric_depth) & xuất CSV tự động.",
            ),
        ],
        font_size=11.5,
        space_after=9,
    )

    add_rect(s8, 6.55, 1.00, 6.40, 5.75, SOFT_GRAY, line_color=BORDER_GRAY, rounded=True)
    sanity_img = RESULTS_DIR / "data_sanity_check.png"
    if sanity_img.exists():
        add_picture_fit(s8, sanity_img, 6.65, 1.08, 6.20, 5.20)
    add_text_box(
        s8,
        6.65,
        6.32,
        6.20,
        0.38,
        text="Xác minh trực quan: NYU đứng thẳng khớp pixel depth; KITTI LiDAR thưa đúng chuẩn",
        font_size=9.5,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 9: KẾT QUẢ 2 — HUẤN LUYỆN & ABLATION PIX2PIX (Đức)
    # =========================================================================
    s9 = add_hust_chrome(
        prs, "08. KẾT QUẢ 2 — HUẤN LUYỆN & 2 ABLATION PIX2PIX (NVIDIA L4)", 9, "Hoàng Trần Minh Đức"
    )

    add_styled_table(
        s9,
        0.40,
        0.96,
        12.53,
        2.05,
        headers=[
            "Cấu hình Pix2Pix",
            "Tham số G (+D) | Train time",
            "Best Val Ep\n(80 NYU)",
            "NYU Test direct\nAbsRel / RMSE / δ₁",
            "NYU Test aligned\nAbsRel / RMSE / δ₁",
            "NYU Abl-100 aligned\nAbsRel / δ₁",
            "KITTI aligned\nAbsRel / δ₁",
        ],
        rows=[
            [
                "pix2pix_nyu_256 (cGAN+L1)",
                "54.41M (+2.77M) | 18.1p",
                "Ep 170",
                "0.2846 / 0.923 / 52.3%",
                "0.2120 / 0.660 / 68.7%",
                "0.2031 / 69.6%",
                "0.4418 / 35.2%",
            ],
            [
                "pix2pix_nyu_256_l1only",
                "54.41M | 17.6p",
                "Ep 25",
                "0.3033 / 0.975 / 48.9%",
                "0.2140 / 0.664 / 67.6%",
                "0.2091 / 67.9%",
                "0.4419 / 34.8%",
            ],
            [
                "pix2pix_nyu_512 (cGAN+L1)",
                "66.99M (+2.77M) | 41.1p",
                "Ep 105",
                "0.2878 / 0.949 / 50.2%",
                "0.2159 / 0.673 / 68.2%",
                "0.2098 / 68.7%",
                "0.4682 / 32.3%",
            ],
        ],
        col_widths=[2.25, 2.05, 1.05, 1.95, 1.95, 1.68, 1.60],
        font_size=9.5,
        header_size=9.5,
        highlight_rows={0},
        col_aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 6,
    )

    curves_img = RESULTS_DIR / "pix2pix_training_curves.png"
    if curves_img.exists():
        add_picture_fit(s9, curves_img, 0.40, 3.10, 12.53, 2.85)

    add_rect(s9, 0.40, 6.02, 12.53, 0.74, SOFT_PINK, line_color=HUST_RED, rounded=True)
    tf_s9 = add_text_box(s9, 0.55, 6.07, 12.2, 0.64)
    add_bullets(
        tf_s9,
        [
            (
                "Ablation 1 (cGAN+L1 vs L1-only): ",
                "PatchGAN đóng vai trò điều chuẩn cấu trúc — L1-only bão hòa sớm ở epoch 25, còn cGAN+L1 tiếp tục tối ưu đến epoch 170 (giảm 6.2% AbsRel direct, +3.4% δ₁).",
            ),
            (
                "Ablation 2 (256 vs 512): ",
                "Trên 715 ảnh train có giám sát, tăng lên 512 (66.99M tham số) gây quá khớp nhẹ trên test → 256×256 là điểm tối ưu.",
            ),
        ],
        font_size=10.5,
        space_after=2,
    )

    # =========================================================================
    # SLIDE 10: KẾT QUẢ 3 — PHÂN TÍCH ĐỊNH TÍNH PIX2PIX TRÊN NYU (Đức)
    # =========================================================================
    s10 = add_hust_chrome(
        prs, "09. KẾT QUẢ 3 — PHÂN TÍCH ĐỊNH TÍNH PIX2PIX TRÊN NYU TEST", 10, "Hoàng Trần Minh Đức"
    )

    qual_img = RESULTS_DIR / "pix2pix_qualitative_comparison.png"
    if qual_img.exists():
        add_picture_fit(s10, qual_img, 0.45, 0.94, 12.43, 4.92)

    add_rect(s10, 0.45, 5.95, 12.43, 0.85, SOFT_GRAY, line_color=BORDER_GRAY, rounded=True)
    tf_s10 = add_text_box(s10, 0.60, 6.00, 12.1, 0.75)
    add_bullets(
        tf_s10,
        [
            (
                "Độ sắc nét biên: ",
                "L1-only nhòe biên nặng (ghế, khung cửa, giá sách hòa vào nền); cGAN+L1 (256) giữ hình khối rõ nét, đạt direct AbsRel = 0.10–0.15 ở cảnh phòng chuẩn (#00554, #00972).",
            ),
            (
                "Lỗi điển hình: ",
                "Nhiễu hạt PatchGAN nhẹ trên tường phẳng; sai lệch tại cửa sổ ngược sáng (#00188) và bề mặt tối phản xạ.",
            ),
        ],
        font_size=10.8,
        space_after=3,
    )

    # =========================================================================
    # SLIDE 11: KẾT QUẢ 4 — CROSS-DOMAIN SHIFT NYU -> KITTI (Đức)
    # =========================================================================
    s11 = add_hust_chrome(
        prs, "10. KẾT QUẢ 4 — PHÂN TÍCH CROSS-DOMAIN SHIFT (NYU → KITTI)", 11, "Hoàng Trần Minh Đức"
    )

    kitti_img = RESULTS_DIR / "pix2pix_kitti_cross_domain.png"
    if kitti_img.exists():
        add_picture_fit(s11, kitti_img, 0.40, 0.94, 12.53, 2.75)

    drift_img = MONITOR_DIR / "drift_pix2pix_nyu_test_vs_pix2pix_kitti_test.png"
    if drift_img.exists():
        add_picture_fit(s11, drift_img, 0.40, 3.76, 7.65, 3.05)

    add_card(
        s11,
        8.22,
        3.78,
        4.70,
        3.00,
        "Bằng chứng định lượng (KS-Test 2 mẫu)",
        [
            (
                "Covariate Shift (11/11 đặc trưng): ",
                "p < 0.002 — tỷ lệ khung hình 1.33 → 3.31 (KS=1.00), mật độ biên tăng +59% (KS=0.65).",
            ),
            (
                "Prediction Collapse: ",
                "Dù KITTI sâu tới 80m, dự đoán Pix2Pix kẹt tại 2.58m ± 0.24m (p95 = 3.91m).",
            ),
            (
                "Lỗi vật lý: ",
                "Nhận nhầm bầu trời sáng thành trần nhà gần → khẳng định cần mô hình tiền huấn luyện (Lotus, Marigold, DepthFM).",
            ),
        ],
        accent_color=HUST_RED,
        bg_color=SOFT_PINK,
        title_size=12,
        body_size=10.5,
    )

    # =========================================================================
    # SLIDE 12: KẾT QUẢ 5 — LOTUS (G & D), DA-V2 & ĐỐI CHIẾU TỔNG HỢP (Hương & Đức)
    # =========================================================================
    s12 = add_hust_chrome(
        prs,
        "11. KẾT QUẢ 5 — LOTUS (G & D), DA-V2 & ĐỐI CHIẾU TỔNG HỢP",
        12,
        "Hương (20251084E) & Đức",
    )

    add_styled_table(
        s12,
        0.40,
        0.98,
        12.53,
        2.75,
        headers=[
            "Mô hình (Phụ trách)",
            "Cơ chế / Không gian",
            "NYU Test (654, aligned)\nAbsRel ↓ / RMSE ↓ / δ₁ ↑ / δ₃ ↑",
            "KITTI Test (652, aligned)\nAbsRel ↓ / RMSE ↓ / δ₁ ↑ / δ₃ ↑",
            "Độ tụt δ₁\n(NYU → KITTI)",
        ],
        rows=[
            [
                "Depth-Anything-V2-Base\n(Hương — 20251084E)",
                "Baseline Discriminative\n(disparity)",
                "0.0576 / 0.286 / 95.89% / 99.61%",
                "0.0847 / 3.605 / 93.46% / 99.69%",
                "-2.43%",
            ],
            [
                "Lotus-G\n(Hương — 20251084E)",
                "1-step Diffusion (sinh)\n(disparity)",
                "0.0641 / 0.311 / 94.99% / 99.58%",
                "0.0851 / 4.006 / 92.24% / 99.64%",
                "-2.75%",
            ],
            [
                "Lotus-D\n(Hương — 20251084E)",
                "1-step Diffusion (hồi quy)\n(depth)",
                "0.0654 / 0.271 / 94.82% / 99.65%",
                "0.0933 / 3.075 / 92.81% / 99.66%",
                "-2.01%",
            ],
            [
                "Pix2Pix 256 (cGAN+L1)\n(Đức — 20250792E)",
                "cGAN supervised NYU\n(metric_depth)",
                "0.2120 / 0.660 / 68.72% / 96.91%",
                "0.4418 / 9.144 / 35.18% / 83.90%",
                "-33.54%",
            ],
        ],
        col_widths=[2.50, 2.25, 3.25, 3.25, 1.28],
        font_size=10,
        header_size=10,
        highlight_rows={0, 1, 2},
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
        ],
    )

    add_card(
        s12,
        0.40,
        3.92,
        4.05,
        2.82,
        "1. Bước nhảy vọt từ tiền huấn luyện",
        [
            (
                "NYU (in-domain): ",
                "Lotus giảm AbsRel gấp 3.3× (0.2120 → 0.0641) và tăng δ₁ thêm +26.3% so với Pix2Pix.",
            ),
            (
                "KITTI (zero-shot): ",
                "Lotus giảm AbsRel gấp 5.2× và vượt +57.6% δ₁ (35.2% → 92.8%).",
            ),
        ],
        accent_color=HUST_RED,
        title_size=11.5,
        body_size=10.5,
    )
    add_card(
        s12,
        4.64,
        3.92,
        4.05,
        2.82,
        "2. Lotus-G (sinh) vs Lotus-D (hồi quy)",
        [
            (
                "Lotus-G thắng AbsRel: ",
                "0.0641 NYU & 0.0851 KITTI — sát nút baseline DA-V2 (0.0847).",
            ),
            (
                "Lotus-D vô địch RMSE: ",
                "0.271m NYU & 3.075m KITTI (thấp hơn DA-V2 14.7% & Lotus-G 23.2%), độ tụt δ₁ thấp nhất (-2.01%).",
            ),
        ],
        accent_color=BLUE_ACCENT,
        title_size=11.5,
        body_size=10.5,
    )
    add_card(
        s12,
        8.88,
        3.92,
        4.05,
        2.82,
        "3. Vai trò thực tế của output_space",
        [
            (
                "Kiểm chứng sống: ",
                "Khi sửa DA-V2-Base từ depth về đúng disparity, KITTI AbsRel giảm 0.3101 → 0.0847 (δ₁: 45.5% → 93.5%).",
            ),
            (
                "Ghi chú hiệu năng: ",
                "FPS / Latency / VRAM sẽ đo chuẩn hóa cùng 1 loại GPU ở giai đoạn sau.",
            ),
        ],
        accent_color=GREEN_TXT,
        title_size=11.5,
        body_size=10.5,
    )

    # =========================================================================
    # SLIDE 13: HẠ TẦNG KỸ THUẬT & TÁI LẬP MLOPS (Đức)
    # =========================================================================
    s13 = add_hust_chrome(
        prs, "12. HẠ TẦNG KỸ THUẬT & ĐẢM BẢO TÁI LẬP (MLOPS)", 13, "Hoàng Trần Minh Đức"
    )

    mlops_cards = [
        (
            "Quản lý Cấu hình & Pipeline",
            HUST_RED,
            [
                (
                    "Hydra + OmegaConf: ",
                    "Tách YAML configs/ (experiment=cgan_l1 | l1_only | cgan_l1_512), tự lưu snapshot train_config.yaml.",
                ),
                (
                    "DVC DAG (dvc.yaml): ",
                    "Khai báo tái lập 5 bước prepare → train → infer → evaluate → drift.",
                ),
                ("Tracking & Profiling: ", "W&B + TensorBoard fallback + PyTorch Profiler trace."),
            ],
        ),
        (
            "Kiểm thử Tự động & CI/CD",
            BLUE_ACCENT,
            [
                (
                    "Pytest + Coverage: ",
                    "17/17 unit tests PASSED, độ phủ 74% (api 93%, networks 95%).",
                ),
                (
                    "Ruff & Pre-commit: ",
                    "0 lỗi lint; tự chặn file > 2 MB & định dạng code trước khi commit.",
                ),
                (
                    "3 GitHub Actions: ",
                    "CI (Py 3.10/3.12), Auto Docker Build (/health smoke test), CML tự xuất bảng kết quả.",
                ),
            ],
        ),
        (
            "Tối ưu ONNX & Online Serving",
            GREEN_TXT,
            [
                (
                    "FastAPI + Pydantic: ",
                    "Endpoint /health, /predict (hỗ trợ cả .pt & .onnx), /metrics + Dockerfile.",
                ),
                (
                    "ONNX Runtime CPU: ",
                    "Tăng tốc 2.34× (232.9 ms → 99.6 ms, 10 FPS), sai lệch < 0.000002 m.",
                ),
                (
                    "INT8 Quantization: ",
                    "Tăng tốc 2.26× trên CPU với sai số trung bình chỉ 2.7 mm.",
                ),
            ],
        ),
        (
            "Tự động hóa Cloud GPU & Drift",
            RGBColor(0xB4, 0x53, 0x09),
            [
                (
                    "Colab Pro CLI (colab_sync.py): ",
                    "Đóng gói source ~168 KB, cấp phát L4, train/pull & tự tắt VM (tổng chỉ 5.63 CU).",
                ),
                ("Nhật ký tái hiện: ", "Xuất log chạy thành colab_pro_run_log.ipynb."),
                (
                    "KS-Test Drift Monitor: ",
                    "Đo định lượng Covariate & Prediction Drift (NYU vs KITTI: 11/11 drift).",
                ),
            ],
        ),
    ]
    positions = [(0.45, 1.05), (6.80, 1.05), (0.45, 4.02), (6.80, 4.02)]
    for (m_title, m_col, m_bul), (px, py) in zip(mlops_cards, positions, strict=True):
        add_card(
            s13, px, py, 6.08, 2.72, m_title, m_bul, accent_color=m_col, title_size=13, body_size=11
        )

    # =========================================================================
    # SLIDE 14: KẾ HOẠCH HOÀN THIỆN GIAI ĐOẠN CUỐI
    # =========================================================================
    s14 = add_hust_chrome(prs, "13. KẾ HOẠCH HOÀN THIỆN GIAI ĐOẠN CUỐI", 14, "Lộ trình về đích")

    roadmap = [
        (
            "1. Marigold & DepthFM",
            "Mạnh & Quang",
            HUST_RED,
            [
                (
                    "Benchmark chính: ",
                    "Xuất preds/ (.npy + perf.json) trên NYU (654) & KITTI (652).",
                ),
                (
                    "Ablation 100 ảnh: ",
                    "Marigold (steps & ensemble) và DepthFM (1-step vs multi-step).",
                ),
                ("Ảnh thực tế: ", "Hoàn thiện 10–15 ảnh real_photos/ (kính, gương, thiếu sáng)."),
            ],
        ),
        (
            "2. Ablation Lotus & Slide cuối",
            "Hương (20251084E)",
            BLUE_ACCENT,
            [
                (
                    "Ablation 100 ảnh: ",
                    "Chạy bổ sung Lotus-G (ens=5) vs ens=1 vs Lotus-D trên nyu_ablation_100.txt.",
                ),
                ("Ghi rõ phiên bản: ", "Chốt tên checkpoint chính xác (v1/v2) cho bảng báo cáo."),
                (
                    "Slide cuối kỳ: ",
                    "Cập nhật đủ 5 mô hình & sửa nốt các lỗi nhỏ bản cũ (typo, hình Lotus).",
                ),
            ],
        ),
        (
            "3. Hiệu năng cùng GPU & Trực quan",
            "Quang & Mạnh",
            RGBColor(0xB4, 0x53, 0x09),
            [
                (
                    "Chuẩn hóa FPS / VRAM: ",
                    "Đo độc lập toàn bộ 5 mô hình trên cùng 1 loại GPU (reset peak VRAM).",
                ),
                ("Biểu đồ Pareto: ", "Vẽ đường đánh đổi Latency (trục log) vs δ₁ / AbsRel."),
                (
                    "Lưới định tính: ",
                    "Viết eval/visualize.py zoom-in biên vật thể & phân tích lỗi.",
                ),
            ],
        ),
        (
            "4. Demo Gradio 3D & Tổng hợp",
            "Đức (20250792E)",
            GREEN_TXT,
            [
                (
                    "Ứng dụng demo/app.py: ",
                    "Upload ảnh thật → hiển thị Depth Map + xoay 3D Point Cloud (Plotly).",
                ),
                ("Video dự phòng: ", "Quay video demo 30–60 giây chất lượng cao."),
                ("Tổng duyệt: ", "Chạy chung evaluate.py gom bảng cuối kỳ & luyện Q&A toàn nhóm."),
            ],
        ),
    ]
    for (r_title, r_owner, r_col, r_bul), (px, py) in zip(roadmap, positions, strict=True):
        add_card(
            s14,
            px,
            py,
            6.08,
            2.72,
            f"{r_title}  —  {r_owner}",
            r_bul,
            accent_color=r_col,
            title_size=12,
            body_size=10.8,
        )

    # =========================================================================
    # SLIDE 15: THANK YOU SLIDE (Official HUST Split Style)
    # =========================================================================
    s15 = prs.slides.add_slide(prs.slide_layouts[6])
    s15.background.fill.solid()
    s15.background.fill.fore_color.rgb = WHITE

    add_rect(s15, 0.0, 0.0, 4.85, 7.5, HUST_RED)
    add_rect(s15, 4.85, 0.0, 0.08, 7.5, HUST_GOLD)
    add_text_box(
        s15,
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
        s15,
        0.35,
        3.85,
        4.15,
        0.9,
        text="TRƯỜNG ĐẠI HỌC BÁCH KHOA HÀ NỘI\nHANOI UNIVERSITY OF SCIENCE AND TECHNOLOGY",
        font_size=11,
        bold=True,
        color=RGBColor(0xFD, 0xE6, 0x8A),
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s15,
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
        s15,
        5.4,
        2.55,
        7.4,
        1.0,
        text="THANK YOU !",
        font_size=48,
        bold=True,
        color=HUST_RED,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s15,
        5.4,
        3.75,
        7.4,
        0.6,
        text="Cảm ơn Thầy/Cô và các bạn đã lắng nghe — Nhóm 2 sẵn sàng trả lời Q&A",
        font_size=15,
        bold=False,
        color=TEXT_DARK,
        align=PP_ALIGN.CENTER,
    )
    add_text_box(
        s15,
        5.4,
        4.60,
        7.4,
        0.4,
        text="GitHub: https://github.com/minhducht239/depth_estimation_project",
        font_size=12,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(
        f"[OK] Saved {len(prs.slides)}-slide HUST presentation -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)"
    )
    return OUT_PPTX


if __name__ == "__main__":
    build_presentation()
