"""Interactive Depth Anything V2 demo: before/after, 3D point cloud, 3D parallax.

Run:  python -m demo.app            (http://127.0.0.1:7860)
      python -m demo.app --share    (temporary public link)
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from demo import explain
from demo.depth_engine import MODEL_IDS, DepthEngine, DepthResult
from demo.geometry import PRESETS, Intrinsics, build_scene, export_mesh_glb, export_pointcloud_ply
from demo.parallax import (
    displacement_map,
    inpaint_holes,
    render_frames,
    warp_view,
)
from demo.viz import (
    COLORMAPS,
    colorize,
    depth_colorbar_figure,
    heatmap_with_colorbar,
    label_image,
    overlay_mask,
    pointcloud_figure,
    relative_colorbar_figure,
    robust_range,
)

EXAMPLES_DIR = Path(__file__).parent / "examples"
OUT_DIR = Path(tempfile.gettempdir()) / "depth_demo_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LATEX = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "$", "right": "$", "display": False},
]
DOMAIN_CHOICES = [
    ("Tự động (theo tỉ lệ khung)", "auto"),
    ("Trong nhà", "indoor"),
    ("Ngoài trời", "outdoor"),
]
INTRINSIC_CHOICES = [
    ("Ước lượng từ FOV", "fov"),
    ("NYU Kinect (đã hiệu chuẩn)", "nyu"),
    ("KITTI (đã hiệu chuẩn)", "kitti"),
]
TRAJ_CHOICES = [("Vòng tròn", "circle"), ("Lắc ngang", "swing"), ("Dolly tiến–lùi", "dolly")]

ENGINE = DepthEngine()


# ----------------------------------------------------------------------------- helpers
def _require(result: DepthResult | None) -> DepthResult:
    if result is None:
        raise gr.Error("Hãy tải ảnh lên và bấm « Ước lượng độ sâu » trước.")
    return result


def _intrinsics(result: DepthResult, mode: str, fov: float) -> Intrinsics:
    h, w = result.metric.shape
    if mode in PRESETS:
        left, top, cw, ch = result.crop
        return PRESETS[mode].scaled(*result.source_size).cropped(left, top, cw, ch).scaled(w, h)
    return Intrinsics.from_fov(w, h, fov)


def _guess_intrinsics_mode(path: str | None) -> str:
    name = Path(path).name.lower() if path else ""
    if name.startswith("nyu"):
        return "nyu"
    if name.startswith("kitti"):
        return "kitti"
    return "fov"


# ----------------------------------------------------------------------------- tab 1
def before_after(result: DepthResult | None, source: str, cmap: str):
    if result is None:
        return None, None
    if source == "relative":
        vmin, vmax = robust_range(result.relative)
        depth_rgb = colorize(result.relative, cmap, vmin, vmax, near_is_high=True)
        fig = relative_colorbar_figure(cmap)
    else:
        vmin, vmax = robust_range(result.metric)
        depth_rgb = colorize(result.metric, cmap, vmin, vmax, near_is_high=False)
        fig = depth_colorbar_figure(
            result.metric,
            cmap,
            vmin,
            vmax,
            f"Phân bố độ sâu — DAv2-Metric-{result.domain.capitalize()}",
        )
    plt.close("all")
    return (result.rgb, depth_rgb), fig


def run_depth(image_path: str | None, domain_choice: str, source: str, cmap: str):
    if not image_path:
        raise gr.Error("Chưa có ảnh đầu vào.")
    image = Image.open(image_path)
    t0 = time.perf_counter()
    result = ENGINE.run(image, domain_choice)
    total = (time.perf_counter() - t0) * 1000
    h, w = result.metric.shape
    m = result.metric
    sw, sh = result.source_size
    trim_note = f" · đã cắt viền đồng màu từ {sw}×{sh}" if (w, h) != (sw, sh) else ""
    info = (
        f"| | |\n|---|---|\n"
        f"| Kích thước | {w}×{h} (tỉ lệ {w / h:.2f}){trim_note} |\n"
        f"| Miền | **{'Ngoài trời' if result.domain == 'outdoor' else 'Trong nhà'}** |\n"
        f"| Mô hình tương đối | `{MODEL_IDS['relative'].split('/')[-1]}` — "
        f"{result.latency_ms['relative']:.0f} ms |\n"
        f"| Mô hình mét | `{MODEL_IDS[result.domain].split('/')[-1]}` — "
        f"{result.latency_ms['metric']:.0f} ms |\n"
        f"| Thiết bị | {result.device} · tổng {total:.0f} ms |\n"
        f"| Độ sâu (m) | min {m.min():.2f} · trung vị {np.median(m):.2f} · max {m.max():.2f} |\n"
    )
    slider, fig = before_after(result, source, cmap)
    return result, info, slider, fig, gr.update(value=_guess_intrinsics_mode(image_path))


# ----------------------------------------------------------------------------- tab 2
def build_pointcloud(result, intr_mode, fov, edge_thr, n_points):
    result = _require(result)
    K = _intrinsics(result, intr_mode, fov)
    scene = build_scene(
        result.rgb,
        result.metric,
        K,
        target_points=int(n_points) * 1000,
        edge_threshold=float(edge_thr),
        exclude=result.sky,
    )

    # Step-by-step illustration built from THIS image
    h, w = scene.valid.shape
    vmin, vmax = robust_range(result.metric)
    depth_small = np.asarray(
        Image.fromarray(
            colorize(result.metric, "Spectral_r", vmin, vmax, near_is_high=False)
        ).resize((w, h))
    )
    removed = ~scene.valid
    steps = [
        (label_image(scene.colors, "① Ảnh RGB (u, v)"), "① Ảnh RGB: mỗi pixel (u, v) có màu"),
        (label_image(depth_small, "② Độ sâu Z (m)"), "② DAv2-Metric dự đoán Z cho từng pixel"),
        (
            label_image(
                overlay_mask(scene.colors, removed), f"③ Loại bỏ: {removed.mean():.1%} pixel"
            ),
            "③ Đỏ = flying pixels ở biên vật thể + bầu trời (Z → ∞) bị loại",
        ),
    ]

    fig = pointcloud_figure(scene)
    stem = f"scene_{int(time.time() * 1000)}"
    glb = export_mesh_glb(scene, OUT_DIR / f"{stem}.glb")
    ply = export_pointcloud_ply(scene, OUT_DIR / f"{stem}.ply")
    pts = scene.points[scene.valid]
    extent = pts.max(axis=0) - pts.min(axis=0)
    info = (
        f"**{scene.n_valid:,} điểm 3D** (từ lưới {w}×{h}) · fx = {scene.K.fx:.1f} px · "
        f"FOV ngang ≈ {scene.K.hfov_deg:.1f}° · kích thước cảnh ≈ "
        f"{extent[0]:.2f} × {extent[1]:.2f} × {extent[2]:.2f} m (rộng × cao × sâu)"
    )
    return steps, fig, str(glb), [str(glb), str(ply)], info


# ----------------------------------------------------------------------------- tab 3
def _parallax_inputs(result: DepthResult, max_side: int = 640):
    h, w = result.metric.shape
    s = min(1.0, max_side / max(h, w))
    nw, nh = (round(w * s) // 2) * 2, (round(h * s) // 2) * 2  # even dims for H.264
    rgb = np.asarray(Image.fromarray(result.rgb).resize((nw, nh), Image.BICUBIC))
    depth = np.asarray(Image.fromarray(result.metric).resize((nw, nh), Image.BILINEAR))
    return rgb, depth.astype(np.float32)


def build_parallax(
    result, intr_mode, fov, trajectory, amplitude_pct, duration_s, progress=gr.Progress()
):
    import imageio.v2 as imageio

    result = _require(result)
    rgb, depth = _parallax_inputs(result)
    h, w = depth.shape
    K = _intrinsics(result, intr_mode, fov).scaled(w, h)
    ratio = float(amplitude_pct) / 100.0
    tx = ratio * float(np.median(depth))

    # Illustration from THIS image: shift map -> holes -> inpainted
    disp = displacement_map(depth, K, tx)
    warped = warp_view(rgb, depth, K, (tx, 0.0, 0.0))
    holes_vis = overlay_mask(warped.image, warped.holes, color=(255, 0, 200), alpha=1.0)
    filled = inpaint_holes(warped)
    steps = [
        (
            heatmap_with_colorbar(
                disp, "magma", "Độ dịch |Δu| (pixel)", f"Camera dịch ngang t = {tx * 100:.1f} cm"
            ),
            "① Độ dịch pixel Δu = f·t/Z: vật gần (sáng) dịch nhiều",
        ),
        (
            label_image(holes_vis, f"② Lỗ hổng: {warped.holes.mean():.1%} pixel"),
            "② Sau khi warp + z-buffer: hồng = vùng nền bị lộ (disocclusion)",
        ),
        (label_image(filled, "③ Sau inpainting"), "③ Lấp lỗ hổng bằng inpainting Telea"),
    ]

    fps = 24
    n_frames = max(12, int(duration_s * fps))
    path = OUT_DIR / f"parallax_{int(time.time() * 1000)}.mp4"
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=2)
    frames = render_frames(rgb, depth, K, kind=trajectory, n_frames=n_frames, amplitude_ratio=ratio)
    for frame in progress.tqdm(frames, total=n_frames, desc="Đang dựng khung hình"):
        writer.append_data(frame)
    writer.close()
    info = (
        f"{n_frames} khung · {fps} fps · {w}×{h} · biên độ {tx * 100:.1f} cm "
        f"({amplitude_pct:.1f}% độ sâu trung vị {np.median(depth):.2f} m)"
    )
    return steps, str(path), info


# ----------------------------------------------------------------------------- UI
HEADER = """
# Depth Anything V2: từ một ảnh 2D đến cảnh 3D
Mô hình **tốt nhất** trong benchmark của nhóm (`reports/tao_sinh_anh/benchmarks/final_benchmark_summary_2.csv`):
**NYU δ1 95.9% · AbsRel 0.058 · ~69 ms/ảnh**, **KITTI δ1 93.5%**. Tốt hơn Lotus-G/D và nhanh hơn 4–5 lần.
"""


def build_ui() -> gr.Blocks:
    examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*.png")) + sorted(
        str(p) for p in EXAMPLES_DIR.glob("*.jpg")
    )

    with gr.Blocks(title="Depth Anything V2 Demo") as demo:
        state = gr.State(None)
        gr.Markdown(HEADER)
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="filepath", label="Ảnh đầu vào", height=320)
                domain = gr.Radio(
                    DOMAIN_CHOICES, value="auto", label="Miền cảnh (chọn checkpoint mét)"
                )
                run_btn = gr.Button("Ước lượng độ sâu", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=inp, label="Ảnh mẫu (NYU / KITTI)")
            with gr.Column(scale=1):
                info = gr.Markdown("_Chưa chạy mô hình._")

        with gr.Tabs():
            # ---------------- Tab 1
            with gr.Tab("① So sánh trước / sau"):
                gr.Markdown(explain.BEFORE_AFTER_MD)
                with gr.Row():
                    source = gr.Radio(
                        [("Tương đối (DAv2-Base)", "relative"), ("Mét (DAv2-Metric)", "metric")],
                        value="relative",
                        label="Loại độ sâu",
                    )
                    cmap = gr.Dropdown(list(COLORMAPS), value="Spectral_r", label="Bảng màu")
                slider = gr.ImageSlider(label="Kéo để so sánh: ảnh gốc ↔ độ sâu", max_height=640)
                colorbar = gr.Plot(label="Thang màu")

            # ---------------- Tab 2
            with gr.Tab("② Point cloud 3D"):
                with gr.Accordion("Giải thích & minh họa: từ pixel đến điểm 3D", open=True):
                    gr.Markdown(explain.POINTCLOUD_MD, latex_delimiters=LATEX)
                    gr.HTML(explain.PINHOLE_SVG)
                with gr.Row():
                    intr = gr.Radio(INTRINSIC_CHOICES, value="fov", label="Thông số camera")
                    fov = gr.Slider(
                        30, 120, value=60, step=1, label="FOV ngang (°), dùng khi ước lượng"
                    )
                with gr.Row():
                    edge = gr.Slider(
                        0.05,
                        0.50,
                        value=0.15,
                        step=0.01,
                        label="Ngưỡng lọc flying pixels (bước nhảy disparity)",
                    )
                    res = gr.Slider(20, 200, value=80, step=10, label="Số điểm lưới (nghìn)")
                pc_btn = gr.Button("Dựng point cloud", variant="primary")
                pc_steps = gr.Gallery(
                    label="Minh họa từng bước trên chính ảnh của bạn",
                    columns=3,
                    height=260,
                    object_fit="contain",
                )
                pc_info = gr.Markdown()
                with gr.Row():
                    pc_plot = gr.Plot(label="Point cloud + camera frustum (kéo để xoay)")
                with gr.Row():
                    pc_mesh = gr.Model3D(
                        label="Mesh 3D có màu (.glb)",
                        height=480,
                        clear_color=(0.08, 0.08, 0.1, 1.0),
                    )
                    pc_files = gr.File(
                        label="Tải về (.glb mesh · .ply point cloud)", file_count="multiple"
                    )

            # ---------------- Tab 3
            with gr.Tab("③ Parallax 3D"):
                with gr.Accordion(
                    "Giải thích & minh họa: vì sao ảnh tĩnh “chuyển động” được", open=True
                ):
                    gr.Markdown(explain.PARALLAX_MD, latex_delimiters=LATEX)
                    gr.HTML(explain.PARALLAX_SVG)
                with gr.Row():
                    traj = gr.Radio(TRAJ_CHOICES, value="circle", label="Quỹ đạo camera ảo")
                    amp = gr.Slider(0.5, 10, value=3, step=0.5, label="Biên độ (% độ sâu trung vị)")
                    dur = gr.Slider(1, 6, value=3, step=0.5, label="Thời lượng (giây)")
                px_btn = gr.Button("Tạo video parallax", variant="primary")
                px_steps = gr.Gallery(
                    label="Minh họa từng bước trên chính ảnh của bạn",
                    columns=3,
                    height=300,
                    object_fit="contain",
                )
                px_info = gr.Markdown()
                px_video = gr.Video(label="Video parallax", autoplay=True, loop=True, height=480)

        # ---------------- events
        run_btn.click(
            run_depth, [inp, domain, source, cmap], [state, info, slider, colorbar, intr]
        ).then(
            build_pointcloud,
            [state, intr, fov, edge, res],
            [pc_steps, pc_plot, pc_mesh, pc_files, pc_info],
        )
        for comp in (source, cmap):
            comp.change(before_after, [state, source, cmap], [slider, colorbar])
        pc_btn.click(
            build_pointcloud,
            [state, intr, fov, edge, res],
            [pc_steps, pc_plot, pc_mesh, pc_files, pc_info],
        )
        px_btn.click(
            build_parallax, [state, intr, fov, traj, amp, dur], [px_steps, px_video, px_info]
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Depth Anything V2 interactive demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    args = parser.parse_args()
    build_ui().queue(max_size=16).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        allowed_paths=[str(OUT_DIR)],
        theme=gr.themes.Soft(),
        max_file_size="20mb",
    )


if __name__ == "__main__":
    main()
