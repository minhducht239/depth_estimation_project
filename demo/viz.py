"""2D/3D visualisation helpers: colormaps, colorbars, illustrations, Plotly point cloud."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from demo.geometry import SceneGeometry  # noqa: E402

COLORMAPS = ("Spectral_r", "turbo", "inferno", "magma", "viridis", "gray")


def robust_range(arr: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> tuple[float, float]:
    vmin, vmax = np.percentile(arr, [lo, hi])
    return float(vmin), float(max(vmax, vmin + 1e-6))


def colorize(
    arr: np.ndarray, cmap: str, vmin: float, vmax: float, near_is_high: bool
) -> np.ndarray:
    """Map a depth/disparity array to RGB so that NEAR is always the warm end of the cmap.

    near_is_high=True for disparity (larger = closer), False for metric depth.
    """
    norm = np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)
    if not near_is_high:
        norm = 1.0 - norm
    # Spectral_r / turbo / inferno ... : high value = warm/bright  -> near = warm
    rgba = matplotlib.colormaps[cmap](norm)
    return (rgba[..., :3] * 255).astype(np.uint8)


def depth_colorbar_figure(
    depth_m: np.ndarray, cmap: str, vmin: float, vmax: float, title: str
) -> plt.Figure:
    """Horizontal colorbar in metres + depth histogram (fraction of pixels per depth)."""
    fig, (ax_hist, ax_bar) = plt.subplots(
        2, 1, figsize=(7.5, 2.6), gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True
    )
    bins = np.linspace(vmin, vmax, 60)
    counts, edges = np.histogram(np.clip(depth_m, vmin, vmax), bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    norm = 1.0 - (centers - vmin) / (vmax - vmin)  # near = warm, as in colorize()
    ax_hist.bar(
        centers,
        counts / counts.sum() * 100,
        width=edges[1] - edges[0],
        color=matplotlib.colormaps[cmap](norm),
    )
    med = float(np.median(depth_m))
    ax_hist.axvline(med, color="k", lw=1, ls="--")
    ax_hist.text(med, ax_hist.get_ylim()[1] * 0.9, f" trung vị {med:.2f} m", fontsize=8)
    ax_hist.set_ylabel("% pixel", fontsize=8)
    ax_hist.set_xlim(vmin, vmax)
    ax_hist.set_title(title, fontsize=9)
    ax_hist.tick_params(labelsize=7)
    ax_hist.set_xticklabels([])

    gradient = 1.0 - np.linspace(0, 1, 256)[None, :]
    ax_bar.imshow(gradient, aspect="auto", cmap=cmap, extent=[vmin, vmax, 0, 1])
    ax_bar.set_yticks([])
    ax_bar.set_xlabel("Độ sâu (m)  —  gần ← → xa", fontsize=8)
    ax_bar.tick_params(labelsize=7)
    return fig


def relative_colorbar_figure(cmap: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 0.9), constrained_layout=True)
    ax.imshow(np.linspace(1, 0, 256)[None, :], aspect="auto", cmap=cmap, extent=[0, 1, 0, 1])
    ax.set_yticks([])
    ax.set_xticks([0, 1], ["gần (disparity cao)", "xa (disparity thấp)"], fontsize=8)
    ax.set_title("Độ sâu tương đối — không có đơn vị (affine-invariant)", fontsize=9)
    return fig


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color=(255, 0, 80), alpha=0.75) -> np.ndarray:
    out = rgb.copy()
    out[mask] = (alpha * np.array(color) + (1 - alpha) * out[mask]).astype(np.uint8)
    return out


def heatmap_with_colorbar(arr: np.ndarray, cmap: str, label: str, title: str) -> np.ndarray:
    """Render an array as an RGB image with a colorbar (returns uint8 image)."""
    h, w = arr.shape
    fig, ax = plt.subplots(figsize=(6.4, 6.4 * h / w + 0.6), constrained_layout=True)
    vmin, vmax = robust_range(arr, 1, 99)
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def label_image(img: np.ndarray, text: str) -> np.ndarray:
    """Burn a caption bar on top of an image (keeps gallery thumbnails self-explanatory)."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    h, w = img.shape[:2]
    bar = max(22, h // 14)
    canvas = Image.fromarray(np.vstack([np.full((bar, w, 3), 24, np.uint8), img]))
    # DejaVu Sans ships with matplotlib and covers Vietnamese diacritics (cv2 fonts don't)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), int(bar * 0.62))
    ImageDraw.Draw(canvas).text((8, bar * 0.15), text, fill=(255, 255, 255), font=font)
    return np.asarray(canvas)


def pointcloud_figure(scene: SceneGeometry, max_points: int = 60000, show_rays: bool = True):
    """Interactive Plotly point cloud with the camera frustum and a few back-projection rays."""
    import plotly.graph_objects as go

    pts = scene.points.reshape(-1, 3)[scene.valid.ravel()]
    cols = scene.colors.reshape(-1, 3)[scene.valid.ravel()]
    if len(pts) > max_points:
        sel = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts, cols = pts[sel], cols[sel]

    # Plot axes: x = X (right), y = Z (forward, depth), z = -Y (up)
    def P(a):  # noqa: N802
        a = np.asarray(a)
        return a[..., 0], a[..., 2], -a[..., 1]

    x, y, z = P(pts)
    color_str = [f"rgb({r},{g},{b})" for r, g, b in cols]
    traces = [
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="markers",
            marker={"size": 1.6, "color": color_str},
            hoverinfo="skip",
            name="Point cloud",
        )
    ]

    K = scene.K
    d = 0.18 * float(np.median(pts[:, 2]))
    corners = np.array(
        [
            [(u - K.cx) / K.fx * d, (v - K.cy) / K.fy * d, d]
            for u, v in [(0, 0), (K.width - 1, 0), (K.width - 1, K.height - 1), (0, K.height - 1)]
        ]
    )
    seg = []
    for c in corners:
        seg += [np.zeros(3), c, np.full(3, np.nan)]
    seg += [*corners, corners[0], np.full(3, np.nan)]
    fx_, fy_, fz_ = P(np.array(seg))
    traces.append(
        go.Scatter3d(
            x=fx_,
            y=fy_,
            z=fz_,
            mode="lines",
            line={"color": "#e5484d", "width": 5},
            name="Camera (frustum)",
        )
    )
    traces.append(
        go.Scatter3d(
            x=[0],
            y=[0],
            z=[0],
            mode="markers+text",
            text=["Camera O"],
            marker={"size": 5, "color": "#e5484d"},
            textposition="top center",
            name="Tâm quang học",
        )
    )

    if show_rays:
        grid = scene.points
        h, w = grid.shape[:2]
        ray = []
        for fu, fv in [(0.2, 0.3), (0.5, 0.5), (0.8, 0.35), (0.3, 0.8), (0.75, 0.8)]:
            r, c = int(fv * (h - 1)), int(fu * (w - 1))
            if scene.valid[r, c]:
                ray += [np.zeros(3), grid[r, c], np.full(3, np.nan)]
        if ray:
            rx, ry, rz = P(np.array(ray))
            traces.append(
                go.Scatter3d(
                    x=rx,
                    y=ry,
                    z=rz,
                    mode="lines",
                    line={"color": "#ffb224", "width": 3, "dash": "dash"},
                    name="Tia chiếu ngược",
                )
            )

    fig = go.Figure(traces)
    fig.update_layout(
        height=620,
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        legend={"orientation": "h", "y": 1.02, "x": 0},
        scene={
            "aspectmode": "data",
            "xaxis": {"title": "X (m)"},
            "yaxis": {"title": "Z – độ sâu (m)"},
            "zaxis": {"title": "Y (m)"},
            "camera": {"eye": {"x": -0.9, "y": -1.6, "z": 0.7}, "up": {"x": 0, "y": 0, "z": 1}},
        },
    )
    return fig
