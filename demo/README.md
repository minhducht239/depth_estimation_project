# Depth Anything V2 — Interactive Demo

Gradio demo for the best model of the benchmark (DAv2-Base: NYU δ1 95.9 %, AbsRel 0.058).

| Tab | What it shows |
| --- | --- |
| ① So sánh trước / sau | Kéo thanh trượt giữa ảnh gốc và bản đồ độ sâu (tương đối DAv2-Base hoặc mét DAv2-Metric), có thang màu và histogram |
| ② Point cloud 3D | Giải thích mô hình pinhole + minh họa từng bước trên chính ảnh, rồi point cloud Plotly (kèm camera frustum, tia chiếu ngược), mesh `.glb`, tải `.ply` |
| ③ Parallax 3D | Giải thích thị sai + minh họa (bản đồ độ dịch Δu, lỗ hổng disocclusion, inpainting), rồi video MP4 camera ảo chuyển động |

## Chạy

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python -m pip install -r demo\requirements.txt
.\.venv\Scripts\python -m demo.app            # http://127.0.0.1:7860
.\.venv\Scripts\python -m demo.app --share    # thêm link công khai tạm thời
```

Lần chạy đầu tải 3 checkpoint từ Hugging Face (~1.2 GB vào `~/.cache/huggingface`):
`Depth-Anything-V2-Base-hf`, `-Metric-Indoor-Base-hf`, `-Metric-Outdoor-Base-hf`
(giấy phép CC-BY-NC-4.0, chỉ dùng cho học thuật).

## Module

- `depth_engine.py`: nạp model lazy + FP16, cắt viền đồng màu (viền trắng của NYU), chọn checkpoint mét theo tỉ lệ khung (> 1.8 thì Outdoor, cùng ngưỡng với drift warning của API), mặt nạ bầu trời.
- `geometry.py`: intrinsics (FOV / NYU / KITTI đã hiệu chuẩn, có tính đến crop và resize), chiếu ngược, lọc flying pixels theo bước nhảy disparity, xuất `.glb` / `.ply`.
- `parallax.py`: forward warping có z-buffer, inpainting Telea, quỹ đạo camera khép kín.
- `viz.py`, `explain.py`: colormap, colorbar, hình minh họa SVG và nội dung giải thích.

Test: `pytest tests/test_demo_geometry.py` (chỉ cần numpy và OpenCV).
