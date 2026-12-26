# Serving container for Pix2Pix Depth Estimation API — champion ONNX model baked in
FROM python:3.12-slim

ARG GIT_SHA=unknown
ARG MODEL_VERSION=v2_cgan_l1_onnx_fp32

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIX2PIX_CHECKPOINT=/app/checkpoints/pix2pix_nyu_256/generator.onnx \
    PIX2PIX_IMAGE_SIZE=256 \
    PIX2PIX_REGISTRY_PATH=/app/configs/registry.json \
    APP_GIT_SHA=${GIT_SHA} \
    APP_MODEL_VERSION=${MODEL_VERSION}

WORKDIR /app

# Minimal system libs for OpenCV headless & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# CPU PyTorch + serving dependencies
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install numpy Pillow opencv-python-headless pydantic fastapi "uvicorn[standard]" python-multipart onnxruntime tqdm prometheus-client

# Model layer goes BEFORE code: editing api/ or models/ won't re-copy the 218 MB weights.
# Same path as configs/registry.json, so POST /reload {"alias": "champion"} resolves inside the image.
COPY model_store/pix2pix_nyu_256/ ./checkpoints/pix2pix_nyu_256/

# Fail the BUILD (not production) if the weights are missing or corrupt
RUN python -c "import onnxruntime as ort; s = ort.InferenceSession('/app/checkpoints/pix2pix_nyu_256/generator.onnx', providers=['CPUExecutionProvider']); print('ONNX OK, input', s.get_inputs()[0].shape)"

COPY models/ ./models/
COPY api/ ./api/
COPY monitoring/ ./monitoring/
COPY configs/ ./configs/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
