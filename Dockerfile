# Lightweight serving container for Pix2Pix Depth Estimation API (Module 2.2 & 6.2)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIX2PIX_CHECKPOINT="" \
    PIX2PIX_IMAGE_SIZE=256

WORKDIR /app

# Minimal system libs for OpenCV headless & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch + serving dependencies (small image size for CI & Cloud Run)
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install numpy Pillow opencv-python-headless pydantic fastapi "uvicorn[standard]" python-multipart onnxruntime tqdm prometheus-client

COPY models/ ./models/
COPY api/ ./api/
COPY monitoring/ ./monitoring/
COPY configs/ ./configs/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
