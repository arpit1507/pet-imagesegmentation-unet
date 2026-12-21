# Base Python image
FROM python:3.13-slim

# Python runtime configuration
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Application working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy production dependency file
COPY requirements_api.txt .

# Install Python dependencies
RUN python -m pip install \
    --no-cache-dir \
    -r requirements_api.txt

# Create non-root application user
RUN useradd --create-home --uid 10001 appuser

# Copy FastAPI backend
COPY api/ ./api/

# Copy required postprocessing module
COPY src/pet_imagesegmentation_unet/__init__.py \
    ./src/pet_imagesegmentation_unet/__init__.py

COPY src/pet_imagesegmentation_unet/inference/__init__.py \
    ./src/pet_imagesegmentation_unet/inference/__init__.py

COPY src/pet_imagesegmentation_unet/inference/postprocess.py \
    ./src/pet_imagesegmentation_unet/inference/postprocess.py

# Copy ONNX model and configuration
COPY artifacts/onnx/model.onnx \
    ./artifacts/onnx/model.onnx

COPY artifacts/onnx/inference_config.json \
    ./artifacts/onnx/inference_config.json

# Run application as non-root user
USER appuser

# Document application port
EXPOSE 8000

# Check application health
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" || exit 1

# Start FastAPI application
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]