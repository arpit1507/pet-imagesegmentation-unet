from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "artifacts" / "onnx"

MODEL_PATH = MODEL_DIR / "model.onnx"

CONFIG_PATH = MODEL_DIR / "inference_config.json"


# Application configuration

APP_NAME = "PetCut API"

APP_VERSION = "1.0.0"

API_PREFIX = "/api/v1"


# Image validation

MAX_FILE_SIZE = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 16_000_000

SUPPORTED_FORMATS = (
    "JPEG",
    "PNG",
    "WEBP"
)

# CORS configuration

ALLOWED_ORIGINS = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "https://petcutfrontend1507.z36.web.core.windows.net",
]
