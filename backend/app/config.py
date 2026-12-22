"""
Configuration settings for the 2.5D Bone Visualization backend.

Keeping paths, preprocessing parameters, and model settings in one place makes
the project easier to understand, tweak, and maintain across phases.
"""

from pathlib import Path

# Base directories
APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent

MODELS_DIR = BACKEND_DIR / "models"
UPLOADS_DIR = BACKEND_DIR / "uploads"
OUTPUTS_DIR = BACKEND_DIR / "outputs"

# Ensure required runtime directories exist
for _directory in (MODELS_DIR, UPLOADS_DIR, OUTPUTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# Upload validation rules (Phase 1: JPG, JPEG, and PNG)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "application/octet-stream",  # Some HTTP clients omit specific image MIME types
}
MAX_UPLOAD_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB

# Phase 1: Bone segmentation preprocessing defaults (traditional OpenCV pipeline in Phase 4)
SEG_MAX_DIMENSION = 1024
DENOISE_DEFAULT_METHOD = "gaussian"  # Options: "gaussian", "median", "bilateral", "none"
GAUSSIAN_KERNEL_SIZE = (5, 5)
MEDIAN_KERNEL_SIZE = 5
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# Phase 1 legacy AI preprocessing defaults (kept for /preprocess compatibility)
AI_TARGET_SIZE = (224, 224)
AI_NORMALIZE_MEAN = (0.456,)
AI_NORMALIZE_STD = (0.224,)

# Phase 2: Pretrained MURA DenseNet-169 checkpoint configuration
# Source: https://github.com/ishanrai05/MURA-stanford (trained on Stanford MURA v1.1)
MODEL_PATH = MODELS_DIR / "mura_densenet169.pt"
MODEL_NAME = "DenseNet-169 (MURA v1.1 - ishanrai05/MURA-stanford)"
MODEL_SOURCE_URL = "https://github.com/ishanrai05/MURA-stanford"
MODEL_WEIGHTS_URL = "https://raw.githubusercontent.com/ishanrai05/MURA-stanford/master/model.pt"
MODEL_IMAGE_SIZE = 224
MODEL_NORM_MEAN = (0.456,)
MODEL_NORM_STD = (0.224,)
CLASSIFICATION_THRESHOLD = 0.5

# App metadata
APP_TITLE = "AI-Based Interactive 3D Bone Visualization API"
APP_VERSION = "1.0.0"
CURRENT_PHASE = "Phase 7: Integrated 2.5D bone visualization demo"
