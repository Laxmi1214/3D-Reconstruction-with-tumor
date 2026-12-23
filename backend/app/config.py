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

# Upload validation rules (JPG, JPEG, and PNG)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "application/octet-stream",  # Some HTTP clients omit specific image MIME types
}
MAX_UPLOAD_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB

# Bone segmentation preprocessing defaults (traditional OpenCV pipeline)
SEG_MAX_DIMENSION = 1024
DENOISE_DEFAULT_METHOD = "gaussian"  # Options: "gaussian", "median", "bilateral", "none"
GAUSSIAN_KERNEL_SIZE = (5, 5)
MEDIAN_KERNEL_SIZE = 5
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# Legacy /preprocess AI preview defaults
AI_TARGET_SIZE = (224, 224)
AI_NORMALIZE_MEAN = (0.5, 0.5, 0.5)
AI_NORMALIZE_STD = (0.5, 0.5, 0.5)

# Active MURA ViT-Base v3 checkpoint configuration
# Source: https://huggingface.co/KhalfounMehdi/vision_transformer_mura_model_v3
# Validation metrics: Accuracy 81.23%, Recall 87.87%, Precision 82.09%, F1 84.88%
# IMPORTANT: id2label in this model is {"0": "abnormal", "1": "normal"}
MODEL_PATH = MODELS_DIR / "mura_vit_v3"
MODEL_NAME = "ViT-Base v3 (MURA v1.1 - KhalfounMehdi/vision_transformer_mura_model_v3)"
MODEL_SOURCE_URL = "https://huggingface.co/KhalfounMehdi/vision_transformer_mura_model_v3"
MODEL_IMAGE_SIZE = 224
ABNORMAL_CLASS_INDEX = 0
CLASSIFICATION_THRESHOLD = 0.5

# App metadata
APP_TITLE = "AI-Based Interactive 3D Bone Visualization API"
APP_VERSION = "1.2.0"
CURRENT_PHASE = "Integrated 2.5D bone visualization demo (ViT-Base v3 MURA)"
