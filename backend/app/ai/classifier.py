"""
Pretrained MURA ViT-Base abnormality classifier.

Checkpoint source:
    https://huggingface.co/KhalfounMehdi/vision_transformer_mura_model_v3
    Trained on: KhalfounMehdi/mura_dataset_processed_224px_train_val (Stanford MURA v1.1)

Architecture & Preprocessing:
    - Architecture: `ViTForImageClassification` (ViT-Base, 12 layers, patch size 16).
    - Input: Full X-ray resized directly to 224x224 RGB (no CenterCrop, so fingertips
      and wrist remain visible to the model).
    - Normalization: loaded directly from `preprocessor_config.json`.
    - IMPORTANT label mapping: `id2label = {"0": "abnormal", "1": "normal"}`.
      Abnormality score is read from softmax index `0`.

Published Validation Metrics (MURA v1.1 validation split):
    - Accuracy:  81.23%
    - Recall:    87.87%
    - Precision: 82.09%
    - F1:        84.88%

Important limitations:
    - MURA is a general musculoskeletal abnormality dataset (fractures, implants,
      degenerative changes, calcifications, etc.). It does NOT specifically detect
      tumors or provide a clinical diagnosis.
    - High recall means fewer missed abnormalities, at the cost of some possible
      false positives on normal X-rays.
"""

from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from transformers import ViTForImageClassification, ViTImageProcessor

from app.ai.anomaly_detector import combine_abnormality_scores, detect_radiodense_masses
from app.config import (
    ABNORMAL_CLASS_INDEX,
    CLASSIFICATION_THRESHOLD,
    MODEL_NAME,
    MODEL_PATH,
    MODEL_SOURCE_URL,
)


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before model weights are loaded."""


class InferenceError(RuntimeError):
    """Raised when model inference fails on an input image."""


class MuraClassifier:
    """Manages startup loading and CPU-compatible inference for the MURA ViT-Base model."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        model_name: str = MODEL_NAME,
        threshold: float = CLASSIFICATION_THRESHOLD,
        abnormal_class_index: int = ABNORMAL_CLASS_INDEX,
        use_gpu_if_available: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_name = model_name
        self.threshold = threshold
        self.abnormal_class_index = abnormal_class_index
        self.device = torch.device(
            "cuda" if (use_gpu_if_available and torch.cuda.is_available()) else "cpu"
        )
        self.processor: Optional[ViTImageProcessor] = None
        self.model: Optional[ViTForImageClassification] = None
        self.loaded: bool = False
        self.load_error: Optional[str] = None

    def load(self) -> bool:
        """Load the local pretrained MURA ViT-Base checkpoint once at startup."""
        self.processor = None
        self.model = None
        self.loaded = False
        self.load_error = None

        required_files = [
            self.model_path / "config.json",
            self.model_path / "preprocessor_config.json",
            self.model_path / "pytorch_model.bin",
        ]
        missing = [f.name for f in required_files if not f.exists()]
        if missing:
            self.load_error = (
                f"ViT model files missing in '{self.model_path}': {', '.join(missing)}. "
                f"Download from {MODEL_SOURCE_URL}."
            )
            return False

        try:
            processor = ViTImageProcessor.from_pretrained(
                str(self.model_path),
                local_files_only=True,
            )
            # attn_implementation="eager" enables returning self-attention weights for heatmaps
            model = ViTForImageClassification.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                attn_implementation="eager",
            )
            model.to(self.device)
            model.eval()

            self.processor = processor
            self.model = model
            self.loaded = True
            return True
        except Exception as exc:
            self.load_error = f"Failed to load MURA ViT-Base model: {exc}"
            return False

    def get_status(self) -> Dict[str, Any]:
        """Return honest health/status metadata about the classifier."""
        return {
            "model_loaded": self.loaded,
            "model_name": self.model_name if self.loaded else None,
            "expected_model_name": self.model_name,
            "device": str(self.device),
            "weights_path": str(self.model_path),
            "weights_present": (self.model_path / "pytorch_model.bin").exists(),
            "model_source": MODEL_SOURCE_URL,
            "threshold": self.threshold,
            "abnormal_class_index": self.abnormal_class_index,
            "error": self.load_error,
        }

    def preprocess_image(self, image_path: Path) -> torch.Tensor:
        """
        Load an X-ray as RGB (EXIF-safe) and run the checkpoint's ViTImageProcessor
        (direct 224x224 resize, mean/std=[0.5, 0.5, 0.5], no CenterCrop).
        """
        if self.processor is None:
            raise ModelNotLoadedError("ViT image processor is not loaded.")

        with Image.open(image_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        encoded = self.processor(images=rgb, return_tensors="pt")
        return encoded["pixel_values"].to(self.device)

    def predict(self, image_path: Path) -> Dict[str, Any]:
        """Run abnormality classification on a single hand X-ray image."""
        if not self.loaded or self.model is None:
            raise ModelNotLoadedError(
                self.load_error or "MURA ViT-Base classifier is not loaded."
            )

        try:
            pixel_values = self.preprocess_image(image_path)
            with torch.inference_mode():
                outputs = self.model(pixel_values=pixel_values)
                probs = F.softmax(outputs.logits, dim=-1).squeeze(0)
            abnormality_score = float(probs[self.abnormal_class_index].item())
        except Exception as exc:
            raise InferenceError(f"Inference failed: {exc}") from exc

        vit_score = max(0.0, min(1.0, abnormality_score))
        mass_result = detect_radiodense_masses(image_path)
        mass_score = float(mass_result["mass_anomaly_score"])
        combined_score = combine_abnormality_scores(vit_score, mass_score)
        label = "abnormal" if combined_score >= self.threshold else "normal"

        return {
            "classification": label,
            "abnormality_score": combined_score,
            "vit_abnormality_score": round(vit_score, 4),
            "mass_anomaly_score": round(mass_score, 4),
            "detected_mass_regions": mass_result["detected_mass_regions"],
            "threshold": self.threshold,
            "model_name": self.model_name,
            "device": str(self.device),
            "gradcam_overlay_url": None,
            "disclaimer": (
                "Proof-of-concept hybrid prediction (MURA v1.1 ViT-Base v3 + radiodense "
                "mass/texture analysis). Not a clinical tumor detector or medical diagnosis."
            ),
        }


# Single shared instance loaded once when FastAPI starts up
mura_classifier = MuraClassifier()
