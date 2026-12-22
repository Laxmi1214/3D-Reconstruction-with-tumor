"""
Pretrained MURA DenseNet-169 abnormality classifier (Phase 2).

Checkpoint source:
    Repository: https://github.com/ishanrai05/MURA-stanford
    Weights:    https://raw.githubusercontent.com/ishanrai05/MURA-stanford/master/model.pt
    Dataset:    Stanford MURA v1.1 (upper extremity X-rays including XR_HAND)

Architecture & Preprocessing:
    Matches the checkpoint repository's `CustomModel.py` and `MuraDatasets.py`:
    - Input image opened as 2-channel grayscale + alpha (`PIL.Image.convert("LA")`).
    - Resized to 224, center-cropped to 224x224 (deterministic equivalent of RandomCrop).
    - Converted to tensor and normalized with mean=[0.456], std=[0.224].
    - `Conv2d(in_channels=2, out_channels=3, kernel_size=4)` adapter feeds into
      DenseNet-169 features -> ReLU -> AdaptiveAvgPool2d(1, 1) -> Linear(1664, 1) -> Sigmoid.

Important limitations:
    - MURA is a general musculoskeletal abnormality dataset (fractures, implants,
      degenerative changes, etc.). It does NOT specifically detect tumors or
      provide a clinical diagnosis.
    - In the source repository, the DenseNet-169 backbone parameters were frozen
      during training; only the `conv1` adapter and `fc1` classifier head were
      trained on MURA v1.1. Treat predictions strictly as a proof-of-concept demo.
"""

from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

from app.config import (
    CLASSIFICATION_THRESHOLD,
    MODEL_IMAGE_SIZE,
    MODEL_NAME,
    MODEL_NORM_MEAN,
    MODEL_NORM_STD,
    MODEL_PATH,
    MODEL_SOURCE_URL,
    MODEL_WEIGHTS_URL,
)


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before model weights are loaded."""


class InferenceError(RuntimeError):
    """Raised when model inference fails on an input image."""


class PretrainedDensenet(nn.Module):
    """Exact DenseNet-169 wrapper architecture matching ishanrai05/MURA-stanford."""

    def __init__(self, num_class: int = 1) -> None:
        super().__init__()
        self.channels = 1664
        # weights=None avoids downloading ImageNet weights; all parameters come from the MURA checkpoint
        densenet_169 = models.densenet169(weights=None)
        self.conv1 = nn.Conv2d(in_channels=2, out_channels=3, kernel_size=4)
        self.features = nn.Sequential(*list(densenet_169.features.children()))
        self.relu = nn.ReLU(inplace=True)
        self.fc1 = nn.Linear(self.channels, num_class)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        features = self.features(x)
        out = self.relu(features)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(-1, self.channels)
        return self.sigmoid(self.fc1(out))


def build_mura_transform(
    image_size: int = MODEL_IMAGE_SIZE,
    mean: tuple[float, ...] = MODEL_NORM_MEAN,
    std: tuple[float, ...] = MODEL_NORM_STD,
) -> transforms.Compose:
    """Build deterministic inference preprocessing matching the MURA checkpoint."""
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(list(mean), list(std)),
        ]
    )


class MuraClassifier:
    """Manages startup loading and CPU-compatible inference for the MURA model."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        model_name: str = MODEL_NAME,
        threshold: float = CLASSIFICATION_THRESHOLD,
        use_gpu_if_available: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_name = model_name
        self.threshold = threshold
        self.device = torch.device(
            "cuda" if (use_gpu_if_available and torch.cuda.is_available()) else "cpu"
        )
        self.transform = build_mura_transform()
        self.model: Optional[PretrainedDensenet] = None
        self.loaded: bool = False
        self.load_error: Optional[str] = None

    def load(self) -> bool:
        """Load the pretrained MURA DenseNet-169 checkpoint once at startup."""
        self.model = None
        self.loaded = False
        self.load_error = None

        if not self.model_path.exists():
            self.load_error = (
                f"Model weights not found at '{self.model_path}'. "
                f"Download the verified checkpoint from {MODEL_WEIGHTS_URL}."
            )
            return False

        try:
            model = PretrainedDensenet(num_class=1)
            state_dict = torch.load(
                self.model_path,
                map_location=self.device,
                weights_only=True,
            )
            # strict=True guarantees the checkpoint matches this exact architecture
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()
            self.model = model
            self.loaded = True
            return True
        except Exception as exc:
            self.load_error = f"Failed to load MURA model weights: {exc}"
            return False

    def get_status(self) -> Dict[str, Any]:
        """Return honest health/status metadata about the classifier."""
        return {
            "model_loaded": self.loaded,
            "model_name": self.model_name if self.loaded else None,
            "expected_model_name": self.model_name,
            "device": str(self.device),
            "weights_path": str(self.model_path),
            "weights_present": self.model_path.exists(),
            "model_source": MODEL_SOURCE_URL,
            "threshold": self.threshold,
            "error": self.load_error,
        }

    def preprocess_image(self, image_path: Path) -> torch.Tensor:
        """
        Load an X-ray image as 2-channel 'LA' (matching checkpoint training)
        and return a batched tensor of shape (1, 2, 224, 224).
        """
        with Image.open(image_path) as img:
            corrected = ImageOps.exif_transpose(img)
            img_la = corrected.convert("LA")
            tensor = self.transform(img_la)
        return tensor.unsqueeze(0).to(self.device)

    def predict(self, image_path: Path) -> Dict[str, Any]:
        """Run abnormality classification on a single hand X-ray image."""
        if not self.loaded or self.model is None:
            raise ModelNotLoadedError(
                self.load_error or "MURA classifier is not loaded."
            )

        try:
            input_tensor = self.preprocess_image(image_path)
            with torch.inference_mode():
                output = self.model(input_tensor)
            abnormality_score = float(output.squeeze().item())
        except Exception as exc:
            raise InferenceError(f"Inference failed: {exc}") from exc

        # Clamp minor floating-point drift strictly to [0, 1]
        abnormality_score = max(0.0, min(1.0, abnormality_score))
        label = "abnormal" if abnormality_score >= self.threshold else "normal"

        return {
            "classification": label,
            "abnormality_score": round(abnormality_score, 4),
            "threshold": self.threshold,
            "model_name": self.model_name,
            "device": str(self.device),
            "gradcam_overlay_url": None,
            "disclaimer": (
                "Proof-of-concept AI prediction trained on general musculoskeletal "
                "abnormalities (MURA v1.1). Not a tumor detector or medical diagnosis."
            ),
        }


# Single shared instance loaded once when FastAPI starts up
mura_classifier = MuraClassifier()
