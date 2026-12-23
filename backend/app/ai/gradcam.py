"""
Attention visualization (ViT) and manual region annotation module.

Because the active classifier is a Vision Transformer (`ViTForImageClassification`,
patch size 16, 224x224 input -> 14x14 patch grid), this module extracts the
last encoder layer's CLS-to-patch self-attention weights (averaged across all
12 heads) and upsamples the 14x14 attention map to the exact original X-ray
dimensions.

Because ViT resizes the full image without CenterCrop, the heatmap aligns with
the entire radiograph including fingertips and wrist.

Important interpretation note:
    Attention / heatmap visualizations highlight regions influencing the model
    prediction. They are NOT accurate tumor segmentation masks and do NOT
    confirm a lesion location or medical diagnosis.
"""

import json
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from app.ai.classifier import MuraClassifier
from app.config import OUTPUTS_DIR


def generate_gradcam_for_classifier(
    classifier: MuraClassifier,
    image_path: Path,
    file_id: str,
    alpha: float = 0.45,
    output_dir: Path = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """
    Run a single CPU forward pass through the MURA ViT-Base classifier with
    `output_attentions=True` to produce both the abnormality prediction and a
    14x14 CLS-to-patch attention heatmap aligned with the full original X-ray.

    Keeps the existing API response field names (`gradcam_heatmap_url`,
    `gradcam_overlay_url`, etc.) for seamless frontend compatibility.
    """
    if not classifier.loaded or classifier.model is None:
        raise RuntimeError(classifier.load_error or "MURA ViT-Base classifier is not loaded.")

    pixel_values = classifier.preprocess_image(image_path)

    with torch.inference_mode():
        outputs = classifier.model(pixel_values=pixel_values, output_attentions=True)
        probs = F.softmax(outputs.logits, dim=-1).squeeze(0)
        abnormality_score = float(probs[classifier.abnormal_class_index].item())

        # Extract last transformer block attention: shape (1, num_heads, tokens, tokens)
        last_attn = outputs.attentions[-1].squeeze(0)  # (12, 197, 197)
        # Mean across attention heads -> CLS token (index 0) attending to patches (1..196)
        cls_to_patch = last_attn.mean(dim=0)[0, 1:]  # (196,)

    num_patches = int(cls_to_patch.shape[0])
    grid_size = int(round(num_patches ** 0.5))
    if grid_size * grid_size != num_patches:
        raise RuntimeError(f"Unexpected ViT patch token count: {num_patches}")

    attn_map = cls_to_patch.reshape(grid_size, grid_size).cpu().numpy().astype(np.float32)

    # Smooth slight patchiness and normalize to [0, 1]
    attn_min, attn_max = float(attn_map.min()), float(attn_map.max())
    if attn_max > attn_min + 1e-8:
        attn_map = (attn_map - attn_min) / (attn_max - attn_min)
    else:
        attn_map = np.zeros_like(attn_map, dtype=np.float32)

    # Load original X-ray (EXIF-safe, unchanged on disk)
    with Image.open(image_path) as img:
        orig_pil = ImageOps.exif_transpose(img).convert("RGB")
    orig_bgr = cv2.cvtColor(np.array(orig_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    orig_h, orig_w = orig_bgr.shape[:2]

    # Upsample to full original dimensions (ViT uses full image, no CenterCrop)
    cam_full = cv2.resize(attn_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    cam_full = np.clip(cam_full, 0.0, 1.0)
    cam_full = cv2.GaussianBlur(cam_full, (0, 0), sigmaX=max(1.5, min(orig_w, orig_h) * 0.015))
    cam_uint8 = np.uint8(255.0 * np.clip(cam_full, 0.0, 1.0))

    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    overlay_bgr = cv2.addWeighted(orig_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0)

    item_dir = output_dir / file_id
    item_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = item_dir / "gradcam_heatmap.png"
    overlay_path = item_dir / "gradcam_overlay.png"
    cv2.imwrite(str(heatmap_path), heatmap_bgr)
    cv2.imwrite(str(overlay_path), overlay_bgr)

    abnormality_score = max(0.0, min(1.0, abnormality_score))
    label = "abnormal" if abnormality_score >= classifier.threshold else "normal"

    return {
        "classification": label,
        "abnormality_score": round(abnormality_score, 4),
        "threshold": classifier.threshold,
        "model_name": classifier.model_name,
        "device": str(classifier.device),
        "gradcam_heatmap_url": f"/outputs/{file_id}/{heatmap_path.name}",
        "gradcam_overlay_url": f"/outputs/{file_id}/{overlay_path.name}",
        "gradcam_target_layer": "vit.encoder.layer[-1].attention (CLS-to-patch attention)",
        "gradcam_feature_map_size": [grid_size, grid_size],
        "gradcam_aligned_crop_box": {"x1": 0, "y1": 0, "x2": orig_w, "y2": orig_h},
        "gradcam_note": (
            "ViT attention heatmap shows regions influencing the model prediction. "
            "It is NOT a confirmed tumor location or accurate segmentation mask."
        ),
        "disclaimer": (
            "Proof-of-concept AI prediction trained on general musculoskeletal "
            "abnormalities (MURA v1.1). Not a tumor detector or medical diagnosis."
        ),
    }


def save_manual_region_annotation(
    file_id: str,
    image_path: Path,
    x: int,
    y: int,
    width: int,
    height: int,
    label: str = "suspected_region",
    note: str = "",
    output_dir: Path = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """
    Save a doctor/user manually selected bounding box region for an uploaded X-ray
    and generate a visual preview overlay clearly marked as a manual selection.
    """
    with Image.open(image_path) as img:
        orig_pil = ImageOps.exif_transpose(img).convert("RGB")
    orig_bgr = cv2.cvtColor(np.array(orig_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    orig_h, orig_w = orig_bgr.shape[:2]

    if width <= 0 or height <= 0:
        raise ValueError("Selected region width and height must be positive integers.")
    if x < 0 or y < 0 or x + width > orig_w or y + height > orig_h:
        raise ValueError(
            f"Selected region ({x}, {y}, {width}x{height}) exceeds image bounds "
            f"({orig_w}x{orig_h})."
        )

    item_dir = output_dir / file_id
    item_dir.mkdir(parents=True, exist_ok=True)

    annotated = orig_bgr.copy()
    x2, y2 = x + width, y + height
    cv2.rectangle(annotated, (x, y), (x2, y2), (0, 255, 255), 2)
    text = f"MANUAL: {label}"
    text_y = max(20, y - 8)
    cv2.putText(
        annotated,
        text,
        (x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    preview_path = item_dir / "manual_selection_overlay.png"
    cv2.imwrite(str(preview_path), annotated)

    annotation = {
        "file_id": file_id,
        "source": "manual_user_selection",
        "label": label,
        "note": note,
        "region_px": {"x": x, "y": y, "width": width, "height": height},
        "region_normalized": {
            "x": round(x / float(orig_w), 4),
            "y": round(y / float(orig_h), 4),
            "width": round(width / float(orig_w), 4),
            "height": round(height / float(orig_h), 4),
        },
        "image_size": {"width": orig_w, "height": orig_h},
        "preview_url": f"/outputs/{file_id}/{preview_path.name}",
    }

    annotation_path = item_dir / "manual_annotation.json"
    annotation_path.write_text(json.dumps(annotation, indent=2), encoding="utf-8")

    return annotation
