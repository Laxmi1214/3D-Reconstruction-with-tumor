"""
Grad-CAM visualization module for the pretrained MURA DenseNet-169 classifier (Phase 3).

Target layer:
    `model.features[11]` (DenseNet-169 `norm5`, the final BatchNorm layer immediately
    following `denseblock4` and immediately preceding global average pooling and `fc1`).

Important interpretation note:
    Grad-CAM highlights image regions that most influenced the model's scalar
    abnormality prediction. It is NOT an accurate tumor segmentation mask and
    does NOT confirm a lesion location or medical diagnosis.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from app.ai.classifier import MuraClassifier
from app.config import MODEL_IMAGE_SIZE, OUTPUTS_DIR


def _compute_center_crop_box(
    orig_w: int,
    orig_h: int,
    target_size: int = MODEL_IMAGE_SIZE,
) -> Tuple[int, int, int, int]:
    """
    Compute the exact (x1, y1, x2, y2) bounding box in original image coordinates
    that corresponds to `transforms.Resize(target_size)` followed by
    `transforms.CenterCrop(target_size)`.
    """
    if orig_w <= orig_h:
        # Width is shorter side -> scaled width == target_size
        crop_w = orig_w
        crop_h = orig_w
    else:
        # Height is shorter side -> scaled height == target_size
        crop_w = orig_h
        crop_h = orig_h

    x1 = (orig_w - crop_w) // 2
    y1 = (orig_h - crop_h) // 2
    return x1, y1, x1 + crop_w, y1 + crop_h


def generate_gradcam_for_classifier(
    classifier: MuraClassifier,
    image_path: Path,
    file_id: str,
    alpha: float = 0.45,
    output_dir: Path = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """
    Run forward + backward pass through the MURA DenseNet-169 classifier to compute
    Grad-CAM for the abnormality logit (`fc1` output, pre-sigmoid so gradients do
    not saturate at extreme probabilities).

    Saves:
        - `outputs/<file_id>/gradcam_heatmap.png` (JET heatmap aligned to original X-ray)
        - `outputs/<file_id>/gradcam_overlay.png` (blended onto original X-ray)

    Returns metadata including classification score, target layer name, crop box,
    and saved image URLs.
    """
    if not classifier.loaded or classifier.model is None:
        raise RuntimeError(classifier.load_error or "MURA classifier is not loaded.")

    model = classifier.model
    target_layer = model.features[-1]  # DenseNet-169 norm5 (right before ReLU & pooling)
    target_layer_name = f"features.{len(model.features) - 1} (DenseNet-169 norm5)"

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inp, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        input_tensor = classifier.preprocess_image(image_path)
        input_tensor.requires_grad_(True)
        model.zero_grad(set_to_none=True)

        # Manually step through forward pass so we can backprop from the pre-sigmoid logit
        x = model.conv1(input_tensor)
        feat = model.features(x)
        # Use out-of-place F.relu so backward hooks on features[-1] remain valid
        pooled = F.adaptive_avg_pool2d(F.relu(feat, inplace=False), (1, 1))
        flat = pooled.view(-1, model.channels)
        logit = model.fc1(flat)
        probability = float(model.sigmoid(logit).squeeze().item())

        # Backpropagate from the abnormality logit (avoids vanishing sigmoid gradients)
        logit.squeeze().backward()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()

    if not activations or not gradients:
        raise RuntimeError("Grad-CAM hooks did not capture feature activations/gradients.")

    act = activations[0].squeeze(0)   # (C, H_f, W_f)
    grad = gradients[0].squeeze(0)    # (C, H_f, W_f)

    # Global-average-pool gradients over spatial dimensions -> channel weights
    weights = grad.mean(dim=(1, 2))   # (C,)
    cam = torch.sum(weights.view(-1, 1, 1) * act, dim=0)  # (H_f, W_f)
    cam = F.relu(cam)

    cam_np = cam.cpu().numpy().astype(np.float32)
    cam_max = float(cam_np.max())
    if cam_max > 1e-8:
        cam_np = (cam_np - float(cam_np.min())) / (cam_max - float(cam_np.min()) + 1e-8)
    else:
        cam_np = np.zeros_like(cam_np, dtype=np.float32)

    # Load original X-ray (EXIF-safe, read-only) for exact overlay alignment
    with Image.open(image_path) as img:
        orig_pil = ImageOps.exif_transpose(img).convert("RGB")
    orig_rgb = np.array(orig_pil, dtype=np.uint8)
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    orig_h, orig_w = orig_bgr.shape[:2]

    # Map Grad-CAM back onto the exact CenterCrop region of the original image
    x1, y1, x2, y2 = _compute_center_crop_box(orig_w, orig_h, MODEL_IMAGE_SIZE)
    crop_w, crop_h = x2 - x1, y2 - y1

    cam_full = np.zeros((orig_h, orig_w), dtype=np.float32)
    cam_crop = cv2.resize(cam_np, (crop_w, crop_h), interpolation=cv2.INTER_CUBIC)
    cam_crop = np.clip(cam_crop, 0.0, 1.0)
    cam_full[y1:y2, x1:x2] = cam_crop

    cam_uint8 = np.uint8(255.0 * cam_full)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

    # Blend heatmap onto original X-ray only where the model evaluated (inside crop box)
    overlay_bgr = orig_bgr.copy()
    blended_crop = cv2.addWeighted(
        orig_bgr[y1:y2, x1:x2],
        1.0 - alpha,
        heatmap_bgr[y1:y2, x1:x2],
        alpha,
        0,
    )
    overlay_bgr[y1:y2, x1:x2] = blended_crop

    # Save heatmap and overlay PNGs under outputs/<file_id>/
    item_dir = output_dir / file_id
    item_dir.mkdir(parents=True, exist_ok=True)

    heatmap_path = item_dir / "gradcam_heatmap.png"
    overlay_path = item_dir / "gradcam_overlay.png"
    cv2.imwrite(str(heatmap_path), heatmap_bgr)
    cv2.imwrite(str(overlay_path), overlay_bgr)

    probability = max(0.0, min(1.0, probability))
    label = "abnormal" if probability >= classifier.threshold else "normal"

    return {
        "classification": label,
        "abnormality_score": round(probability, 4),
        "threshold": classifier.threshold,
        "model_name": classifier.model_name,
        "device": str(classifier.device),
        "gradcam_heatmap_url": f"/outputs/{file_id}/{heatmap_path.name}",
        "gradcam_overlay_url": f"/outputs/{file_id}/{overlay_path.name}",
        "gradcam_target_layer": target_layer_name,
        "gradcam_feature_map_size": [int(act.shape[1]), int(act.shape[2])],
        "gradcam_aligned_crop_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "gradcam_note": (
            "Grad-CAM shows regions influencing the model prediction. It is NOT "
            "a confirmed tumor location or accurate segmentation mask."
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

    # Render annotated preview (contrasting cyan-yellow box, distinct from AI heatmap)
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

    import json

    annotation_path = item_dir / "manual_annotation.json"
    annotation_path.write_text(json.dumps(annotation, indent=2), encoding="utf-8")

    return annotation
