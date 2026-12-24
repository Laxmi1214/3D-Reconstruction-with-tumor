"""
Hybrid anomaly heatmap (radiodense mass detector + hand-masked ViT attention)
and manual region annotation module.

Combines:
    1. Multi-scale Hessian bright-nodule clustering (`anomaly_detector.py`) to
       highlight dense, thick, lobulated/calcified masses directly on the X-ray.
    2. Last-layer ViT CLS-to-patch self-attention strictly masked to the hand
       foreground (preventing ViT register artifacts on empty black background).

Important interpretation note:
    Heatmap visualizations highlight regions influencing the demo prediction
    and dense nodular areas. They are NOT confirmed tumor segmentation masks
    or medical diagnoses.
"""

import json
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from app.ai.anomaly_detector import (
    _extract_candidate_regions,
    combine_abnormality_scores,
    compute_fluffy_texture_map,
    detect_radiodense_masses_from_gray,
)
from app.ai.classifier import MuraClassifier
from app.config import OUTPUTS_DIR


def compute_vit_occlusion_map(
    classifier: MuraClassifier,
    orig_rgb: np.ndarray,
    hand_mask: np.ndarray,
    grid: int = 6,
    win_ratio: float = 0.28,
) -> np.ndarray:
    """
    Fast hand-foreground-only occlusion sensitivity map for ViT-Base v3.

    Measures how much the model's `abnormal - normal` logit margin drops when
    each soft Gaussian window over the hand is blurred out. Typically ~25-30
    masked patches (~12-14s on CPU), and only invoked when `vit_score >= 0.45`.
    """
    orig_h, orig_w = orig_rgb.shape[:2]
    rgb_224 = cv2.resize(orig_rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    fg_224 = cv2.resize(hand_mask, (224, 224), interpolation=cv2.INTER_NEAREST) > 127
    base = (rgb_224 - 0.5) / 0.5
    blurred = (cv2.GaussianBlur(rgb_224, (0, 0), 18.0) - 0.5) / 0.5

    abn_idx = classifier.abnormal_class_index
    norm_idx = 1 - abn_idx

    assert classifier.model is not None
    with torch.inference_mode():
        t_base = torch.from_numpy(base.transpose(2, 0, 1)).unsqueeze(0).float().to(classifier.device)
        logits0 = classifier.model(pixel_values=t_base).logits[0]
        base_margin = float((logits0[abn_idx] - logits0[norm_idx]).item())

    ys = np.linspace(22, 202, grid)
    xs = np.linspace(22, 202, grid)
    sig = 224.0 * win_ratio * 0.5
    yy, xx = np.mgrid[0:224, 0:224].astype(np.float32)

    batch_imgs = []
    masks = []
    for cy in ys:
        for cx in xs:
            iy, ix = int(round(cy)), int(round(cx))
            if not fg_224[max(0, iy - 12):min(224, iy + 13), max(0, ix - 12):min(224, ix + 13)].any():
                continue
            m = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sig * sig))
            occ = base * (1.0 - m[..., None]) + blurred * m[..., None]
            batch_imgs.append(occ.transpose(2, 0, 1))
            masks.append(m)

    if not batch_imgs:
        return np.zeros((orig_h, orig_w), dtype=np.float32)

    drops = []
    with torch.inference_mode():
        for i in range(0, len(batch_imgs), 16):
            bt = torch.from_numpy(np.stack(batch_imgs[i:i + 16], axis=0)).float().to(classifier.device)
            out = classifier.model(pixel_values=bt).logits
            margins = (out[:, abn_idx] - out[:, norm_idx]).cpu().numpy()
            for mg in margins:
                drops.append(max(0.0, base_margin - float(mg)))

    heat_224 = np.zeros((224, 224), dtype=np.float32)
    w_sum = np.zeros((224, 224), dtype=np.float32) + 1e-6
    for m, d in zip(masks, drops):
        heat_224 += d * m
        w_sum += m
    heat_224 /= w_sum

    heat_full = cv2.resize(heat_224, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    heat_full *= (hand_mask > 127).astype(np.float32)
    mx = float(heat_full.max())
    if mx <= 1e-6:
        return np.zeros((orig_h, orig_w), dtype=np.float32)
    return np.clip(heat_full / mx, 0.0, 1.0).astype(np.float32)


def generate_gradcam_for_classifier(
    classifier: MuraClassifier,
    image_path: Path,
    file_id: str,
    alpha: float = 0.72,
    output_dir: Path = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """
    Run a single CPU forward pass through the MURA ViT-Base classifier with
    `output_attentions=True`, combine with local radiodense nodular/lobulated
    mass detection, and generate an accurately localized hand-only heatmap
    overlay aligned with the original X-ray.

    Keeps existing API response field names (`gradcam_heatmap_url`,
    `gradcam_overlay_url`, etc.) for seamless frontend compatibility.
    """
    if not classifier.loaded or classifier.model is None:
        raise RuntimeError(classifier.load_error or "MURA ViT-Base classifier is not loaded.")

    pixel_values = classifier.preprocess_image(image_path)

    with torch.inference_mode():
        outputs = classifier.model(pixel_values=pixel_values, output_attentions=True)
        probs = F.softmax(outputs.logits, dim=-1).squeeze(0)
        vit_score = float(probs[classifier.abnormal_class_index].item())

        # Extract last transformer block attention: shape (1, num_heads, tokens, tokens)
        last_attn = outputs.attentions[-1].squeeze(0)  # (12, 197, 197)
        # Mean across attention heads -> CLS token (index 0) attending to patches (1..196)
        cls_to_patch = last_attn.mean(dim=0)[0, 1:]  # (196,)

    num_patches = int(cls_to_patch.shape[0])
    grid_size = int(round(num_patches ** 0.5))
    if grid_size * grid_size != num_patches:
        raise RuntimeError(f"Unexpected ViT patch token count: {num_patches}")

    attn_map = cls_to_patch.reshape(grid_size, grid_size).cpu().numpy().astype(np.float32)

    # Load original X-ray (EXIF-safe, unchanged on disk)
    with Image.open(image_path) as img:
        orig_pil = ImageOps.exif_transpose(img).convert("RGB")
    orig_rgb = np.array(orig_pil, dtype=np.uint8)
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    orig_gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    orig_h, orig_w = orig_bgr.shape[:2]

    # Run radiodense nodular/lobulated mass & thick-layer analysis
    mass_result = detect_radiodense_masses_from_gray(orig_gray)
    mass_score = float(mass_result["mass_anomaly_score"])
    mass_heatmap = mass_result["mass_heatmap"]
    hand_mask_u8 = mass_result["hand_mask"]
    hand_mask_f = (hand_mask_u8 > 127).astype(np.float32)

    # Upsample ViT attention and mask strictly to hand foreground (kills black-corner noise)
    vit_full = cv2.resize(attn_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    vit_full = np.clip(vit_full, 0.0, None)
    vit_full = cv2.GaussianBlur(
        vit_full,
        (0, 0),
        sigmaX=max(1.5, min(orig_w, orig_h) * 0.015),
    )
    vit_full *= hand_mask_f

    vit_vals = vit_full[hand_mask_f > 0.5]
    if vit_vals.size > 0:
        vmin = float(vit_vals.min())
        vmax = float(vit_vals.max())
        if vmax > vmin + 1e-8:
            vit_norm = np.clip((vit_full - vmin) / (vmax - vmin), 0.0, 1.0)
        else:
            vit_norm = np.zeros_like(vit_full, dtype=np.float32)
    else:
        vit_norm = np.zeros_like(vit_full, dtype=np.float32)

    # Adaptive heatmap fusion:
    # 1) ViT confident abnormal (>= 0.45): fast occlusion sensitivity locates the
    #    true abnormal site, sharpened by fluffy/mottled tumor texture so the
    #    entire lesion body glows without lighting up normal joints/pisiform.
    #    If scattered calcified masses are also strong (mass >= 0.50), keep them too.
    # 2) ViT missed dense calcified masses (mass >= 0.45): display Hessian mass map.
    # 3) Normal hand (both low): keep heatmap cool and clean (no false red blobs).
    if vit_score >= 0.45:
        occ_map = compute_vit_occlusion_map(classifier, orig_rgb, hand_mask_u8)
        occ_sharp = np.clip((occ_map - 0.28) / 0.65, 0.0, 1.0)
        fluffy_map = compute_fluffy_texture_map(orig_gray, hand_mask_u8)
        razor = occ_sharp * (fluffy_map ** 0.9)
        rz_max = float(razor.max())
        if rz_max > 1e-6:
            razor = np.clip(razor / rz_max, 0.0, 1.0)
        else:
            razor = occ_sharp

        if mass_score >= 0.50:
            cam_full = np.maximum(razor, 0.90 * mass_heatmap)
            target_desc = "hybrid (ViT occlusion + fluffy texture + multi-scale Hessian masses)"
        else:
            cam_full = razor
            target_desc = "hybrid (ViT occlusion sensitivity + mottled tumor texture)"
    elif mass_score >= 0.45:
        cam_full = mass_heatmap
        target_desc = "hybrid (multi-scale Hessian calcified mass detector)"
    else:
        cam_full = np.maximum(mass_heatmap * 0.65, vit_norm * (0.60 * vit_score))
        target_desc = "hybrid (hand-masked ViT attention + radiodense baseline)"

    cam_full = np.clip(cam_full * hand_mask_f, 0.0, 1.0)
    cam_uint8 = np.uint8(255.0 * cam_full)

    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    # Intensity-weighted overlay keeps unaffected bone anatomy crisp & readable
    blend = (cam_full ** 0.72)[..., None] * max(0.25, min(0.85, alpha))
    overlay_bgr = np.uint8(
        np.clip(
            orig_bgr.astype(np.float32) * (1.0 - blend)
            + heatmap_bgr.astype(np.float32) * blend,
            0.0,
            255.0,
        )
    )

    item_dir = output_dir / file_id
    item_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = item_dir / "gradcam_heatmap.png"
    overlay_path = item_dir / "gradcam_overlay.png"
    cv2.imwrite(str(heatmap_path), heatmap_bgr)
    cv2.imwrite(str(overlay_path), overlay_bgr)

    vit_score_clamped = max(0.0, min(1.0, vit_score))
    combined_score = combine_abnormality_scores(vit_score_clamped, mass_score)
    label = "abnormal" if combined_score >= classifier.threshold else "normal"
    detected_regions = (
        _extract_candidate_regions(cam_full) if label == "abnormal" else []
    )

    return {
        "classification": label,
        "abnormality_score": combined_score,
        "vit_abnormality_score": round(vit_score_clamped, 4),
        "mass_anomaly_score": round(mass_score, 4),
        "detected_mass_regions": detected_regions,
        "mass_analysis_metrics": mass_result["metrics"],
        "threshold": classifier.threshold,
        "model_name": classifier.model_name,
        "device": str(classifier.device),
        "gradcam_heatmap_url": f"/outputs/{file_id}/{heatmap_path.name}",
        "gradcam_overlay_url": f"/outputs/{file_id}/{overlay_path.name}",
        "gradcam_target_layer": target_desc,
        "gradcam_feature_map_size": [grid_size, grid_size],
        "gradcam_aligned_crop_box": {"x1": 0, "y1": 0, "x2": orig_w, "y2": orig_h},
        "gradcam_note": (
            "Hybrid heatmap combining multi-scale radiodense nodular/lobulated mass "
            "detection with hand-masked ViT attention. Excludes background corners. "
            "Not a confirmed clinical tumor segmentation mask."
        ),
        "disclaimer": (
            "Proof-of-concept hybrid prediction (MURA v1.1 ViT-Base v3 + radiodense "
            "mass/texture analysis). Not a clinical tumor detector or medical diagnosis."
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
