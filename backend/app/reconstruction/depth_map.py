"""
Approximate depth map estimation from a binary bone mask.

Method:
    Uses the Euclidean distance transform (`cv2.distanceTransform`) with a
    percentile-clamped tubular profile so thin finger shafts stay rounded and
    consistent alongside wider metacarpals and tumor masses (instead of making
    the wrist overly thick and fingers razor-thin).

    Optionally blends a subtle fraction of original X-ray bone brightness
    relief so joint ridges and calcified tumor textures appear crisper.

Limitation:
    A single 2D X-ray cannot provide true anatomical depth or 3D cross-sections.
    This depth map is strictly an approximate 2.5D visualization aid derived from
    2D bone silhouettes, NOT a patient-specific CT/MRI reconstruction.
"""

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def compute_bone_depth_map(
    bone_mask: np.ndarray,
    smooth_sigma: float = 1.2,
    original_gray: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Compute a normalized [0.0, 1.0] approximate depth map from a binary bone mask.

    Returns:
        (depth_map_float32, max_distance_px)
    """
    if bone_mask.ndim != 2:
        raise ValueError("bone_mask must be a 2D grayscale array.")

    binary = (bone_mask > 0).astype(np.uint8)
    if not np.any(binary):
        return np.zeros_like(binary, dtype=np.float32), 0.0

    # Euclidean distance from each bone pixel to the nearest background pixel
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5).astype(np.float32)
    max_dist = float(dist.max())

    if max_dist <= 1e-6:
        return np.zeros_like(dist, dtype=np.float32), 0.0

    # Percentile reference keeps wrist from overshadowing slender finger bones
    nonzero_dist = dist[binary > 0]
    ref_dist = float(np.percentile(nonzero_dist, 92))
    ref_dist = max(ref_dist, max_dist * 0.45)

    norm_dist = np.clip(dist / ref_dist, 0.0, 1.0)
    # Smooth rounded tubular bone cross-section
    rounded_depth = np.power(norm_dist, 0.56).astype(np.float32)

    # Blend subtle X-ray intensity relief for joint & tumor surface definition
    if original_gray is not None:
        gray = original_gray
        if gray.shape[:2] != bone_mask.shape[:2]:
            gray = cv2.resize(
                gray, (bone_mask.shape[1], bone_mask.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        gf = gray.astype(np.float32)
        bone_vals = gf[binary > 0]
        if bone_vals.size > 0:
            lo = float(np.percentile(bone_vals, 5))
            hi = float(np.percentile(bone_vals, 98))
            if hi > lo + 1e-3:
                relief = np.clip((gf - lo) / (hi - lo), 0.0, 1.0)
                # Keep surface predominantly driven by distance transform
                rounded_depth = rounded_depth * (0.86 + 0.14 * relief)

    if smooth_sigma > 0:
        rounded_depth = cv2.GaussianBlur(rounded_depth, (0, 0), sigmaX=smooth_sigma)
        rounded_depth *= binary.astype(np.float32)

    # Ensure strictly normalized [0, 1] inside bone mask
    peak = float(rounded_depth.max())
    if peak > 1e-6:
        rounded_depth = np.clip(rounded_depth / peak, 0.0, 1.0)

    return rounded_depth.astype(np.float32), max_dist


def save_depth_map_preview(depth_map: np.ndarray, output_path: Path) -> None:
    """Save the normalized [0, 1] depth map as an 8-bit grayscale PNG preview."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(output_path), preview)
