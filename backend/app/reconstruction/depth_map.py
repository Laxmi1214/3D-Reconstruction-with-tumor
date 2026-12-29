"""
Approximate 2.5D depth map estimation from a binary bone mask.

Combines a percentile-clamped Euclidean distance transform (smooth rounded
bone cross-section keeping slender fingers naturally rounded) with subtle
cortical/tumor X-ray texture relief so joint ridges and calcified masses look
sculpted rather than flat.
"""

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def compute_bone_depth_map(
    bone_mask: np.ndarray,
    smooth_sigma: float = 1.15,
    original_gray: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Compute a normalized [0.0, 1.0] approximate depth map from a binary bone mask.
    """
    if bone_mask.ndim != 2:
        raise ValueError("bone_mask must be a 2D grayscale array.")

    binary = (bone_mask > 0).astype(np.uint8)
    if not np.any(binary):
        return np.zeros_like(binary, dtype=np.float32), 0.0

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5).astype(np.float32)
    max_dist = float(dist.max())

    if max_dist <= 1e-6:
        return np.zeros_like(dist, dtype=np.float32), 0.0

    # Clamp against 90th-percentile bone radius so wrist does not dwarf fingers
    nonzero_dist = dist[binary > 0]
    ref_dist = float(np.percentile(nonzero_dist, 90))
    ref_dist = max(ref_dist, max_dist * 0.42)

    norm_dist = np.clip(dist / ref_dist, 0.0, 1.0)
    # Rounded elliptical bone tube profile
    rounded_depth = np.power(norm_dist, 0.50).astype(np.float32)

    # Blend subtle X-ray cortical & calcified tumor surface relief
    if original_gray is not None:
        gray = original_gray
        if gray.shape[:2] != bone_mask.shape[:2]:
            gray = cv2.resize(
                gray, (bone_mask.shape[1], bone_mask.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        gf = gray.astype(np.float32)
        bone_vals = gf[binary > 0]
        if bone_vals.size > 0:
            lo = float(np.percentile(bone_vals, 8))
            hi = float(np.percentile(bone_vals, 98))
            if hi > lo + 1e-3:
                relief = np.clip((gf - lo) / (hi - lo), 0.0, 1.0)
                # Subtle micro-relief (~18%) so cortical ridges and tumor bumps read cleanly
                rounded_depth = rounded_depth * (0.82 + 0.18 * relief)

    if smooth_sigma > 0:
        rounded_depth = cv2.GaussianBlur(rounded_depth, (0, 0), sigmaX=smooth_sigma)
        rounded_depth *= binary.astype(np.float32)

    peak = float(rounded_depth.max())
    if peak > 1e-6:
        rounded_depth = np.clip(rounded_depth / peak, 0.0, 1.0)

    return rounded_depth.astype(np.float32), max_dist


def save_depth_map_preview(depth_map: np.ndarray, output_path: Path) -> None:
    """Save the normalized [0, 1] depth map as an 8-bit grayscale PNG preview."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(output_path), preview)
