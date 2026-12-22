"""
Approximate depth map estimation from a binary bone mask (Phase 5).

Method:
    Uses the Euclidean distance transform (`cv2.distanceTransform`) on the
    segmented bone mask combined with a square-root (rounded/elliptical)
    profile so bone shafts appear smoothly rounded rather than sharp ridges.

Limitation:
    A single 2D X-ray cannot provide true anatomical depth or 3D cross-sections.
    This depth map is strictly an approximate 2.5D visualization aid derived from
    2D bone silhouettes, NOT a patient-specific CT/MRI reconstruction.
"""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def compute_bone_depth_map(
    bone_mask: np.ndarray,
    smooth_sigma: float = 1.5,
) -> Tuple[np.ndarray, float]:
    """
    Compute a normalized [0.0, 1.0] approximate depth map from a binary bone mask.

    Args:
        bone_mask: 2D uint8 array (0 = background, >0 = bone).
        smooth_sigma: Gaussian smoothing sigma to soften contour transitions.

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

    # Normalize to [0, 1] and apply sqrt for a rounded cylindrical bone profile
    norm_dist = np.clip(dist / max_dist, 0.0, 1.0)
    rounded_depth = np.sqrt(norm_dist)

    if smooth_sigma > 0:
        rounded_depth = cv2.GaussianBlur(rounded_depth, (0, 0), sigmaX=smooth_sigma)
        # Re-mask so background stays strictly at zero
        rounded_depth *= binary.astype(np.float32)

    return rounded_depth.astype(np.float32), max_dist


def save_depth_map_preview(depth_map: np.ndarray, output_path: Path) -> None:
    """Save the normalized [0, 1] depth map as an 8-bit grayscale PNG preview."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(output_path), preview)
