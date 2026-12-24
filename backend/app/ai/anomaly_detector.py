"""
Radiodense mass & lobular calcification anomaly detector.

Complements the global MURA ViT-Base v3 classifier by inspecting local bone
and soft-tissue radiographic structure directly:
    1. Builds a clean hand foreground mask that excludes empty dark background
       and border-touching bright collimator strips (e.g., white scanner frames).
    2. Computes a resolution-invariant multi-scale Hessian bright-nodule map
       (`lambda1 < 0, lambda2 < 0`, scale-normalized `sigma^2 * sqrt(l1 * l2)`).
       - Responds strongly to bright, thick, lobulated/cauliflower-like
         calcified masses and extra periarticular/soft-tissue layers.
       - Suppresses straight cortical bone shafts (one curvature near zero)
         and dark horizontal joint gaps (positive curvature).
    3. Clusters nodule responses spatially (damping isolated metal clips/markers
       and single-pixel noise) to produce:
       - A calibrated `mass_anomaly_score` in [0, 0.98]
       - A localized absolute-scale heatmap in [0, 1]
       - Bounding boxes of the strongest candidate regions

Important limitation:
    This is a proof-of-concept radiographic texture/density heuristic to improve
    recall on thick calcified/lobulated masses missed by MURA ViT-Base v3. It is
    NOT a clinical tumor detector or diagnostic system.
"""

from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image, ImageOps


def extract_hand_foreground_mask(gray: np.ndarray) -> np.ndarray:
    """
    Build a binary (0/255) mask covering the hand soft-tissue & bone region while
    excluding dark background and border-touching bright collimator frames.
    """
    h, w = gray.shape[:2]
    low = float(np.percentile(gray, 10))
    soft_thresh = max(18.0, low + 14.0)
    fg = (gray > soft_thresh).astype(np.uint8) * 255

    # Remove border-touching bright collimator strips (e.g., white borders on clinical scans)
    bright = (gray >= 235).astype(np.uint8) * 255
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    collimator = np.zeros_like(bright)
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        touches_border = (x == 0 or y == 0 or x + bw >= w or y + bh >= h)
        if touches_border and area > 0.004 * h * w:
            collimator[lbl == i] = 255

    pad = max(7, int(min(h, w) * 0.04)) | 1
    collimator_dil = cv2.dilate(
        collimator,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad, pad)),
    )
    fg = cv2.bitwise_and(fg, cv2.bitwise_not(collimator_dil))

    # Bridge small gaps and keep the largest connected component (the hand)
    k = max(7, int(min(h, w) * 0.02)) | 1
    fg = cv2.morphologyEx(
        fg,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        iterations=2,
    )
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n_lbl > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (lbl == best).astype(np.uint8) * 255

    return fg


def _extract_candidate_regions(
    heatmap: np.ndarray,
    threshold: float = 0.45,
    min_area_ratio: float = 0.0012,
    max_regions: int = 8,
) -> List[Dict[str, Any]]:
    """Extract sorted bounding boxes for the strongest detected mass clusters."""
    h, w = heatmap.shape[:2]
    binary = (heatmap >= threshold).astype(np.uint8) * 255
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_area = max(36, int(h * w * min_area_ratio))

    regions: List[Dict[str, Any]] = []
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        peak = float(heatmap[lbl == i].max())
        mean_val = float(heatmap[lbl == i].mean())
        regions.append(
            {
                "x": int(x),
                "y": int(y),
                "width": int(bw),
                "height": int(bh),
                "area_px": int(area),
                "peak_intensity": round(peak, 3),
                "mean_intensity": round(mean_val, 3),
            }
        )

    regions.sort(key=lambda r: (r["peak_intensity"], r["area_px"]), reverse=True)
    return regions[:max_regions]


def detect_radiodense_masses_from_gray(gray: np.ndarray) -> Dict[str, Any]:
    """
    Analyze an 8-bit grayscale X-ray image for clustered radiodense nodular /
    lobulated masses and thick abnormal calcified layers.
    """
    orig_h, orig_w = gray.shape[:2]
    hand_mask_full = extract_hand_foreground_mask(gray)

    # Standardize working size so Hessian scales remain resolution-invariant
    scale = 640.0 / float(max(orig_h, orig_w))
    sw = max(64, int(round(orig_w * scale)))
    sh = max(64, int(round(orig_h * scale)))

    g = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    hand = cv2.resize(hand_mask_full, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
    hand_in = cv2.erode(
        hand.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    ).astype(bool)

    # Ignore extreme clipped top/bottom borders (e.g., cropped fingers) & saturated white
    edge_y = max(4, int(sh * 0.02))
    hand_in[:edge_y, :] = False
    hand_in[-edge_y:, :] = False
    hand_in &= g < 245.0

    vals = g[hand_in]
    if vals.size < 100:
        empty_map = np.zeros((orig_h, orig_w), dtype=np.float32)
        return {
            "mass_anomaly_score": 0.0,
            "mass_heatmap": empty_map,
            "hand_mask": hand_mask_full,
            "detected_mass_regions": [],
            "metrics": {"p95": 0.0, "p98": 0.0, "area_pct": 0.0},
        }

    # Robust soft-tissue & cortical bone intensity anchors
    soft_ref = float(np.percentile(vals, 22))
    bone_ref = float(np.percentile(vals, 82))
    span = max(30.0, bone_ref - soft_ref)
    gn = np.clip((g - soft_ref) / span, 0.0, 1.35)

    # Multi-scale Hessian bright circular/elliptical nodule detector
    # Kept <= 5.5 px so normal bone condyles/heads do not dominate
    scales = ((2.0, 0.35), (3.5, 0.40), (5.5, 0.25))
    nod_sum = np.zeros_like(gn)
    for sig, wt in scales:
        gs = cv2.GaussianBlur(gn, (0, 0), sig)
        ixx = cv2.Sobel(gs, cv2.CV_32F, 2, 0, ksize=3) * (sig ** 2)
        iyy = cv2.Sobel(gs, cv2.CV_32F, 0, 2, ksize=3) * (sig ** 2)
        ixy = cv2.Sobel(gs, cv2.CV_32F, 1, 1, ksize=3) * (sig ** 2)

        tr = ixx + iyy
        disc = np.sqrt(np.maximum(0.0, (ixx - iyy) ** 2 + 4.0 * ixy * ixy))
        l1 = 0.5 * (tr + disc)
        l2 = 0.5 * (tr - disc)

        both_neg = (l1 < 0.0) & (l2 < 0.0)
        bright_blob = np.where(both_neg, np.sqrt(np.maximum(0.0, l1 * l2)), 0.0)
        roundness = np.where(both_neg, np.clip(l1 / (l2 - 1e-6), 0.0, 1.0), 0.0)
        nod_sum += wt * bright_blob * (roundness ** 0.45)

    # Must be brighter than plain soft tissue; cap spikes so small metal clips cannot dominate
    dense_gate = np.clip((gn - 0.32) / 0.40, 0.0, 1.0)
    raw_nod = np.minimum(
        np.clip(nod_sum, 0.0, 0.9) * dense_gate * hand_in.astype(np.float32),
        0.35,
    )

    # Cluster nearby nodules spatially into cohesive abnormal mass hotspots
    active = (raw_nod > 0.045).astype(np.float32)
    cluster_cov = cv2.GaussianBlur(active, (0, 0), 10.0)
    cluster_energy = cv2.GaussianBlur(raw_nod, (0, 0), 9.0)
    cluster_map = (
        cluster_energy
        * np.clip(cluster_cov / 0.24, 0.0, 1.5)
        * hand_in.astype(np.float32)
    )

    mv = cluster_map[hand_in]
    p95 = float(np.percentile(mv, 95))
    p98 = float(np.percentile(mv, 98))
    area_035 = float((mv > 0.035).mean())

    # Calibrated logistic mapping from clustered nodule strength & hand coverage
    # Cleanly separates normal PA/wrist hands (ef6680ba9621, 6920d0bb3bec) from
    # true multi-mass calcified abnormalities (2467ff89619b, 284b511b4eb3).
    raw_z = (p95 - 0.030) * 75.0 + (area_035 - 0.030) * 65.0
    mass_score = float(1.0 / (1.0 + np.exp(-np.clip(raw_z, -30.0, 30.0))))
    mass_score = max(0.0, min(0.98, mass_score))

    # Upsample to exact original dimensions using an absolute scale so normal hands stay cool
    full_cluster = np.clip(
        cv2.resize(cluster_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC),
        0.0,
        None,
    )
    hm_norm = np.clip((full_cluster - 0.028) / 0.056, 0.0, 1.0)
    k_h = max(5, int(min(orig_h, orig_w) * 0.014)) | 1
    hm_fused = cv2.GaussianBlur(
        cv2.dilate(hm_norm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_h, k_h))),
        (0, 0),
        sigmaX=max(3.5, min(orig_h, orig_w) * 0.010),
    )
    hm_fused *= (hand_mask_full > 127).astype(np.float32)
    hm_fused = np.clip(hm_fused, 0.0, 1.0).astype(np.float32)

    regions = _extract_candidate_regions(hm_fused) if mass_score >= 0.45 else []

    return {
        "mass_anomaly_score": round(mass_score, 4),
        "mass_heatmap": hm_fused,
        "hand_mask": hand_mask_full,
        "detected_mass_regions": regions,
        "metrics": {
            "p95_nodule_energy": round(p95, 4),
            "p98_nodule_energy": round(p98, 4),
            "nodule_area_percent": round(100.0 * area_035, 2),
        },
    }


def compute_fluffy_texture_map(gray: np.ndarray, hand_mask: np.ndarray) -> np.ndarray:
    """
    Compute a normalized [0, 1] mottled/fluffy radiodense texture map inside the
    hand foreground. Traces the full interior body of expansile calcified or
    flocculent tumors (complementing Hessian nodule peaks and ViT occlusion).
    """
    orig_h, orig_w = gray.shape[:2]
    scale = 640.0 / float(max(orig_h, orig_w))
    sw = max(64, int(round(orig_w * scale)))
    sh = max(64, int(round(orig_h * scale)))

    g = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    hand = cv2.resize(hand_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
    hand_in = cv2.erode(
        hand.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    ).astype(bool)

    vals = g[hand_in]
    if vals.size < 100:
        return np.zeros((orig_h, orig_w), dtype=np.float32)

    soft_ref = float(np.percentile(vals, 22))
    bone_ref = float(np.percentile(vals, 85))
    span = max(30.0, bone_ref - soft_ref)
    gn = np.clip((g - soft_ref) / span, 0.0, 1.35)

    g1 = cv2.GaussianBlur(gn, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(gn, (0, 0), 2.8)
    g3 = cv2.GaussianBlur(gn, (0, 0), 6.0)
    dog1, dog2 = g1 - g2, g2 - g3
    hp_rms = np.sqrt(
        0.55 * cv2.GaussianBlur(np.minimum(np.abs(dog1), 0.25) ** 2, (0, 0), 4.0)
        + 0.45 * cv2.GaussianBlur(np.minimum(np.abs(dog2), 0.25) ** 2, (0, 0), 5.5)
    )

    gx = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 4.5)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 4.5)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 4.5)
    tr = jxx + jyy
    disc = np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    lam2 = 0.5 * np.maximum(0.0, tr - disc)
    iso = 2.0 * lam2 / (tr + 1e-5)

    dense = np.clip((gn - 0.30) / 0.35, 0.0, 1.0)
    local_mean = cv2.GaussianBlur(gn, (0, 0), 6.0)
    solid = np.clip((local_mean - 0.28) / 0.32, 0.0, 1.0)

    raw = hp_rms * (0.25 + 0.75 * iso) * dense * solid * hand_in.astype(np.float32)
    fl = cv2.GaussianBlur(raw, (0, 0), 10.0) * hand_in.astype(np.float32)

    fl_full = np.clip(
        cv2.resize(fl, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC),
        0.0,
        None,
    )
    mx = float(fl_full.max())
    if mx > 1e-6:
        fl_full /= mx
    fl_full *= (hand_mask > 127).astype(np.float32)
    return np.clip(fl_full, 0.0, 1.0).astype(np.float32)


def detect_radiodense_masses(image_path: Path) -> Dict[str, Any]:
    """Load an X-ray EXIF-safely as grayscale and run radiodense mass detection."""
    with Image.open(image_path) as img:
        gray = np.array(ImageOps.exif_transpose(img).convert("L"), dtype=np.uint8)
    return detect_radiodense_masses_from_gray(gray)


def combine_abnormality_scores(vit_score: float, mass_score: float) -> float:
    """
    Combine global ViT abnormality probability with local radiodense mass score
    using probabilistic OR: `1 - (1 - vit) * (1 - mass)`.

    Preserves ViT sensitivity on fractures/hardware/arthritis while catching
    dense lobulated/calcified masses missed by ViT alone.
    """
    v = max(0.0, min(1.0, float(vit_score)))
    m = max(0.0, min(1.0, float(mass_score)))
    combined = 1.0 - (1.0 - v) * (1.0 - m)
    return round(max(0.0, min(0.99, combined)), 4)
