"""
Manual abnormality highlighting helper for 2D overlays and 2.5D bone meshes.

- Highlights mesh vertices aligned with a manually selected bounding box region
  in a contrasting coral-red color.
- Generates a vertebrae-style semi-transparent 2D color overlay (`highlighted_overlay.png`)
  painting ONLY the segmented bone/mass pixels inside the selected region.
- Estimates region dimensions strictly from the highlighted mask pixels and
  2.5D distance transform:
    - Length (px): major bounding dimension of the highlighted mass
    - Width (px):  minor bounding dimension of the highlighted mass
    - Breadth (est. px eq.): approximate thickness from 2 * max distance transform
      inside the region (symmetric 2.5D depth estimate)

Important honesty note:
    A single 2D X-ray without DICOM pixel-spacing calibration cannot yield true
    physical millimeter (mm) measurements or exact 3D depth. Values are reported
    in image pixels (`px`) as approximate estimates only.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

# RGBA vertex colors (0-255)
DEFAULT_BONE_COLOR = np.array([232, 226, 212, 255], dtype=np.uint8)
HIGHLIGHT_COLOR = np.array([235, 72, 62, 255], dtype=np.uint8)  # Vibrant coral-red (RGBA)
HIGHLIGHT_BGR = (62, 72, 235)  # OpenCV BGR equivalent of HIGHLIGHT_COLOR


def load_saved_manual_annotation(annotation_path: Path) -> Optional[Dict[str, Any]]:
    """Load a previously saved manual annotation JSON if it exists."""
    if not annotation_path.exists():
        return None
    try:
        return json.loads(annotation_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def propose_auto_region_from_attention(
    bone_mask_path: Path,
    gradcam_heatmap_path: Path,
    min_area_px: int = 120,
    original_image_path: Optional[Path] = None,
) -> Optional[Dict[str, int]]:
    """
    Automatically propose the main suspected mass/bulge region on a hand X-ray.

    Combines:
      1. Local bone thickness / bulge (`cv2.distanceTransform` inside the finger/MCP
         zone, where normal finger shafts are thin and focal masses bulge outward).
      2. Local calcification / texture irregularity (local grayscale std deviation).
      3. ViT attention map as a gentle prior (falls back cleanly if unavailable).

    Returns:
        {"x": int, "y": int, "width": int, "height": int} or None if no region found.

    Note:
        This is an automated proposal to help doctors locate the primary mass faster —
        NOT a confirmed tumor segmentation. Users can always draw a manual box on the
        Original tab to override it precisely.
    """
    if not bone_mask_path.exists():
        return None

    mask = cv2.imread(str(bone_mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None

    h, w = mask.shape[:2]
    bone = (mask > 0).astype(np.uint8)
    if not np.any(bone):
        return None

    # Primary detector: bone bulge + texture irregularity in the fingers/MCP zone
    # (excludes the bottom wrist/forearm where radius & ulna are naturally wide)
    if original_image_path is not None and original_image_path.exists():
        with Image.open(original_image_path) as img:
            gray = np.array(ImageOps.exif_transpose(img).convert("L"), dtype=np.uint8)
        if gray.shape[:2] != (h, w):
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_LINEAR)

        dist = cv2.distanceTransform(bone, cv2.DIST_L2, 5).astype(np.float32)

        gf = gray.astype(np.float32)
        mean = cv2.blur(gf, (13, 13))
        sq_mean = cv2.blur(gf * gf, (13, 13))
        local_std = np.sqrt(np.maximum(0.0, sq_mean - mean * mean))

        zone = (bone > 0).copy()
        zone[: int(h * 0.05), :] = False
        zone[int(h * 0.56) :, :] = False

        if np.any(zone):
            d_z = dist * zone.astype(np.float32)
            s_z = local_std * zone.astype(np.float32)
            dmax = float(d_z.max())
            smax = float(s_z.max())

            if dmax > 1e-4:
                score = (
                    0.65 * (d_z / (dmax + 1e-6))
                    + 0.35 * (s_z / (smax + 1e-6))
                ) * zone.astype(np.float32)
                score = cv2.GaussianBlur(score, (0, 0), sigmaX=4.0) * zone.astype(np.float32)

                mx = float(score.max())
                if mx > 0.15:
                    # Locate peak core first
                    core_mask = ((score >= mx * 0.72) & zone).astype(np.uint8) * 255
                    core_cnts, _ = cv2.findContours(
                        core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    if core_cnts:
                        peak_cnt = max(core_cnts, key=cv2.contourArea)
                        px, py, pbw, pbh = cv2.boundingRect(peak_cnt)
                        # Expand gently to encompass the full bulging mass contour
                        pad_x = max(14, int(pbw * 0.65))
                        pad_y = max(14, int(pbh * 0.45))
                        x1 = max(0, px - pad_x)
                        y1 = max(0, py - pad_y)
                        x2 = min(w, px + pbw + pad_x)
                        y2 = min(h, py + pbh + pad_y)
                        return {
                            "x": int(x1),
                            "y": int(y1),
                            "width": int(x2 - x1),
                            "height": int(y2 - y1),
                        }

    # Fallback: intersect ViT attention heatmap with bone mask
    if not gradcam_heatmap_path.exists():
        return None

    heatmap_bgr = cv2.imread(str(gradcam_heatmap_path), cv2.IMREAD_COLOR)
    if heatmap_bgr is None:
        return None
    if heatmap_bgr.shape[:2] != (h, w):
        heatmap_bgr = cv2.resize(heatmap_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    b = heatmap_bgr[:, :, 0].astype(np.float32)
    g = heatmap_bgr[:, :, 1].astype(np.float32)
    r = heatmap_bgr[:, :, 2].astype(np.float32)
    attn_score = np.clip((r - b + 0.35 * g) / 290.0, 0.0, 1.0)

    bone_bool = mask > 0
    bone_attn = attn_score * bone_bool.astype(np.float32)
    max_val = float(bone_attn.max())
    if max_val <= 0.15:
        return None

    for frac in (0.72, 0.58, 0.45):
        thresh = max_val * frac
        hot = ((bone_attn >= thresh) & bone_bool).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        hot = cv2.morphologyEx(hot, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(hot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) >= min_area_px]
        if valid:
            largest = max(valid, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(largest)
            pad = max(6, int(min(bw, bh) * 0.15))
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)
            return {"x": int(x1), "y": int(y1), "width": int(x2 - x1), "height": int(y2 - y1)}

    return None


def compute_region_measurements(
    bone_mask: np.ndarray,
    region_px: Dict[str, int],
    reference_hand_height_mm: float = 180.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Isolate segmented bone/mass pixels inside `region_px` and compute approximate
    Length, Width, Breadth (estimated 2.5D thickness), and Area in pixels.

    Returns:
        (sub_mask_uint8, measurements_dict)
    """
    h, w = bone_mask.shape[:2]
    x1 = max(0, min(w - 1, int(region_px["x"])))
    y1 = max(0, min(h - 1, int(region_px["y"])))
    x2 = max(x1 + 1, min(w, x1 + int(region_px["width"])))
    y2 = max(y1 + 1, min(h, y1 + int(region_px["height"])))

    sub_mask = np.zeros((h, w), dtype=np.uint8)
    roi = (bone_mask[y1:y2, x1:x2] > 0).astype(np.uint8) * 255
    sub_mask[y1:y2, x1:x2] = roi

    area_px = int(np.count_nonzero(roi))
    if area_px == 0:
        return sub_mask, {
            "length_px": 0.0,
            "width_px": 0.0,
            "breadth_est_px": 0.0,
            "area_px2": 0,
            "length_mm": 0.0,
            "width_mm": 0.0,
            "breadth_est_mm": 0.0,
            "area_mm2": 0.0,
            "mm_per_px": 0.0,
            "unit": "mm",
            "note": "No segmented bone pixels found inside the selected region.",
        }

    # Bounding box of actual bone/mass pixels inside the selection
    ys, xs = np.where(roi > 0)
    span_w = float(xs.max() - xs.min() + 1)
    span_h = float(ys.max() - ys.min() + 1)

    # Also compute rotated min-area rectangle for cleaner length/width alignment
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        all_pts = np.vstack(contours)
        rect = cv2.minAreaRect(all_pts)
        dim_a, dim_b = float(rect[1][0]), float(rect[1][1])
        if dim_a > 0 and dim_b > 0:
            length_px = max(dim_a, dim_b)
            width_px = min(dim_a, dim_b)
        else:
            length_px = max(span_w, span_h)
            width_px = min(span_w, span_h)
    else:
        length_px = max(span_w, span_h)
        width_px = min(span_w, span_h)

    # Approximate breadth (front-to-back thickness) from 2x max distance transform in ROI
    dist_roi = cv2.distanceTransform((roi > 0).astype(np.uint8), cv2.DIST_L2, 5)
    max_radius = float(dist_roi.max()) if dist_roi.size > 0 else 0.0
    breadth_est_px = max_radius * 2.0

    # Clamp estimated breadth so it cannot exceed width for thin irregular shapes
    if width_px > 0:
        breadth_est_px = min(breadth_est_px, width_px)

    # Approximate mm/px scale using the vertical span of the segmented hand bones
    full_ys, _ = np.where(bone_mask > 0)
    hand_span_px = float(full_ys.max() - full_ys.min() + 1) if full_ys.size > 0 else float(h)
    mm_per_px = reference_hand_height_mm / max(1.0, hand_span_px)

    return sub_mask, {
        "length_px": round(length_px, 1),
        "width_px": round(width_px, 1),
        "breadth_est_px": round(breadth_est_px, 1),
        "area_px2": area_px,
        "length_mm": round(length_px * mm_per_px, 1),
        "width_mm": round(width_px * mm_per_px, 1),
        "breadth_est_mm": round(breadth_est_px * mm_per_px, 1),
        "area_mm2": round(area_px * mm_per_px * mm_per_px, 1),
        "mm_per_px": round(mm_per_px, 4),
        "bbox_span_px": {"height": round(span_h, 1), "width": round(span_w, 1)},
        "unit": "mm",
        "note": (
            f"Approximate mm estimated using a standard {reference_hand_height_mm:.0f} mm "
            "hand-length reference (not DICOM-calibrated)."
        ),
    }


def save_highlighted_2d_overlay(
    original_image_path: Path,
    sub_mask: np.ndarray,
    measurements: Dict[str, Any],
    output_path: Path,
    alpha: float = 0.55,
) -> None:
    """
    Create a vertebrae-style semi-transparent color overlay highlighting ONLY the
    segmented bone/tumor mass pixels inside the selected region, plus a clean outline
    and compact dimension label.
    """
    with Image.open(original_image_path) as img:
        orig_rgb = np.array(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)

    overlay = orig_bgr.copy()
    mask_bool = sub_mask > 0

    if np.any(mask_bool):
        tint = overlay.copy()
        tint[mask_bool] = HIGHLIGHT_BGR
        overlay = cv2.addWeighted(tint, alpha, orig_bgr, 1.0 - alpha, 0)

        # Draw crisp contour outline around the colored region
        contours, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, HIGHLIGHT_BGR, 2, cv2.LINE_AA)

        # Place clean label near top of the highlighted region
        ys, xs = np.where(mask_bool)
        tx = max(8, int(xs.min()))
        ty = max(24, int(ys.min()) - 10)
        label_text = (
            f"L:{measurements['length_mm']:.1f}  "
            f"W:{measurements['width_mm']:.1f}  "
            f"B:~{measurements['breadth_est_mm']:.1f} mm"
        )
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        bg_x2 = min(overlay.shape[1] - 4, tx + tw + 10)
        bg_y1 = max(2, ty - th - 6)
        cv2.rectangle(overlay, (tx - 4, bg_y1), (bg_x2, ty + 4), (15, 23, 42), -1)
        cv2.rectangle(overlay, (tx - 4, bg_y1), (bg_x2, ty + 4), HIGHLIGHT_BGR, 1)
        cv2.putText(
            overlay,
            label_text,
            (tx + 1, ty - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)


def apply_manual_highlight(
    vertices: np.ndarray,
    vertex_pixel_coords: np.ndarray,
    region_px: Optional[Dict[str, int]],
    simulate_deformation: bool = False,
    deformation_strength: float = 0.035,
    highlight_source: str = "manual_user_selection",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Assign per-vertex RGBA colors and optional simulated local bump.
    """
    n_verts = len(vertices)
    updated_verts = vertices.copy()
    colors = np.tile(DEFAULT_BONE_COLOR, (n_verts, 1))

    if not region_px:
        return updated_verts, colors, {
            "highlighted": False,
            "source": None,
            "region_px": None,
            "highlighted_vertex_count": 0,
            "simulated_deformation_applied": False,
            "highlighted_overlay_url": None,
            "measurements": None,
        }

    rx = float(region_px["x"])
    ry = float(region_px["y"])
    rw = float(region_px["width"])
    rh = float(region_px["height"])

    px_x = vertex_pixel_coords[:, 0]
    px_y = vertex_pixel_coords[:, 1]

    inside = (px_x >= rx) & (px_x <= rx + rw) & (px_y >= ry) & (px_y <= ry + rh)
    hit_count = int(np.count_nonzero(inside))

    if hit_count > 0:
        colors[inside] = HIGHLIGHT_COLOR

        if simulate_deformation and rw > 0 and rh > 0:
            cx = rx + rw * 0.5
            cy = ry + rh * 0.5
            nx = (px_x[inside] - cx) / max(1.0, rw * 0.5)
            ny = (px_y[inside] - cy) / max(1.0, rh * 0.5)
            r = np.sqrt(nx * nx + ny * ny)
            falloff = np.where(r < 1.0, 0.5 * (1.0 + np.cos(np.pi * r)), 0.0)
            signs = np.where(updated_verts[inside, 2] >= 0.0, 1.0, -1.0)
            updated_verts[inside, 2] += signs * (falloff * deformation_strength)

    return updated_verts, colors, {
        "highlighted": hit_count > 0,
        "source": highlight_source,
        "region_px": {
            "x": int(rx),
            "y": int(ry),
            "width": int(rw),
            "height": int(rh),
        },
        "highlighted_vertex_count": hit_count,
        "highlight_color_rgba": HIGHLIGHT_COLOR.tolist(),
        "simulated_deformation_applied": bool(simulate_deformation and hit_count > 0),
        "highlighted_overlay_url": None,
        "measurements": None,
        "note": (
            "Auto-highlighted from AI attention intersected with the bone mask. "
            "Verify or override manually by drawing a box on the Original tab."
            if highlight_source == "auto_attention_proposal"
            else "Highlight reflects a manually selected region, not automated tumor "
            "segmentation. Any deformation is simulated for visual demonstration only."
        ),
    }
