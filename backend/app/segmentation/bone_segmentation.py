"""
Silent backend bone-extraction module (OpenCV + NumPy).

Produces a **tight, separated hand bone skeleton** (no palm soft-tissue webbing)
while keeping **faint fingertips connected** and dropping isolated 'L'/'R' markers:
    1. Bilateral denoising (keeps cortical bone borders sharp).
    2. Strong multi-scale soft-tissue removal (Gaussian background subtraction +
       morphological top-hat + percentile haze clip) so metacarpals stay cleanly
       separated like a true skeleton.
    3. Tight Otsu bone mask gated by gentle hysteresis recovery strictly within
       a small bone-aligned halo (recovers dark notches inside bone shafts &
       faint distal fingertips WITHOUT leaking into inter-bone palm tissue).
    4. Vertical-aware joint bridging + small internal hole filling.
    5. Isolated corner-marker removal (drops floating 'L'/'R' labels).
    6. Anti-aliased contour smoothing.
"""

from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.config import CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE, OUTPUTS_DIR


def _load_grayscale_original(image_path: Path) -> np.ndarray:
    """Load an X-ray image as 8-bit grayscale at its exact original dimensions."""
    with Image.open(image_path) as img:
        corrected = ImageOps.exif_transpose(img).convert("L")
        return np.array(corrected, dtype=np.uint8)


def _fill_small_bone_holes(binary_mask: np.ndarray, max_hole_area: int = 1600) -> np.ndarray:
    """Fill small enclosed dark holes inside bone shafts without bridging inter-bone gaps."""
    filled = binary_mask.copy()
    contours, hierarchy = cv2.findContours(
        filled, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return filled

    hier = hierarchy[0]
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1 and cv2.contourArea(cnt) <= max_hole_area:
            cv2.drawContours(filled, contours, idx, 255, thickness=cv2.FILLED)
    return filled


def segment_bones(
    image_path: Path,
    file_id: str,
    method: str = "otsu",
    manual_threshold: int = 127,
    min_contour_area: int = 110,
    use_clahe: bool = True,
    output_dir: Path = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """
    Extract a clean, tight, separated bone skeleton from a hand X-ray at its
    exact original dimensions so all 2D/3D overlays remain aligned.
    """
    method_key = method.lower()
    if method_key not in {"otsu", "manual", "adaptive"}:
        raise ValueError("Unsupported method. Choose from: 'otsu', 'manual', 'adaptive'.")
    if not (0 <= manual_threshold <= 255):
        raise ValueError("manual_threshold must be between 0 and 255.")
    if min_contour_area < 0:
        raise ValueError("min_contour_area must be non-negative.")

    gray = _load_grayscale_original(image_path)
    height, width = gray.shape[:2]

    # Step 1: Edge-preserving smoothing keeps cortical bone edges razor-sharp
    denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=38, sigmaSpace=38)

    # Step 2: Strong soft-tissue glow removal (keeps metacarpals cleanly separated!)
    if use_clahe:
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE,
        )
        clahe_img = clahe.apply(denoised)

        bg_sigma = max(16.0, min(height, width) * 0.08)
        bg = cv2.GaussianBlur(denoised, (0, 0), sigmaX=bg_sigma)
        declouded = cv2.subtract(denoised, cv2.multiply(bg, 0.65))

        th_size = max(19, int(min(height, width) * 0.14) | 1)
        th_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (th_size, th_size))
        tophat = cv2.morphologyEx(denoised, cv2.MORPH_TOPHAT, th_kernel)

        local_mix = cv2.addWeighted(declouded, 0.60, tophat, 0.40, 0)
        local_norm = cv2.normalize(local_mix, None, 0, 255, cv2.NORM_MINMAX)

        lo_p = float(np.percentile(local_norm, 35))
        hi_p = float(np.percentile(local_norm, 99.5))
        if hi_p > lo_p + 5.0:
            stretched = np.clip(
                (local_norm.astype(np.float32) - lo_p) / (hi_p - lo_p) * 255.0,
                0,
                255,
            ).astype(np.uint8)
        else:
            stretched = local_norm

        proc = cv2.addWeighted(stretched, 0.65, clahe_img, 0.35, 0)
    else:
        proc = denoised

    # Step 3: Tight bone core + gentle local-halo recovery for dark bone spots / faint tips
    if method_key == "otsu":
        otsu_t, core_mask = cv2.threshold(
            proc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        # Slightly softer threshold catches faint distal fingertips & darker medullary interiors
        soft_t = max(24.0, float(otsu_t) * 0.78)
        _, soft_mask = cv2.threshold(proc, soft_t, 255, cv2.THRESH_BINARY)

        # Restrict recovery strictly to a small halo around confident bones
        # so inter-bone palm soft tissue stays cleanly excluded!
        halo_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 7))
        core_halo = cv2.dilate(core_mask, halo_kernel, iterations=1)
        recovered = cv2.bitwise_and(soft_mask, core_halo)

        # Also preserve confident distal fingertip components (upper 35% of image)
        # even if separated by a thin DIP joint gap from the core mask
        upper_zone = np.zeros_like(soft_mask)
        upper_zone[: int(height * 0.42), :] = 255
        upper_tips = cv2.bitwise_and(soft_mask, upper_zone)
        binary = cv2.bitwise_or(core_mask, recovered)
        binary = cv2.bitwise_or(binary, cv2.bitwise_and(upper_tips, core_mask))

        # Slight vertical bridge reconnects thin joint breaks without merging adjacent fingers
        bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 7))
        bridged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, bridge_kernel, iterations=1)
        binary = cv2.bitwise_or(binary, cv2.bitwise_and(bridged, soft_mask))
        threshold_info: float | str = round(soft_t, 2)
    elif method_key == "manual":
        used_thresh, binary = cv2.threshold(
            proc, manual_threshold, 255, cv2.THRESH_BINARY
        )
        threshold_info = round(float(used_thresh), 2)
    else:
        block = max(21, int(min(height, width) * 0.09) | 1)
        binary = cv2.adaptiveThreshold(
            proc,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=block,
            C=-4,
        )
        threshold_info = f"adaptive_gaussian (block={block}, C=-4)"

    # Step 4: Gentle 3x3 morphological cleanup keeps adjacent metacarpals separate
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    # Step 5: Fill enclosed dark holes inside bone shafts/wrist
    max_hole = max(500, int(height * width * 0.014))
    filled = _fill_small_bone_holes(closed, max_hole_area=max_hole)

    # Step 6: External contour extraction & tiny-noise removal
    raw_contours, _ = cv2.findContours(
        filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    kept_contours = [
        cnt for cnt in raw_contours if cv2.contourArea(cnt) >= min_contour_area
    ]

    # Step 6b: Drop isolated far-away corner markers ('L'/'R' labels, edge slivers)
    if len(kept_contours) > 1:
        areas = [cv2.contourArea(c) for c in kept_contours]
        largest_area = max(areas)
        main_indices = {i for i, a in enumerate(areas) if a >= largest_area * 0.20}

        main_mask = np.zeros((height, width), dtype=np.uint8)
        for i in main_indices:
            cv2.drawContours(main_mask, kept_contours, i, 255, thickness=cv2.FILLED)

        max_gap = max(14, int(max(height, width) * 0.065))
        near_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (max_gap * 2 + 1, max_gap * 2 + 1)
        )
        near_hand_zone = cv2.dilate(main_mask, near_kernel, iterations=1)

        filtered_contours = []
        for i, cnt in enumerate(kept_contours):
            if i in main_indices:
                filtered_contours.append(cnt)
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if np.any(near_hand_zone[y : y + bh, x : x + bw] > 0):
                filtered_contours.append(cnt)
        kept_contours = filtered_contours

    clean_mask = np.zeros((height, width), dtype=np.uint8)
    if kept_contours:
        cv2.drawContours(clean_mask, kept_contours, -1, 255, thickness=cv2.FILLED)
        clean_mask = cv2.bitwise_and(clean_mask, filled)

    # Step 7: Anti-aliased boundary smoothing removes jagged pixel staircases
    smooth_blur = cv2.GaussianBlur(clean_mask, (0, 0), sigmaX=1.0)
    _, clean_mask = cv2.threshold(smooth_blur, 127, 255, cv2.THRESH_BINARY)

    final_contours, _ = cv2.findContours(
        clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    segmented_gray = cv2.bitwise_and(gray, gray, mask=clean_mask)
    segmented_rgba = cv2.merge([gray, gray, gray, clean_mask])
    contour_overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_overlay, final_contours, -1, (0, 255, 0), 2)

    item_dir = output_dir / file_id
    item_dir.mkdir(parents=True, exist_ok=True)

    mask_path = item_dir / "bone_mask.png"
    segmented_path = item_dir / "segmented_bones.png"
    transparent_path = item_dir / "segmented_bones_transparent.png"
    contours_path = item_dir / "bone_contours.png"

    cv2.imwrite(str(mask_path), clean_mask)
    cv2.imwrite(str(segmented_path), segmented_gray)
    Image.fromarray(segmented_rgba, mode="RGBA").save(transparent_path, format="PNG")
    cv2.imwrite(str(contours_path), contour_overlay)

    bone_pixels = int(np.count_nonzero(clean_mask))
    total_pixels = int(height * width)
    coverage_pct = round(100.0 * bone_pixels / float(max(1, total_pixels)), 2)

    return {
        "file_id": file_id,
        "image_size": {"width": width, "height": height},
        "method": method_key,
        "threshold_used": threshold_info,
        "use_clahe": use_clahe,
        "min_contour_area": min_contour_area,
        "contours_detected_raw": len(raw_contours),
        "contours_kept": len(final_contours),
        "bone_coverage_percent": coverage_pct,
        "bone_mask_url": f"/outputs/{file_id}/{mask_path.name}",
        "segmented_image_url": f"/outputs/{file_id}/{segmented_path.name}",
        "transparent_image_url": f"/outputs/{file_id}/{transparent_path.name}",
        "contour_overlay_url": f"/outputs/{file_id}/{contours_path.name}",
        "limitations": (
            "Traditional thresholding cannot reliably separate overlapping bones "
            "(such as carpal bones), may break thin or faint bone boundaries, and "
            "is sensitive to uneven X-ray exposure or soft-tissue contrast. Consider "
            "a pretrained medical segmentation model (e.g., U-Net/MedSAM) for future improvements."
        ),
    }
