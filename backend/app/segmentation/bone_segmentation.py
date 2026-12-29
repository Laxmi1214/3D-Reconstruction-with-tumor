"""
Silent backend bone-extraction module (OpenCV + NumPy).

Designed to strip away cloudy soft-tissue haze from any hand X-ray and produce
a crisp, smooth, solid bone silhouette for 3D Marching Cubes reconstruction:
    1. Load original X-ray at exact original dimensions (EXIF-safe).
    2. Edge-preserving bilateral denoising (suppresses grain while keeping
       thin cortical bone edges sharp).
    3. Multi-scale soft-tissue background subtraction + morphological top-hat
       (removes cloudy palm/wrist glow so separate bones stand out cleanly).
    4. Percentile contrast stretch + hybrid Otsu thresholding (retains fainter
       fingertips without leaking cloudy inter-finger haze).
    5. Gentle 3x3 morphological cleanup + small internal hole filling.
    6. Anti-aliased contour smoothing (eliminates jagged pixel staircases).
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


def _fill_small_bone_holes(binary_mask: np.ndarray, max_hole_area: int = 1200) -> np.ndarray:
    """
    Fill small enclosed dark holes inside bone shafts (e.g., medullary cavity
    dropouts) while leaving large inter-bone spaces untouched.
    """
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
    min_contour_area: int = 100,
    use_clahe: bool = True,
    output_dir: Path = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """
    Extract clean, smooth visible bone regions from a hand X-ray at its exact
    original width and height so all 2D/3D overlays stay aligned.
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

    # Step 1: Edge-preserving smoothing removes grain without blurring cortical borders
    denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=38, sigmaSpace=38)

    # Step 2: Strip cloudy soft-tissue glow using multi-scale background subtraction
    if use_clahe:
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE,
        )
        clahe_img = clahe.apply(denoised)

        # Smooth wide-scale soft-tissue glow estimate & subtract a stronger fraction
        bg_sigma = max(16.0, min(height, width) * 0.08)
        bg = cv2.GaussianBlur(denoised, (0, 0), sigmaX=bg_sigma)
        declouded = cv2.subtract(denoised, cv2.multiply(bg, 0.65))

        # Morphological top-hat emphasizes bright compact bones & calcified masses
        th_size = max(19, int(min(height, width) * 0.14) | 1)
        th_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (th_size, th_size))
        tophat = cv2.morphologyEx(denoised, cv2.MORPH_TOPHAT, th_kernel)

        local_mix = cv2.addWeighted(declouded, 0.60, tophat, 0.40, 0)
        local_norm = cv2.normalize(local_mix, None, 0, 255, cv2.NORM_MINMAX)

        # Percentile clip pushes dim gray soft-tissue haze down toward pure black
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

    # Step 3: Thresholding (hybrid Otsu default, manual, or adaptive Gaussian)
    if method_key == "otsu":
        otsu_t, otsu_mask = cv2.threshold(
            proc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        soft_t = max(28.0, float(otsu_t) * 0.94)
        _, binary = cv2.threshold(proc, soft_t, 255, cv2.THRESH_BINARY)
        gate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        raw_gate = cv2.dilate(otsu_mask, gate_kernel, iterations=1)
        binary = cv2.bitwise_and(binary, raw_gate)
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

    # Step 4: Gentle 3x3 morphological cleanup (separates adjacent shafts cleanly)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    # Step 5: Fill small enclosed dark holes inside bone shafts/wrist
    max_hole = max(400, int(height * width * 0.012))
    filled = _fill_small_bone_holes(closed, max_hole_area=max_hole)

    # Step 6: External contour extraction & tiny-noise removal
    raw_contours, _ = cv2.findContours(
        filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    kept_contours = [
        cnt for cnt in raw_contours if cv2.contourArea(cnt) >= min_contour_area
    ]

    clean_mask = np.zeros((height, width), dtype=np.uint8)
    if kept_contours:
        cv2.drawContours(clean_mask, kept_contours, -1, 255, thickness=cv2.FILLED)
        clean_mask = cv2.bitwise_and(clean_mask, filled)

    # Step 7: Anti-aliased boundary smoothing removes jagged pixel staircases
    smooth_blur = cv2.GaussianBlur(clean_mask, (0, 0), sigmaX=1.0)
    _, clean_mask = cv2.threshold(smooth_blur, 127, 255, cv2.THRESH_BINARY)

    # Re-extract final contours after smoothing for clean overlay
    final_contours, _ = cv2.findContours(
        clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Save backend artifacts (unchanged contract)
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
