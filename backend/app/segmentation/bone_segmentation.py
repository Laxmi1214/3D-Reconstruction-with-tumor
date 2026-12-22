"""
Traditional computer-vision bone segmentation module (Phase 4).

Pipeline (preserving original image dimensions for coordinate alignment):
    1. Load original X-ray as 8-bit grayscale (EXIF-safe, unchanged original on disk).
    2. Optional gentle Gaussian blur + CLAHE contrast enhancement.
    3. Thresholding (Otsu automatic threshold by default; optional manual or adaptive).
    4. Morphological operations (opening to remove specks, closing to bridge small gaps).
    5. Contour extraction & small-component noise removal.
    6. Generate outputs:
       - `bone_mask.png` (binary 0/255 mask)
       - `segmented_bones.png` (masked bones on dark background)
       - `segmented_bones_transparent.png` (RGBA PNG with transparent background)
       - `bone_contours.png` (contour overlay on original X-ray)

Limitations:
    Traditional intensity thresholding cannot reliably separate overlapping bones
    (e.g., carpal bones in the wrist), handle severe under/over-exposure, or
    guarantee complete bone boundaries where cortical bone is thin or osteopenic.
    For production/clinical accuracy, consider a pretrained medical segmentation
    model (e.g., U-Net, nnU-Net, or MedSAM) in a future iteration.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.config import CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE, OUTPUTS_DIR


def _load_grayscale_original(image_path: Path) -> np.ndarray:
    """Load an X-ray image as 8-bit grayscale at its exact original dimensions."""
    with Image.open(image_path) as img:
        corrected = ImageOps.exif_transpose(img).convert("L")
        return np.array(corrected, dtype=np.uint8)


def segment_bones(
    image_path: Path,
    file_id: str,
    method: str = "otsu",
    manual_threshold: int = 127,
    min_contour_area: int = 150,
    use_clahe: bool = True,
    output_dir: Path = OUTPUTS_DIR,
) -> Dict[str, Any]:
    """
    Extract visible bone regions from a hand X-ray using OpenCV & NumPy.

    Always preserves the exact original image width and height so masks,
    contours, Grad-CAM overlays, and manual annotations stay aligned.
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

    # Step 1: Light smoothing to suppress pixel speckle before thresholding
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 2: Optional CLAHE contrast enhancement for faint bone regions
    if use_clahe:
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE,
        )
        proc = clahe.apply(blurred)
    else:
        proc = blurred

    # Step 3: Thresholding (Otsu default, manual, or adaptive Gaussian)
    if method_key == "otsu":
        used_thresh, binary = cv2.threshold(
            proc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        threshold_info: float | str = round(float(used_thresh), 2)
    elif method_key == "manual":
        used_thresh, binary = cv2.threshold(
            proc, manual_threshold, 255, cv2.THRESH_BINARY
        )
        threshold_info = round(float(used_thresh), 2)
    else:  # adaptive
        binary = cv2.adaptiveThreshold(
            proc,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=-5,
        )
        threshold_info = "adaptive_gaussian (block=31, C=-5)"

    # Step 4: Morphological cleanup (opening removes noise, closing fills small gaps)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Step 5: Contour extraction & area-based noise filtering
    raw_contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    kept_contours = [
        cnt for cnt in raw_contours if cv2.contourArea(cnt) >= min_contour_area
    ]

    # Build clean binary mask preserving holes inside bones where present
    clean_mask = np.zeros((height, width), dtype=np.uint8)
    if kept_contours:
        cv2.drawContours(clean_mask, kept_contours, -1, 255, thickness=cv2.FILLED)
        # Intersect with closed mask to avoid filling intentional inter-bone gaps
        clean_mask = cv2.bitwise_and(clean_mask, closed)

    # Step 6: Generate visual outputs aligned with original image
    segmented_gray = cv2.bitwise_and(gray, gray, mask=clean_mask)

    # Transparent background RGBA version (bones visible, background alpha=0)
    segmented_rgba = cv2.merge([gray, gray, gray, clean_mask])

    # Contour overlay on top of original X-ray (BGR)
    contour_overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_overlay, kept_contours, -1, (0, 255, 0), 2)

    # Save outputs under outputs/<file_id>/
    item_dir = output_dir / file_id
    item_dir.mkdir(parents=True, exist_ok=True)

    mask_path = item_dir / "bone_mask.png"
    segmented_path = item_dir / "segmented_bones.png"
    transparent_path = item_dir / "segmented_bones_transparent.png"
    contours_path = item_dir / "bone_contours.png"

    cv2.imwrite(str(mask_path), clean_mask)
    cv2.imwrite(str(segmented_path), segmented_gray)
    # PIL writes clean RGBA PNGs regardless of OpenCV channel ordering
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
        "contours_kept": len(kept_contours),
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
