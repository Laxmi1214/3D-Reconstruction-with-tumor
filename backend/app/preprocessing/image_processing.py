"""
Image preprocessing module for hand X-ray images.

Uses Pillow, NumPy, and OpenCV to:
1. Validate uploaded images.
2. Save the original X-ray unchanged.
3. Run TWO separate preprocessing pipelines:
   - Segmentation pipeline: grayscale -> aspect-preserving resize -> optional
     noise reduction -> CLAHE contrast enhancement.
   - AI inference pipeline: grayscale -> 3-channel RGB -> letterbox resize with
     background padding -> [0, 1] scaling -> channel-wise normalization.

Keeping the two pipelines separate ensures contrast enhancement made for bone
segmentation does not distort pixel intensities expected by a pretrained MURA
DenseNet classifier (to be integrated in Phase 2).
"""

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Tuple
import uuid

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import (
    AI_NORMALIZE_MEAN,
    AI_NORMALIZE_STD,
    AI_TARGET_SIZE,
    ALLOWED_CONTENT_TYPES,
    ALLOWED_EXTENSIONS,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    DENOISE_DEFAULT_METHOD,
    GAUSSIAN_KERNEL_SIZE,
    MAX_UPLOAD_SIZE_BYTES,
    MEDIAN_KERNEL_SIZE,
    OUTPUTS_DIR,
    SEG_MAX_DIMENSION,
    UPLOADS_DIR,
)


class ImageValidationError(ValueError):
    """Raised when an uploaded file fails image validation checks."""


def validate_image_upload(
    filename: str | None,
    content_type: str | None,
    file_bytes: bytes,
) -> Tuple[str, Tuple[int, int]]:
    """
    Validate filename extension, MIME type, size, and actual image readability.

    Returns:
        (normalized_extension, (width, height))
    """
    if not filename:
        raise ImageValidationError("Uploaded file must have a filename.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ImageValidationError(
            f"Unsupported file extension '{ext}'. Allowed types: {allowed}."
        )

    if content_type and content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise ImageValidationError(
            f"Unsupported content type '{content_type}'. Please upload a valid image."
        )

    if not file_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        max_mb = MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
        raise ImageValidationError(
            f"File is too large ({len(file_bytes)} bytes). Maximum allowed is {max_mb:.1f} MB."
        )

    # Verify the bytes represent a real, non-corrupted image using Pillow
    try:
        with Image.open(BytesIO(file_bytes)) as img:
            img.verify()
        with Image.open(BytesIO(file_bytes)) as img:
            width, height = img.size
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError(
            "Uploaded file could not be decoded as a valid image."
        ) from exc

    if width < 16 or height < 16:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) are too small. Minimum is 16x16 pixels."
        )

    return ext, (width, height)


def save_original_upload(
    file_bytes: bytes,
    extension: str,
    upload_dir: Path = UPLOADS_DIR,
) -> Tuple[str, Path]:
    """
    Save the uploaded X-ray bytes exactly as received (no modification).

    Returns:
        (file_id, saved_path)
    """
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid4().hex[:12]
    saved_path = upload_dir / f"{file_id}_original{extension}"
    saved_path.write_bytes(file_bytes)
    return file_id, saved_path


def load_image_pil(image_path: Path) -> Image.Image:
    """Open an image from disk with Pillow and apply EXIF orientation if present."""
    with Image.open(image_path) as img:
        corrected = ImageOps.exif_transpose(img)
        return corrected.copy()


def to_grayscale_array(pil_image: Image.Image) -> np.ndarray:
    """
    Convert a Pillow image to an 8-bit single-channel grayscale NumPy array.

    Handles 16-bit medical/TIFF images gracefully by scaling their range to 0-255.
    """
    arr = np.array(pil_image)

    # If the image is 16-bit or float grayscale, linearly scale to uint8
    if arr.ndim == 2 and arr.dtype != np.uint8:
        arr_float = arr.astype(np.float32)
        min_val, max_val = float(arr_float.min()), float(arr_float.max())
        if max_val > min_val:
            arr = ((arr_float - min_val) / (max_val - min_val) * 255.0).astype(np.uint8)
        else:
            arr = np.zeros_like(arr_float, dtype=np.uint8)
        return arr

    return np.array(pil_image.convert("L"), dtype=np.uint8)


def resize_keep_aspect(
    gray_img: np.ndarray,
    max_dimension: int = SEG_MAX_DIMENSION,
) -> Tuple[np.ndarray, float]:
    """
    Resize a grayscale image so its longest side does not exceed max_dimension.
    Smaller images are left unchanged. Preserves aspect ratio.

    Returns:
        (resized_image, scale_factor)
    """
    height, width = gray_img.shape[:2]
    longest_side = max(height, width)

    if longest_side <= max_dimension:
        return gray_img.copy(), 1.0

    scale = max_dimension / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = cv2.resize(gray_img, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, scale


def reduce_noise(
    gray_img: np.ndarray,
    method: str = DENOISE_DEFAULT_METHOD,
) -> np.ndarray:
    """
    Apply optional noise reduction to a grayscale X-ray image.

    Supported methods:
        - "gaussian": fast, mild smoothing (good default).
        - "median": good for salt-and-pepper speckle noise.
        - "bilateral": smooths noise while preserving bone edges.
        - "none": returns image unchanged.
    """
    method_key = method.lower()

    if method_key == "none":
        return gray_img.copy()
    if method_key == "gaussian":
        return cv2.GaussianBlur(gray_img, GAUSSIAN_KERNEL_SIZE, 0)
    if method_key == "median":
        return cv2.medianBlur(gray_img, MEDIAN_KERNEL_SIZE)
    if method_key == "bilateral":
        return cv2.bilateralFilter(gray_img, d=7, sigmaColor=50, sigmaSpace=50)

    raise ValueError(
        f"Unknown denoising method '{method}'. Choose from: gaussian, median, bilateral, none."
    )


def enhance_contrast_clahe(
    gray_img: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """
    Enhance local bone contrast using CLAHE (Contrast Limited Adaptive Histogram
    Equalization) to prepare the X-ray for traditional CV bone segmentation.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray_img)


def letterbox_pad_to_square(
    gray_img: np.ndarray,
    target_size: Tuple[int, int] = AI_TARGET_SIZE,
    fill_value: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Resize an image to fit inside target_size (width, height) while preserving
    aspect ratio, and pad the remaining borders with fill_value (background handling).

    This avoids stretching hand bones when feeding images to a square CNN input.
    """
    target_w, target_h = target_size
    orig_h, orig_w = gray_img.shape[:2]

    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(gray_img, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w), fill_value, dtype=gray_img.dtype)
    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

    pad_info = {
        "scale": round(scale, 6),
        "pad_left": pad_left,
        "pad_top": pad_top,
        "content_width": new_w,
        "content_height": new_h,
        "fill_value": fill_value,
    }
    return canvas, pad_info


def prepare_for_segmentation(
    image_path: Path,
    max_dimension: int = SEG_MAX_DIMENSION,
    denoise_method: str = DENOISE_DEFAULT_METHOD,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> Dict[str, Any]:
    """
    Preprocessing pipeline tailored for traditional bone segmentation (Phase 4).

    Steps:
        Load (EXIF-safe) -> Grayscale -> Aspect-preserving resize ->
        Optional noise reduction -> CLAHE contrast enhancement.
    """
    pil_image = load_image_pil(image_path)
    original_width, original_height = pil_image.size

    grayscale = to_grayscale_array(pil_image)
    resized, scale_factor = resize_keep_aspect(grayscale, max_dimension=max_dimension)
    denoised = reduce_noise(resized, method=denoise_method)
    enhanced = enhance_contrast_clahe(
        denoised,
        clip_limit=clip_limit,
        tile_grid_size=tile_grid_size,
    )

    return {
        "grayscale": grayscale,
        "resized": resized,
        "denoised": denoised,
        "enhanced": enhanced,
        "original_size": {"width": original_width, "height": original_height},
        "processed_size": {"width": int(enhanced.shape[1]), "height": int(enhanced.shape[0])},
        "scale_factor": round(scale_factor, 6),
        "denoise_method": denoise_method.lower(),
        "clahe_clip_limit": clip_limit,
        "clahe_tile_grid_size": list(tile_grid_size),
    }


def prepare_for_ai_inference(
    image_path: Path,
    target_size: Tuple[int, int] = AI_TARGET_SIZE,
    mean: Tuple[float, float, float] = AI_NORMALIZE_MEAN,
    std: Tuple[float, float, float] = AI_NORMALIZE_STD,
) -> Dict[str, Any]:
    """
    Preprocessing pipeline tailored for a pretrained MURA DenseNet model (Phase 2).

    Note:
        Uses placeholder ImageNet mean/std normalization and 320x320 sizing until
        the exact MURA checkpoint is selected and verified in Phase 2.
    """
    pil_image = load_image_pil(image_path)
    grayscale = to_grayscale_array(pil_image)

    padded_gray, pad_info = letterbox_pad_to_square(
        grayscale,
        target_size=target_size,
        fill_value=0,
    )

    # DenseNet models expect 3 channels (RGB). Replicate grayscale across channels.
    rgb = np.stack([padded_gray, padded_gray, padded_gray], axis=-1)

    # Scale to [0.0, 1.0] and normalize per channel
    rgb_float = rgb.astype(np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    normalized_hwc = (rgb_float - mean_arr) / std_arr

    # Transpose to CHW layout expected by PyTorch models: (3, H, W)
    tensor_chw = np.transpose(normalized_hwc, (2, 0, 1))

    return {
        "padded_gray": padded_gray,
        "tensor": tensor_chw,
        "tensor_shape": list(tensor_chw.shape),
        "tensor_dtype": str(tensor_chw.dtype),
        "value_range": {
            "min": round(float(tensor_chw.min()), 4),
            "max": round(float(tensor_chw.max()), 4),
        },
        "target_size": {"width": target_size[0], "height": target_size[1]},
        "normalization": {
            "mean": list(mean),
            "std": list(std),
            "note": "Default ImageNet stats; verify against MURA checkpoint in Phase 2.",
        },
        "background_padding": pad_info,
    }


def save_preprocessing_artifacts(
    file_id: str,
    seg_result: Dict[str, Any],
    ai_result: Dict[str, Any],
    output_dir: Path = OUTPUTS_DIR,
) -> Dict[str, str]:
    """
    Save visual preview PNGs from both pipelines so they can be inspected
    in a browser or passed to later phases.
    """
    item_dir = output_dir / file_id
    item_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "grayscale": item_dir / "grayscale.png",
        "denoised": item_dir / "denoised.png",
        "enhanced": item_dir / "enhanced.png",
        "ai_input_padded": item_dir / "ai_input_padded.png",
    }

    cv2.imwrite(str(paths["grayscale"]), seg_result["grayscale"])
    cv2.imwrite(str(paths["denoised"]), seg_result["denoised"])
    cv2.imwrite(str(paths["enhanced"]), seg_result["enhanced"])
    cv2.imwrite(str(paths["ai_input_padded"]), ai_result["padded_gray"])

    return {
        name: f"/outputs/{file_id}/{path.name}"
        for name, path in paths.items()
    }


def preprocess_xray_pipeline(
    file_id: str,
    original_path: Path,
    denoise_method: str = DENOISE_DEFAULT_METHOD,
    apply_clahe_clip_limit: float = CLAHE_CLIP_LIMIT,
) -> Dict[str, Any]:
    """
    Run both preprocessing pipelines on an already-saved original X-ray image
    without modifying the original file.
    """
    seg_result = prepare_for_segmentation(
        image_path=original_path,
        denoise_method=denoise_method,
        clip_limit=apply_clahe_clip_limit,
    )
    ai_result = prepare_for_ai_inference(image_path=original_path)
    artifact_urls = save_preprocessing_artifacts(file_id, seg_result, ai_result)

    return {
        "file_id": file_id,
        "original_url": f"/uploads/{original_path.name}",
        "segmentation_preprocessing": {
            "original_size": seg_result["original_size"],
            "processed_size": seg_result["processed_size"],
            "scale_factor": seg_result["scale_factor"],
            "denoise_method": seg_result["denoise_method"],
            "clahe_clip_limit": seg_result["clahe_clip_limit"],
            "clahe_tile_grid_size": seg_result["clahe_tile_grid_size"],
        },
        "ai_preprocessing": {
            "target_size": ai_result["target_size"],
            "tensor_shape": ai_result["tensor_shape"],
            "tensor_dtype": ai_result["tensor_dtype"],
            "value_range": ai_result["value_range"],
            "normalization": ai_result["normalization"],
            "background_padding": ai_result["background_padding"],
        },
        "preview_urls": artifact_urls,
    }
