"""
API routes for Phase 1 (preprocessing), Phase 2 (MURA classification),
Phase 3 (Grad-CAM visualization + manual region selection),
Phase 4 (traditional CV bone segmentation), and
Phase 5 (approximate 2.5D bone reconstruction).
"""

import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.ai.classifier import InferenceError, ModelNotLoadedError, mura_classifier
from app.ai.gradcam import generate_gradcam_for_classifier, save_manual_region_annotation
from app.config import (
    APP_VERSION,
    CLAHE_CLIP_LIMIT,
    CURRENT_PHASE,
    DENOISE_DEFAULT_METHOD,
    OUTPUTS_DIR,
    UPLOADS_DIR,
)
from app.preprocessing.image_processing import (
    ImageValidationError,
    preprocess_xray_pipeline,
    save_original_upload,
    validate_image_upload,
)
from app.reconstruction.abnormality_highlight import (
    load_saved_manual_annotation,
    propose_auto_region_from_attention,
)
from app.reconstruction.anatomical_reconstructor import (
    generate_anatomical_bone_mesh,
    is_anatomical_template_available,
)
from app.reconstruction.mesh_generator import generate_bone_mesh_from_mask
from app.segmentation.bone_segmentation import segment_bones

router = APIRouter()


@router.get("/health")
def health_check():
    """Return backend status and live AI model loading status."""
    model_status = mura_classifier.get_status()
    return {
        "status": "ok",
        "version": APP_VERSION,
        "phase": CURRENT_PHASE,
        **model_status,
    }


@router.post("/preprocess")
async def preprocess_xray(
    file: UploadFile = File(...),
    denoise_method: str = Form(DENOISE_DEFAULT_METHOD),
    clahe_clip_limit: float = Form(CLAHE_CLIP_LIMIT),
):
    """
    Phase 1 endpoint: validate an uploaded hand X-ray image (JPG/JPEG/PNG),
    keep the original file unchanged, and run preprocessing pipelines.
    """
    file_bytes = await file.read()

    try:
        extension, _dimensions = validate_image_upload(
            filename=file.filename,
            content_type=file.content_type,
            file_bytes=file_bytes,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if clahe_clip_limit <= 0 or clahe_clip_limit > 10.0:
        raise HTTPException(
            status_code=400,
            detail="clahe_clip_limit must be greater than 0 and at most 10.0.",
        )

    file_id, original_path = save_original_upload(file_bytes, extension)

    try:
        result = preprocess_xray_pipeline(
            file_id=file_id,
            original_path=original_path,
            denoise_method=denoise_method,
            apply_clahe_clip_limit=clahe_clip_limit,
        )
    except ValueError as exc:
        original_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "success",
        "message": "X-ray validated and preprocessed. Original image preserved unchanged.",
        "filename": file.filename,
        "file_size_bytes": len(file_bytes),
        "processed_image_url": result["preview_urls"]["enhanced"],
        **result,
    }


@router.post("/classify")
async def classify_xray(
    file: UploadFile = File(...),
    include_gradcam: bool = Form(True),
):
    """
    Phase 2 & 3 endpoint: validate a hand X-ray image (JPG/JPEG/PNG), classify it
    as 'normal' or 'abnormal' using the pretrained MURA DenseNet-169 model, and
    generate a Grad-CAM heatmap + overlay aligned with the original X-ray.
    """
    file_bytes = await file.read()

    try:
        extension, dimensions = validate_image_upload(
            filename=file.filename,
            content_type=file.content_type,
            file_bytes=file_bytes,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not mura_classifier.loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                mura_classifier.load_error
                or "MURA classification model is not loaded. Check server startup logs."
            ),
        )

    file_id, original_path = save_original_upload(file_bytes, extension)

    try:
        if include_gradcam:
            prediction = generate_gradcam_for_classifier(
                classifier=mura_classifier,
                image_path=original_path,
                file_id=file_id,
            )
        else:
            prediction = mura_classifier.predict(original_path)
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except InferenceError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Grad-CAM generation failed: {exc}") from exc

    # Persist lightweight classification metadata so /reconstruct knows whether
    # to propose an automatic attention-based highlight for abnormal cases.
    cls_meta_dir = OUTPUTS_DIR / file_id
    cls_meta_dir.mkdir(parents=True, exist_ok=True)
    (cls_meta_dir / "classification.json").write_text(
        json.dumps(
            {
                "classification": prediction["classification"],
                "abnormality_score": prediction["abnormality_score"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "status": "success",
        "file_id": file_id,
        "filename": file.filename,
        "image_size": {"width": dimensions[0], "height": dimensions[1]},
        "original_url": f"/uploads/{original_path.name}",
        **prediction,
    }


def _find_original_upload(file_id: str) -> Path:
    """Locate the saved original X-ray file matching a file_id."""
    if not file_id or "/" in file_id or "\\" in file_id or ".." in file_id:
        raise HTTPException(status_code=400, detail="Invalid file_id.")
    matches = sorted(UPLOADS_DIR.glob(f"{file_id}_original.*"))
    if not matches:
        raise HTTPException(
            status_code=404,
            detail=f"No uploaded X-ray found for file_id '{file_id}'. Run POST /classify first.",
        )
    return matches[0]


@router.post("/annotations")
async def select_abnormal_region(
    file_id: str = Form(...),
    x: int = Form(...),
    y: int = Form(...),
    width: int = Form(...),
    height: int = Form(...),
    label: str = Form("suspected_region"),
    note: str = Form(""),
):
    """
    Phase 3 manual annotation endpoint: allow a doctor/user to manually select
    a suspected abnormal region (bounding box in original image pixels).

    This selection is stored separately from Grad-CAM and clearly marked as manual.
    """
    original_path = _find_original_upload(file_id)

    try:
        annotation = save_manual_region_annotation(
            file_id=file_id,
            image_path=original_path,
            x=x,
            y=y,
            width=width,
            height=height,
            label=label,
            note=note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "success",
        "message": "Manual region selection saved (distinct from AI Grad-CAM output).",
        **annotation,
    }


@router.post("/segment")
async def segment_xray(
    file: Optional[UploadFile] = File(None),
    file_id: Optional[str] = Form(None),
    method: str = Form("otsu"),
    manual_threshold: int = Form(127),
    min_contour_area: int = Form(150),
    use_clahe: bool = Form(True),
):
    """
    Phase 4 endpoint: extract visible bone regions from a hand X-ray image
    using traditional OpenCV thresholding (Otsu/manual/adaptive), morphological
    cleanup, and contour extraction while preserving original dimensions.

    Provide either an uploaded `file` or an existing `file_id` from /classify.
    """
    if file is None and not file_id:
        raise HTTPException(
            status_code=400,
            detail="Provide either an uploaded X-ray image ('file') or an existing 'file_id'.",
        )

    filename = None
    created_new = False
    if file is not None:
        file_bytes = await file.read()
        try:
            extension, _dimensions = validate_image_upload(
                filename=file.filename,
                content_type=file.content_type,
                file_bytes=file_bytes,
            )
        except ImageValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        active_id, original_path = save_original_upload(file_bytes, extension)
        filename = file.filename
        created_new = True
    else:
        assert file_id is not None
        active_id = file_id.strip()
        original_path = _find_original_upload(active_id)
        filename = original_path.name

    try:
        result = segment_bones(
            image_path=original_path,
            file_id=active_id,
            method=method,
            manual_threshold=manual_threshold,
            min_contour_area=min_contour_area,
            use_clahe=use_clahe,
        )
    except ValueError as exc:
        if created_new:
            original_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "success",
        "filename": filename,
        "original_url": f"/uploads/{original_path.name}",
        **result,
    }


@router.post("/reconstruct")
async def reconstruct_bone_25d(
    file: Optional[UploadFile] = File(None),
    file_id: Optional[str] = Form(None),
    depth_scale: float = Form(0.068),
    max_grid_size: int = Form(260),
    smooth_iterations: int = Form(2),
    export_format: str = Form("glb"),
    use_manual_annotation: bool = Form(True),
    auto_highlight: bool = Form(True),
    highlight_x: Optional[int] = Form(None),
    highlight_y: Optional[int] = Form(None),
    highlight_width: Optional[int] = Form(None),
    highlight_height: Optional[int] = Form(None),
    simulate_deformation: bool = Form(False),
):
    """
    Phase 5 endpoint: generate an approximate 2.5D bone surface mesh (GLB/OBJ)
    from a segmented bone mask using distance-transform depth estimation.

    Provide either:
      - `file`: a hand X-ray image (JPG/JPEG/PNG) — automatically segmented first.
      - `file_id`: an existing ID from /classify or /segment (reuses its mask if saved).
    """
    if file is None and not file_id:
        raise HTTPException(
            status_code=400,
            detail="Provide either an uploaded X-ray image ('file') or an existing 'file_id'.",
        )

    seg_result = None
    if file is not None:
        file_bytes = await file.read()
        try:
            extension, _dimensions = validate_image_upload(
                filename=file.filename,
                content_type=file.content_type,
                file_bytes=file_bytes,
            )
        except ImageValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        active_id, original_path = save_original_upload(file_bytes, extension)
        seg_result = segment_bones(image_path=original_path, file_id=active_id)
        mask_path = OUTPUTS_DIR / active_id / "bone_mask.png"
    else:
        assert file_id is not None
        active_id = file_id.strip()
        original_path = _find_original_upload(active_id)
        mask_path = OUTPUTS_DIR / active_id / "bone_mask.png"
        if not mask_path.exists():
            seg_result = segment_bones(image_path=original_path, file_id=active_id)

    # Determine highlight region priority:
    # 1) Explicit manual bounding box in request
    # 2) Previously saved manual_annotation.json
    # 3) Automatic attention-based proposal (only if auto_highlight=True and classified abnormal)
    highlight_region_px = None
    highlight_source = "manual_user_selection"

    if all(v is not None for v in (highlight_x, highlight_y, highlight_width, highlight_height)):
        highlight_region_px = {
            "x": int(highlight_x),
            "y": int(highlight_y),
            "width": int(highlight_width),
            "height": int(highlight_height),
        }
    elif use_manual_annotation:
        saved = load_saved_manual_annotation(OUTPUTS_DIR / active_id / "manual_annotation.json")
        if saved and "region_px" in saved:
            highlight_region_px = saved["region_px"]

    if highlight_region_px is None and auto_highlight:
        cls_meta_path = OUTPUTS_DIR / active_id / "classification.json"
        is_abnormal = False
        if cls_meta_path.exists():
            try:
                cls_meta = json.loads(cls_meta_path.read_text(encoding="utf-8"))
                is_abnormal = cls_meta.get("classification") == "abnormal"
            except Exception:
                is_abnormal = False
        if is_abnormal:
            auto_box = propose_auto_region_from_attention(
                bone_mask_path=mask_path,
                gradcam_heatmap_path=OUTPUTS_DIR / active_id / "gradcam_heatmap.png",
                original_image_path=original_path,
            )
            if auto_box is not None:
                highlight_region_px = auto_box
                highlight_source = "auto_attention_proposal"

    try:
        if is_anatomical_template_available():
            mesh_result = generate_anatomical_bone_mesh(
                mask_path=mask_path,
                file_id=active_id,
                highlight_region_px=highlight_region_px,
                simulate_deformation=simulate_deformation,
                original_image_path=original_path,
                highlight_source=highlight_source,
                export_format=export_format,
            )
        else:
            mesh_result = generate_bone_mesh_from_mask(
                mask_path=mask_path,
                file_id=active_id,
                depth_scale=depth_scale,
                max_grid_size=max_grid_size,
                smooth_iterations=smooth_iterations,
                export_format=export_format,
                highlight_region_px=highlight_region_px,
                simulate_deformation=simulate_deformation,
                original_image_path=original_path,
                highlight_source=highlight_source,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    response = {
        "status": "success",
        "original_url": f"/uploads/{original_path.name}",
        "bone_mask_url": f"/outputs/{active_id}/bone_mask.png",
        **mesh_result,
    }
    if seg_result is not None:
        response["segmentation"] = {
            "method": seg_result["method"],
            "bone_coverage_percent": seg_result["bone_coverage_percent"],
            "segmented_image_url": seg_result["segmented_image_url"],
        }
    return response
