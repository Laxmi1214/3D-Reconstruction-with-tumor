"""
Quick standalone test script for Phase 1 (setup & dual-pipeline preprocessing).

Run from the backend/ directory:
    .\\venv\\Scripts\\python.exe tests/test_phase1.py
"""

from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image

# Ensure backend/ is on sys.path so `app` can be imported directly
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import OUTPUTS_DIR, UPLOADS_DIR
from app.main import app
from app.preprocessing.image_processing import (
    ImageValidationError,
    prepare_for_ai_inference,
    prepare_for_segmentation,
    validate_image_upload,
)


def make_synthetic_xray_bytes(width: int = 400, height: int = 600) -> bytes:
    """Create a simple synthetic grayscale PNG resembling a bright bone on dark background."""
    img = np.zeros((height, width), dtype=np.uint8)
    # Dark soft background with subtle noise
    img[:, :] = 20
    # Draw two bright vertical rectangles representing approximate bone shafts
    img[100:500, 140:185] = 210
    img[120:480, 225:265] = 195
    buf = BytesIO()
    Image.fromarray(img, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def run_tests() -> None:
    print("1. Testing valid image upload validation...")
    png_bytes = make_synthetic_xray_bytes()
    ext, dims = validate_image_upload("sample_hand.png", "image/png", png_bytes)
    assert ext == ".png", f"Expected .png, got {ext}"
    assert dims == (400, 600), f"Expected (400, 600), got {dims}"
    print(f"   OK -> ext={ext}, dimensions={dims}")

    print("2. Testing invalid extension rejection...")
    try:
        validate_image_upload("notes.txt", "text/plain", b"hello")
        raise AssertionError("Should have rejected .txt file")
    except ImageValidationError as exc:
        print(f"   OK -> rejected as expected: {exc}")

    print("3. Testing corrupted image rejection...")
    try:
        validate_image_upload("broken.png", "image/png", b"not-a-real-png")
        raise AssertionError("Should have rejected corrupted PNG")
    except ImageValidationError as exc:
        print(f"   OK -> rejected as expected: {exc}")

    print("4. Testing separate segmentation and AI preprocessing pipelines...")
    tmp_path = UPLOADS_DIR / "_test_phase1_synthetic.png"
    tmp_path.write_bytes(png_bytes)
    try:
        seg = prepare_for_segmentation(tmp_path)
        assert seg["grayscale"].shape == (600, 400)
        assert seg["enhanced"].shape == (600, 400)
        assert seg["enhanced"].dtype == np.uint8

        ai = prepare_for_ai_inference(tmp_path)
        assert ai["tensor_shape"] == [3, 320, 320], f"Unexpected shape: {ai['tensor_shape']}"
        assert ai["tensor_dtype"] == "float32"
        assert ai["background_padding"]["pad_left"] > 0

        # Confirm original file was not modified
        assert tmp_path.read_bytes() == png_bytes, "Original file must remain unchanged!"
        print(
            f"   OK -> seg={seg['processed_size']}, "
            f"ai_tensor={ai['tensor_shape']} ({ai['tensor_dtype']}), "
            f"range={ai['value_range']}, original unchanged=True"
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    print("5. Testing FastAPI routes registration & /health handler...")
    app_route_paths = {getattr(r, "path", None) for r in app.routes}
    from app.api.routes import health_check, router as api_router

    router_paths = {getattr(r, "path", None) for r in api_router.routes}
    assert "/health" in router_paths, "Missing /health route"
    assert "/preprocess" in router_paths, "Missing /preprocess route"
    assert "/uploads" in app_route_paths and "/outputs" in app_route_paths, "Missing static mounts"

    health = health_check()
    assert health["status"] == "ok"
    assert health["model_loaded"] is False
    print(f"   OK -> /health returned: {health}")

    print("\nAll Phase 1 unit tests passed successfully.")
    print(f"Uploads dir: {UPLOADS_DIR}")
    print(f"Outputs dir: {OUTPUTS_DIR}")


if __name__ == "__main__":
    run_tests()
