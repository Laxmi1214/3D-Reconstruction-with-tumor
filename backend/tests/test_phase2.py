"""
Standalone verification test script for Phase 2 (MURA DenseNet-169 classification).

Run from the project root:
    .\\backend\\venv\\Scripts\\python.exe backend\\tests\\test_phase2.py
"""

from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ai.classifier import ModelNotLoadedError, MuraClassifier
from app.config import MODEL_PATH, UPLOADS_DIR


def make_test_image(path: Path, brightness: int = 180) -> None:
    arr = np.full((320, 240), 20, dtype=np.uint8)
    arr[60:260, 95:145] = brightness
    Image.fromarray(arr, mode="L").save(path, format="PNG")


def run_tests() -> None:
    print("1. Testing missing-weights error handling...")
    missing_clf = MuraClassifier(model_path=BACKEND_DIR / "models" / "_does_not_exist.pt")
    loaded = missing_clf.load()
    assert loaded is False
    assert missing_clf.get_status()["model_loaded"] is False
    assert "not found" in (missing_clf.load_error or "").lower()
    try:
        missing_clf.predict(Path("_unused.png"))
        raise AssertionError("Should raise ModelNotLoadedError when weights are missing")
    except ModelNotLoadedError:
        print("   OK -> clearly reported missing weights and refused prediction.")

    print(f"2. Testing strict loading of MURA DenseNet-169 checkpoint from {MODEL_PATH}...")
    assert MODEL_PATH.exists(), f"Missing downloaded checkpoint: {MODEL_PATH}"
    clf = MuraClassifier(model_path=MODEL_PATH)
    loaded = clf.load()
    assert loaded is True, f"Failed to load checkpoint: {clf.load_error}"
    print(f"   OK -> loaded '{clf.model_name}' on device='{clf.device}' (strict=True)")

    print("3. Testing CPU inference on a synthetic image...")
    tmp_path = UPLOADS_DIR / "_test_phase2_synthetic.png"
    make_test_image(tmp_path)
    try:
        res = clf.predict(tmp_path)
        assert res["classification"] in {"normal", "abnormal"}
        assert 0.0 <= res["abnormality_score"] <= 1.0
        assert res["gradcam_overlay_url"] is None
        print(f"   OK -> {res}")
    finally:
        tmp_path.unlink(missing_ok=True)

    print("\nAll Phase 2 unit tests passed successfully.")


if __name__ == "__main__":
    run_tests()
