"""
Standalone verification test script for Phase 3 (Grad-CAM & manual region selection).

Run from the project root:
    .\\backend\\venv\\Scripts\\python.exe backend\\tests\\test_phase3.py
"""

from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ai.classifier import mura_classifier
from app.ai.gradcam import generate_gradcam_for_classifier, save_manual_region_annotation
from app.config import OUTPUTS_DIR, UPLOADS_DIR


def make_sample_png(path: Path, pattern: str = "normal") -> bytes:
    """Generate a synthetic grayscale X-ray-like image (normal vs. bright focal artifact)."""
    arr = np.full((360, 260), 20, dtype=np.uint8)
    arr[50:310, 105:155] = 195  # Vertical bone shaft
    if pattern == "abnormal_like":
        # Add irregular bright spot/discontinuity for visual Grad-CAM comparison
        arr[150:195, 115:165] = 255
        arr[168:178, 105:155] = 35
    Image.fromarray(arr, mode="L").save(path, format="PNG")
    return path.read_bytes()


def run_tests() -> None:
    print("1. Loading pretrained MURA DenseNet-169 classifier on CPU...")
    assert mura_classifier.load() is True, f"Failed to load model: {mura_classifier.load_error}"
    print(f"   OK -> loaded on {mura_classifier.device}")

    for idx, pattern in enumerate(["normal", "abnormal_like"]):
        file_id = f"_test_p3_{pattern}"
        orig_path = UPLOADS_DIR / f"{file_id}_original.png"
        out_dir = OUTPUTS_DIR / file_id
        orig_bytes = make_sample_png(orig_path, pattern=pattern)
        try:
            print(f"{idx + 2}. Testing Grad-CAM generation for '{pattern}' sample...")
            res = generate_gradcam_for_classifier(
                classifier=mura_classifier,
                image_path=orig_path,
                file_id=file_id,
            )
            heatmap_file = out_dir / "gradcam_heatmap.png"
            overlay_file = out_dir / "gradcam_overlay.png"
            assert heatmap_file.exists() and overlay_file.exists()
            assert orig_path.read_bytes() == orig_bytes, "Original X-ray must stay unchanged!"

            # Confirm heatmap & overlay match original image dimensions exactly
            with Image.open(overlay_file) as im:
                assert im.size == (260, 360), f"Unexpected overlay size: {im.size}"
            with Image.open(heatmap_file) as hm:
                assert hm.size == (260, 360), f"Unexpected heatmap size: {hm.size}"

            print(
                f"   OK -> class={res['classification']}, score={res['abnormality_score']}, "
                f"target_layer='{res['gradcam_target_layer']}', "
                f"feat_map={res['gradcam_feature_map_size']}, "
                f"crop_box={res['gradcam_aligned_crop_box']}"
            )

            if pattern == "abnormal_like":
                print("4. Testing manual region selection annotation...")
                ann = save_manual_region_annotation(
                    file_id=file_id,
                    image_path=orig_path,
                    x=95,
                    y=140,
                    width=80,
                    height=70,
                    label="suspected_region",
                    note="Manual demo confirmation",
                )
                assert (out_dir / "manual_selection_overlay.png").exists()
                assert (out_dir / "manual_annotation.json").exists()
                assert ann["source"] == "manual_user_selection"
                print(f"   OK -> manual annotation saved: {ann['preview_url']}")
        finally:
            orig_path.unlink(missing_ok=True)
            if out_dir.exists():
                shutil.rmtree(out_dir)

    print("\nAll Phase 3 Grad-CAM & manual annotation tests passed successfully.")


if __name__ == "__main__":
    run_tests()
