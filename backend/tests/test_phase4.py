"""
Standalone verification test script for Phase 4 (traditional CV bone segmentation).

Run from the project root:
    .\\backend\\venv\\Scripts\\python.exe backend\\tests\\test_phase4.py
"""

from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import OUTPUTS_DIR, UPLOADS_DIR
from app.segmentation.bone_segmentation import segment_bones


def make_hand_like_xray(path: Path, variant: str = "clean") -> None:
    """Create synthetic X-ray-like images representing different exposure/noise cases."""
    rng = np.random.default_rng(42)
    h, w = 420, 320
    img = np.full((h, w), 18, dtype=np.uint8)

    # Draw 3 vertical bone-like shafts (approximate fingers/metacarpals)
    for x1, x2, y1, y2, val in [
        (70, 102, 70, 340, 205),
        (140, 176, 45, 355, 220),
        (215, 248, 85, 335, 195),
    ]:
        img[y1:y2, x1:x2] = val

    if variant == "noisy":
        # Add speckle noise + tiny bright artifacts that morphology/area filter should drop
        noise = rng.normal(0, 18, (h, w))
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        img[20:26, 20:26] = 250
        img[390:395, 290:295] = 250
    elif variant == "faint":
        # Lower bone contrast against soft-tissue-like background
        img = np.clip(img.astype(np.float32) * 0.55 + 35, 0, 255).astype(np.uint8)

    Image.fromarray(img, mode="L").save(path, format="PNG")


def run_tests() -> None:
    cases = [
        ("clean", "otsu", True),
        ("noisy", "otsu", True),
        ("faint", "adaptive", True),
        ("clean", "manual", False),
    ]

    for idx, (variant, method, use_clahe) in enumerate(cases, start=1):
        fid = f"_test_p4_{variant}_{method}"
        orig = UPLOADS_DIR / f"{fid}_original.png"
        out_dir = OUTPUTS_DIR / fid
        make_hand_like_xray(orig, variant=variant)
        orig_bytes = orig.read_bytes()
        try:
            res = segment_bones(
                image_path=orig,
                file_id=fid,
                method=method,
                manual_threshold=110,
                min_contour_area=150,
                use_clahe=use_clahe,
            )
            assert orig.read_bytes() == orig_bytes, "Original image must remain unchanged!"
            assert res["image_size"] == {"width": 320, "height": 420}
            assert res["contours_kept"] >= 1, f"Expected contours for {variant}/{method}"

            for fname in [
                "bone_mask.png",
                "segmented_bones.png",
                "segmented_bones_transparent.png",
                "bone_contours.png",
            ]:
                p = out_dir / fname
                assert p.exists(), f"Missing output {p}"
                with Image.open(p) as im:
                    assert im.size == (320, 420), f"Dimension mismatch in {fname}: {im.size}"

            # Confirm binary mask contains only 0 and 255
            mask_arr = np.array(Image.open(out_dir / "bone_mask.png"))
            assert set(np.unique(mask_arr)).issubset({0, 255})

            print(
                f"{idx}. OK [{variant}/{method}, clahe={use_clahe}] -> "
                f"thresh={res['threshold_used']}, contours_kept={res['contours_kept']} "
                f"(raw={res['contours_detected_raw']}), coverage={res['bone_coverage_percent']}%"
            )
        finally:
            orig.unlink(missing_ok=True)
            if out_dir.exists():
                shutil.rmtree(out_dir)

    print("\nAll Phase 4 bone segmentation tests passed successfully.")


if __name__ == "__main__":
    run_tests()
