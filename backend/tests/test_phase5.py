"""
Standalone verification test script for Phase 5 (approximate 2.5D bone reconstruction).

Tests:
    - Distance-transform depth map generation
    - Double-sided rounded bone mesh generation + Laplacian smoothing
    - GLB and OBJ export + reload verification using Trimesh
    - Manual region highlighting alignment and optional simulated deformation

Run from the project root:
    .\\backend\\venv\\Scripts\\python.exe backend\\tests\\test_phase5.py
"""

from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
import trimesh

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import OUTPUTS_DIR, UPLOADS_DIR
from app.reconstruction.mesh_generator import generate_bone_mesh_from_mask
from app.segmentation.bone_segmentation import segment_bones


def make_hand_xray(path: Path) -> None:
    arr = np.full((420, 320), 18, dtype=np.uint8)
    # 3 distinct bone shafts resembling fingers/metacarpals
    arr[70:350, 70:105] = 210
    arr[45:365, 142:178] = 225
    arr[90:345, 215:248] = 200
    Image.fromarray(arr, mode="L").save(path, format="PNG")


def run_tests() -> None:
    fid = "_test_p5_bone"
    orig_path = UPLOADS_DIR / f"{fid}_original.png"
    out_dir = OUTPUTS_DIR / fid
    make_hand_xray(orig_path)

    try:
        print("1. Segmenting synthetic hand X-ray (Phase 4)...")
        seg = segment_bones(image_path=orig_path, file_id=fid)
        mask_path = out_dir / "bone_mask.png"
        assert mask_path.exists()
        print(f"   OK -> contours_kept={seg['contours_kept']}, coverage={seg['bone_coverage_percent']}%")

        print("2. Generating 2.5D bone mesh (GLB + OBJ) with manual highlight...")
        highlight_box = {"x": 135, "y": 140, "width": 55, "height": 60}
        res = generate_bone_mesh_from_mask(
            mask_path=mask_path,
            file_id=fid,
            depth_scale=0.10,
            max_grid_size=140,
            smooth_iterations=3,
            export_format="glb",
            highlight_region_px=highlight_box,
            simulate_deformation=False,
        )
        assert res["reconstruction_type"] == "approximate_2.5d_distance_transform_surface"
        assert res["highlight_info"]["highlighted"] is True
        assert res["highlight_info"]["highlighted_vertex_count"] > 0
        assert res["highlight_info"]["simulated_deformation_applied"] is False
        print(f"   OK -> stats={res['mesh_stats']}")
        print(f"   OK -> highlighted_vertices={res['highlight_info']['highlighted_vertex_count']}")

        print("3. Reloading exported GLB & OBJ files with Trimesh to verify validity...")
        glb_path = out_dir / "bone_model.glb"
        obj_path = out_dir / "bone_model.obj"
        depth_path = out_dir / "depth_map.png"
        assert glb_path.exists() and glb_path.stat().st_size > 1000
        assert obj_path.exists() and obj_path.stat().st_size > 1000
        assert depth_path.exists()

        loaded_obj = trimesh.load(str(obj_path), force="mesh")
        assert len(loaded_obj.vertices) > 0 and len(loaded_obj.faces) > 0

        loaded_glb = trimesh.load(str(glb_path), force="mesh")
        assert len(loaded_glb.vertices) > 0 and len(loaded_glb.faces) > 0
        print(
            f"   OK -> GLB={glb_path.stat().st_size} bytes ({len(loaded_glb.vertices)} verts, {len(loaded_glb.faces)} faces)"
        )
        print(
            f"   OK -> OBJ={obj_path.stat().st_size} bytes ({len(loaded_obj.vertices)} verts, {len(loaded_obj.faces)} faces)"
        )

        print("4. Testing optional simulated deformation flag...")
        res_sim = generate_bone_mesh_from_mask(
            mask_path=mask_path,
            file_id=fid,
            depth_scale=0.10,
            max_grid_size=120,
            smooth_iterations=2,
            export_format="obj",
            highlight_region_px=highlight_box,
            simulate_deformation=True,
        )
        assert res_sim["highlight_info"]["simulated_deformation_applied"] is True
        assert res_sim["model_url"].endswith(".obj")
        print(f"   OK -> simulated deformation applied, primary model_url={res_sim['model_url']}")

        print("\nAll Phase 5 2.5D bone reconstruction tests passed successfully.")
    finally:
        orig_path.unlink(missing_ok=True)
        if out_dir.exists():
            shutil.rmtree(out_dir)


if __name__ == "__main__":
    run_tests()
