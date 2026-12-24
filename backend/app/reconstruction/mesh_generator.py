"""
Approximate 2.5D bone surface mesh generator using NumPy, OpenCV, and Trimesh (Phase 5).

Builds a floating double-sided (front + back) rounded bone mesh directly from
the segmented binary bone mask and distance-transform depth map:
    - Preserves the exact visible bone arrangement and aspect ratio of the X-ray.
    - Generates NO outer hand mannequin or skin shell.
    - Applies gentle Laplacian smoothing via Trimesh.
    - Exports both GLB (binary glTF with vertex colors) and OBJ formats.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import trimesh

from app.config import OUTPUTS_DIR
from app.reconstruction.abnormality_highlight import (
    apply_manual_highlight,
    compute_region_measurements,
    save_highlighted_2d_overlay,
)
from app.reconstruction.depth_map import compute_bone_depth_map, save_depth_map_preview


def _build_double_sided_bone_mesh(
    mask_grid: np.ndarray,
    depth_grid: np.ndarray,
    orig_width: int,
    orig_height: int,
    depth_scale: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create a double-sided mesh (front +z and mirrored back -z surfaces) stitched
    along bone boundaries so the model looks solid when rotated 360 degrees.

    Returns:
        (vertices, faces, vertex_pixel_coords)
    """
    gh, gw = mask_grid.shape
    solid = mask_grid > 0
    longest = float(max(orig_width, orig_height))

    # Map grid indices back to exact original X-ray pixel coordinates
    xs_grid = np.linspace(0.0, float(orig_width - 1), gw, dtype=np.float32)
    ys_grid = np.linspace(0.0, float(orig_height - 1), gh, dtype=np.float32)
    px_x, px_y = np.meshgrid(xs_grid, ys_grid)

    # Normalized X-ray-aligned 3D coordinates (centered at origin, Y pointing up)
    x_3d = (px_x - orig_width * 0.5) / longest
    y_3d = (orig_height * 0.5 - px_y) / longest
    z_3d = depth_grid * depth_scale

    front_idx = np.full((gh, gw), -1, dtype=np.int32)
    back_idx = np.full((gh, gw), -1, dtype=np.int32)

    valid_coords = np.argwhere(solid)
    n_valid = len(valid_coords)
    if n_valid == 0:
        raise ValueError("Segmented bone mask is empty; cannot generate a 3D mesh.")

    rows = valid_coords[:, 0]
    cols = valid_coords[:, 1]

    front_idx[rows, cols] = np.arange(n_valid, dtype=np.int32)
    back_idx[rows, cols] = np.arange(n_valid, 2 * n_valid, dtype=np.int32)

    front_verts = np.stack([x_3d[rows, cols], y_3d[rows, cols], z_3d[rows, cols]], axis=1)
    back_verts = np.stack([x_3d[rows, cols], y_3d[rows, cols], -z_3d[rows, cols]], axis=1)
    vertices = np.vstack([front_verts, back_verts]).astype(np.float32)

    pix_coords = np.stack([px_x[rows, cols], px_y[rows, cols]], axis=1)
    vertex_pixel_coords = np.vstack([pix_coords, pix_coords]).astype(np.float32)

    faces: list[list[int]] = []

    # Create front and back triangles for every 2x2 quad wholly inside the bone mask
    for r in range(gh - 1):
        for c in range(gw - 1):
            a = int(front_idx[r, c])
            b = int(front_idx[r, c + 1])
            c_idx = int(front_idx[r + 1, c + 1])
            d = int(front_idx[r + 1, c])
            if a >= 0 and b >= 0 and c_idx >= 0 and d >= 0:
                # Front surface (+Z normal, CCW winding)
                faces.append([a, d, c_idx])
                faces.append([a, c_idx, b])
                # Back surface (-Z normal, reversed winding)
                ab, bb, cb, db = a + n_valid, b + n_valid, c_idx + n_valid, d + n_valid
                faces.append([ab, cb, db])
                faces.append([ab, bb, cb])

    if not faces:
        raise ValueError(
            "Bone regions are too thin at this grid resolution to build triangles. "
            "Try increasing max_grid_size."
        )

    # Stitch front-to-back side walls along boundary edges so edges look closed
    for r in range(gh - 1):
        for c in range(gw - 1):
            if front_idx[r, c] < 0 or front_idx[r, c + 1] < 0 or front_idx[r + 1, c] < 0 or front_idx[r + 1, c + 1] < 0:
                continue
            # Top edge
            if r == 0 or not (front_idx[r - 1, c] >= 0 and front_idx[r - 1, c + 1] >= 0):
                u, v = int(front_idx[r, c]), int(front_idx[r, c + 1])
                faces.append([u, v, v + n_valid])
                faces.append([u, v + n_valid, u + n_valid])
            # Bottom edge
            if r == gh - 2 or not (front_idx[r + 2, c] >= 0 and front_idx[r + 2, c + 1] >= 0):
                u, v = int(front_idx[r + 1, c]), int(front_idx[r + 1, c + 1])
                faces.append([u, v + n_valid, v])
                faces.append([u, u + n_valid, v + n_valid])
            # Left edge
            if c == 0 or not (front_idx[r, c - 1] >= 0 and front_idx[r + 1, c - 1] >= 0):
                u, v = int(front_idx[r, c]), int(front_idx[r + 1, c])
                faces.append([u, u + n_valid, v + n_valid])
                faces.append([u, v + n_valid, v])
            # Right edge
            if c == gw - 2 or not (front_idx[r, c + 2] >= 0 and front_idx[r + 1, c + 2] >= 0):
                u, v = int(front_idx[r, c + 1]), int(front_idx[r + 1, c + 1])
                faces.append([u, v + n_valid, u + n_valid])
                faces.append([u, v, v + n_valid])

    return vertices, np.asarray(faces, dtype=np.int64), vertex_pixel_coords


def generate_bone_mesh_from_mask(
    mask_path: Path,
    file_id: str,
    depth_scale: float = 0.068,
    max_grid_size: int = 260,
    smooth_iterations: int = 2,
    export_format: str = "glb",
    highlight_region_px: Optional[Dict[str, int]] = None,
    simulate_deformation: bool = False,
    output_dir: Path = OUTPUTS_DIR,
    original_image_path: Optional[Path] = None,
    highlight_source: str = "manual_user_selection",
) -> Dict[str, Any]:
    """
    Generate an approximate 2.5D bone surface mesh (GLB and OBJ) from a binary
    bone mask produced by Phase 4.
    """
    if export_format.lower() not in {"glb", "obj"}:
        raise ValueError("export_format must be 'glb' or 'obj'.")
    if depth_scale <= 0 or depth_scale > 0.5:
        raise ValueError("depth_scale must be between 0.0 and 0.5.")
    if not (32 <= max_grid_size <= 400):
        raise ValueError("max_grid_size must be between 32 and 400.")
    if not (0 <= smooth_iterations <= 15):
        raise ValueError("smooth_iterations must be between 0 and 15.")

    mask_full = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_full is None:
        raise ValueError(f"Could not read bone mask image at '{mask_path}'.")

    orig_h, orig_w = mask_full.shape[:2]

    # Step 1: Compute full-resolution approximate depth map & save preview
    orig_gray = None
    if original_image_path is not None and original_image_path.exists():
        orig_gray = cv2.imread(str(original_image_path), cv2.IMREAD_GRAYSCALE)
    depth_full, max_dist_px = compute_bone_depth_map(
        mask_full,
        smooth_sigma=1.2,
        original_gray=orig_gray,
    )
    item_dir = output_dir / file_id
    item_dir.mkdir(parents=True, exist_ok=True)
    depth_preview_path = item_dir / "depth_map.png"
    save_depth_map_preview(depth_full, depth_preview_path)

    # Step 2: Downsample mask and depth map for lightweight interactive 3D mesh
    longest = max(orig_w, orig_h)
    scale = min(1.0, max_grid_size / float(longest))
    grid_w = max(8, int(round(orig_w * scale)))
    grid_h = max(8, int(round(orig_h * scale)))

    mask_grid = cv2.resize(mask_full, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST)
    depth_grid = cv2.resize(depth_full, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)

    # Step 3: Build double-sided bone surface mesh aligned with X-ray coordinates
    vertices, faces, vertex_pixel_coords = _build_double_sided_bone_mesh(
        mask_grid=mask_grid,
        depth_grid=depth_grid,
        orig_width=orig_w,
        orig_height=orig_h,
        depth_scale=depth_scale,
    )

    # Step 4: Apply optional manual or auto-proposed abnormality highlight
    vertices, vertex_colors, highlight_info = apply_manual_highlight(
        vertices=vertices,
        vertex_pixel_coords=vertex_pixel_coords,
        region_px=highlight_region_px,
        simulate_deformation=simulate_deformation,
        highlight_source=highlight_source,
    )

    # Step 4b: Compute vertebrae-style 2D color overlay & Length/Width/Breadth estimates
    if highlight_region_px is not None:
        sub_mask, measurements = compute_region_measurements(mask_full, highlight_region_px)
        highlight_info["measurements"] = measurements
        if original_image_path is not None and original_image_path.exists():
            overlay_path = item_dir / "highlighted_overlay.png"
            save_highlighted_2d_overlay(
                original_image_path=original_image_path,
                sub_mask=sub_mask,
                measurements=measurements,
                output_path=overlay_path,
            )
            highlight_info["highlighted_overlay_url"] = f"/outputs/{file_id}/{overlay_path.name}"

    # Step 5: Assemble Trimesh object and apply basic Laplacian smoothing
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_colors=vertex_colors,
        process=False,
    )

    if smooth_iterations > 0 and len(mesh.faces) > 0:
        trimesh.smoothing.filter_laplacian(mesh, lamb=0.35, iterations=smooth_iterations)
        # Re-apply colors after smoothing to ensure they remain intact
        mesh.visual.vertex_colors = vertex_colors

    # Step 6: Export both GLB (Three.js friendly) and OBJ (universal mesh viewers)
    glb_path = item_dir / "bone_model.glb"
    obj_path = item_dir / "bone_model.obj"
    mesh.export(str(glb_path), file_type="glb")
    mesh.export(str(obj_path), file_type="obj")

    primary_url = (
        f"/outputs/{file_id}/{glb_path.name}"
        if export_format.lower() == "glb"
        else f"/outputs/{file_id}/{obj_path.name}"
    )

    bounds = mesh.bounds.tolist()
    return {
        "file_id": file_id,
        "reconstruction_type": "approximate_2.5d_distance_transform_surface",
        "model_url": primary_url,
        "glb_url": f"/outputs/{file_id}/{glb_path.name}",
        "obj_url": f"/outputs/{file_id}/{obj_path.name}",
        "depth_map_url": f"/outputs/{file_id}/{depth_preview_path.name}",
        "original_image_size": {"width": orig_w, "height": orig_h},
        "mesh_grid_size": {"width": grid_w, "height": grid_h},
        "mesh_stats": {
            "vertex_count": int(len(mesh.vertices)),
            "face_count": int(len(mesh.faces)),
            "depth_scale": depth_scale,
            "max_distance_transform_px": round(max_dist_px, 2),
            "smooth_iterations": smooth_iterations,
            "bounding_box_min": [round(float(v), 4) for v in bounds[0]],
            "bounding_box_max": [round(float(v), 4) for v in bounds[1]],
        },
        "highlight_info": highlight_info,
        "disclaimer": (
            "Approximate 2.5D bone visualization generated from a single 2D X-ray "
            "mask and distance-transform depth profile. It is NOT an exact "
            "patient-specific 3D anatomical reconstruction."
        ),
    }
