"""
Smooth approximate 2.5D bone mesh generator using 3D Marching Cubes & Taubin smoothing.

Replaces blocky front/back stitched side-walls with a seamless 3D volumetric
isosurface extracted by `skimage.measure.marching_cubes`:
    - Rounded, organic bone tubes with ZERO flat seam edges.
    - Subtle cortical/tumor relief preserved on the bone surface.
    - Volume-preserving Taubin smoothing (`filter_taubin`) eliminates stair-step
      ripples WITHOUT shrinking slender finger bones.
    - Exact alignment back to original X-ray pixel coordinates so auto/manual
      color highlighting and `mm` measurements remain spot-on.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.measure import marching_cubes
import trimesh

from app.config import OUTPUTS_DIR
from app.reconstruction.abnormality_highlight import (
    apply_manual_highlight,
    compute_region_measurements,
    save_highlighted_2d_overlay,
)
from app.reconstruction.depth_map import compute_bone_depth_map, save_depth_map_preview


def _apply_real_xray_bone_texture(
    vertices: np.ndarray,
    vertex_colors: np.ndarray,
    vertex_pixel_coords: np.ndarray,
    orig_gray: np.ndarray,
    depth_full: np.ndarray,
    highlight_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Shade every 3D bone vertex using the real input X-ray's enhanced cortical
    texture, joint-line contrast (Difference-of-Gaussians), and depth-based
    ambient occlusion so bones look naturally sculpted instead of flat clay.

    Also applies a very subtle high-pass micro-displacement along Z so 3-point
    studio lighting catches real calcified tumor roughness and joint ridges.
    """
    h, w = orig_gray.shape[:2]

    # Enhance real bone & tumor micro-detail (CLAHE + gentle unsharp mask)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    clahe_g = clahe.apply(orig_gray).astype(np.float32)

    blur_fine = cv2.GaussianBlur(clahe_g, (0, 0), sigmaX=1.8)
    detail = clahe_g - blur_fine  # high-pass texture (bone grain, tumor bumps, joint lines)

    # Wide-scale soft shading keeps bone brightness balanced across fingers & wrist
    blur_wide = cv2.GaussianBlur(clahe_g, (0, 0), sigmaX=max(8.0, min(h, w) * 0.04))
    local_contrast = clahe_g - 0.35 * blur_wide

    lo = float(np.percentile(local_contrast, 10))
    hi = float(np.percentile(local_contrast, 98))
    tex_norm = np.clip((local_contrast - lo) / max(1.0, hi - lo), 0.0, 1.0)

    # Combine broad tonal value + sharp cortical/joint detail
    detail_norm = np.clip(detail / 45.0, -1.0, 1.0)
    combined_tex = np.clip(tex_norm + 0.28 * detail_norm, 0.0, 1.0)

    # Sample at each vertex's exact original X-ray pixel coordinate
    xi = np.clip(np.round(vertex_pixel_coords[:, 0]).astype(np.int32), 0, w - 1)
    yi = np.clip(np.round(vertex_pixel_coords[:, 1]).astype(np.int32), 0, h - 1)

    v_tex = combined_tex[yi, xi]
    v_detail = detail_norm[yi, xi]
    v_depth = np.clip(depth_full[yi, xi], 0.0, 1.0)

    # Soft depth-based edge darkening + real X-ray shade (gives crisp porous bone look)
    edge_ao = 0.70 + 0.30 * np.power(v_depth, 0.38)
    shade = np.clip((0.40 + 0.62 * v_tex) * edge_ao, 0.28, 1.08)

    # Subtle physical micro-relief along Z so studio lights pick up tumor & joint texture
    updated_verts = vertices.copy()
    z_sign = np.where(updated_verts[:, 2] >= 0.0, 1.0, -1.0).astype(np.float32)
    # Taper displacement gently near silhouette edges so seams stay spotless
    edge_taper = np.clip(v_depth * 2.0, 0.0, 1.0)
    updated_verts[:, 2] += z_sign * (v_detail * 0.0042 * edge_taper)

    # Apply real shading to both normal ivory bone & highlighted coral-red region
    shaded_colors = vertex_colors.copy().astype(np.float32)
    if highlight_mask is not None and np.any(highlight_mask):
        # Slightly brighter base for highlighted tumor so red stays vivid while textured
        red_shade = np.clip(0.55 + 0.50 * v_tex[highlight_mask], 0.42, 1.12)
        shaded_colors[highlight_mask, :3] *= red_shade[:, None]
        non_hl = ~highlight_mask
        shaded_colors[non_hl, :3] *= shade[non_hl, None]
    else:
        shaded_colors[:, :3] *= shade[:, None]

    shaded_colors[:, :3] = np.clip(shaded_colors[:, :3], 0.0, 255.0)
    shaded_colors[:, 3] = 255.0
    return updated_verts, shaded_colors.astype(np.uint8)


def _build_marching_cubes_bone_mesh(
    depth_grid: np.ndarray,
    orig_width: int,
    orig_height: int,
    depth_scale: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a smooth, seamless rounded 3D bone volume from the 2D rounded depth
    map and extract the isosurface with Marching Cubes.

    Returns:
        (vertices_xyz, faces, vertex_pixel_coords)
    """
    gh, gw = depth_grid.shape
    if float(depth_grid.max()) <= 1e-6:
        raise ValueError("Segmented bone mask is empty; cannot generate a 3D mesh.")

    # Number of Z slices (half-thickness) scaled proportionally to grid & depth_scale
    longest_grid = max(gh, gw)
    half_z = max(10, min(26, int(round(longest_grid * depth_scale * 1.15))))
    gz = 2 * half_z + 1

    # Add 1-voxel zero padding on every side so Marching Cubes produces a fully closed surface
    padded_depth = np.pad(depth_grid, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    ph, pw = padded_depth.shape
    pz = gz + 2

    # Build Z coordinate profile [-1, +1] centered at half_z + 1
    z_coords = np.linspace(-1.0, 1.0, pz, dtype=np.float32)[:, None, None]
    z_abs = np.abs(z_coords)

    # Smooth volumetric SDF-like occupancy: inside bone where |z| < depth(y, x)
    # Using smooth falloff around the boundary yields silky normals from Marching Cubes
    depth_3d = padded_depth[None, :, :]
    volume = np.clip((depth_3d - z_abs) * 3.0, -1.0, 1.0).astype(np.float32)

    # Ensure outermost Z faces are strictly negative so mesh is watertight
    volume[0, :, :] = -1.0
    volume[-1, :, :] = -1.0

    # Extract smooth 0-level isosurface
    verts_zyx, faces, _normals, _values = marching_cubes(
        volume,
        level=0.0,
        spacing=(1.0, 1.0, 1.0),
    )

    # Convert padded voxel coordinates back to exact original X-ray pixel coordinates
    longest_orig = float(max(orig_width, orig_height))
    scale_x = float(orig_width - 1) / float(max(1, gw - 1))
    scale_y = float(orig_height - 1) / float(max(1, gh - 1))

    z_vox = verts_zyx[:, 0] - 1.0  # remove padding
    y_vox = verts_zyx[:, 1] - 1.0
    x_vox = verts_zyx[:, 2] - 1.0

    px_x = np.clip(x_vox * scale_x, 0.0, float(orig_width - 1))
    px_y = np.clip(y_vox * scale_y, 0.0, float(orig_height - 1))

    # Normalized X-ray-aligned 3D coordinates (centered at origin, Y pointing up)
    x_3d = (px_x - orig_width * 0.5) / longest_orig
    y_3d = (orig_height * 0.5 - px_y) / longest_orig
    z_norm = (z_vox - float(half_z)) / float(max(1, half_z))
    z_3d = z_norm * depth_scale

    vertices = np.stack([x_3d, y_3d, z_3d], axis=1).astype(np.float32)
    vertex_pixel_coords = np.stack([px_x, px_y], axis=1).astype(np.float32)

    return vertices, faces.astype(np.int64), vertex_pixel_coords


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
    Generate a smooth, seamless approximate 2.5D bone mesh (GLB and OBJ) from
    a clean binary bone mask using 3D Marching Cubes & Taubin smoothing.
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

    # Step 1: Compute rounded full-resolution depth map (with subtle bone/tumor relief)
    orig_gray = None
    if original_image_path is not None and original_image_path.exists():
        orig_gray = cv2.imread(str(original_image_path), cv2.IMREAD_GRAYSCALE)
    depth_full, max_dist_px = compute_bone_depth_map(
        mask_full,
        smooth_sigma=1.15,
        original_gray=orig_gray,
    )
    item_dir = output_dir / file_id
    item_dir.mkdir(parents=True, exist_ok=True)
    depth_preview_path = item_dir / "depth_map.png"
    save_depth_map_preview(depth_full, depth_preview_path)

    # Step 2: Downsample cleanly to balanced Marching Cubes grid
    mc_longest = min(max_grid_size, 220)
    longest = max(orig_w, orig_h)
    scale = min(1.0, mc_longest / float(longest))
    grid_w = max(16, int(round(orig_w * scale)))
    grid_h = max(16, int(round(orig_h * scale)))

    depth_grid = cv2.resize(depth_full, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)
    # Light extra smoothing on voxel depth removes any remaining diagonal ripples
    depth_grid = cv2.GaussianBlur(depth_grid, (0, 0), sigmaX=0.65)
    mask_grid = cv2.resize(mask_full, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST)
    depth_grid *= (mask_grid > 0).astype(np.float32)

    # Step 3: Build seamless rounded 3D bone surface via Marching Cubes
    vertices, faces, vertex_pixel_coords = _build_marching_cubes_bone_mesh(
        depth_grid=depth_grid,
        orig_width=orig_w,
        orig_height=orig_h,
        depth_scale=depth_scale,
    )

    # Step 4: Apply optional manual or Grad-CAM-referenced highlight
    vertices, vertex_colors, highlight_info = apply_manual_highlight(
        vertices=vertices,
        vertex_pixel_coords=vertex_pixel_coords,
        region_px=highlight_region_px,
        simulate_deformation=simulate_deformation,
        highlight_source=highlight_source,
    )

    # Step 4b: Compute 2D color overlay & approximate mm measurements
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

    # Step 5: Assemble Trimesh & apply volume-preserving Taubin smoothing
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_colors=vertex_colors,
        process=False,
    )
    # Fix triangle winding for consistent studio lighting
    trimesh.repair.fix_normals(mesh)

    taubin_iters = max(4, smooth_iterations * 3) if smooth_iterations > 0 else 0
    if taubin_iters > 0 and len(mesh.faces) > 0:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=taubin_iters)

    # Apply real X-ray bone texture, joint-line contrast & subtle micro-relief AFTER smoothing
    if orig_gray is not None:
        hl_mask = None
        if highlight_region_px is not None:
            rx = float(highlight_region_px["x"])
            ry = float(highlight_region_px["y"])
            rw = float(highlight_region_px["width"])
            rh = float(highlight_region_px["height"])
            px_x = vertex_pixel_coords[:, 0]
            px_y = vertex_pixel_coords[:, 1]
            hl_mask = (px_x >= rx) & (px_x <= rx + rw) & (px_y >= ry) & (px_y <= ry + rh)
        textured_verts, textured_colors = _apply_real_xray_bone_texture(
            vertices=np.asarray(mesh.vertices, dtype=np.float32),
            vertex_colors=vertex_colors,
            vertex_pixel_coords=vertex_pixel_coords,
            orig_gray=orig_gray,
            depth_full=depth_full,
            highlight_mask=hl_mask,
        )
        mesh.vertices = textured_verts
        mesh.visual.vertex_colors = textured_colors
        trimesh.repair.fix_normals(mesh)
    else:
        mesh.visual.vertex_colors = vertex_colors

    # Step 6: Export both GLB and OBJ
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
        "reconstruction_type": "approximate_2.5d_marching_cubes_surface",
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
            "smooth_iterations": taubin_iters,
            "bounding_box_min": [round(float(v), 4) for v in bounds[0]],
            "bounding_box_max": [round(float(v), 4) for v in bounds[1]],
        },
        "highlight_info": highlight_info,
        "disclaimer": (
            "Approximate 2.5D bone visualization generated from a single 2D X-ray "
            "mask and distance-transform Marching Cubes volume. It is NOT an exact "
            "patient-specific 3D anatomical reconstruction."
        ),
    }
