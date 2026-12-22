"""
Manual abnormality highlighting helper for 2.5D bone meshes (Phase 5).

Highlights vertices aligned with a manually selected bounding box region in a
contrasting color. Optionally applies a small, clearly labeled *simulated*
surface bump for demonstration purposes only (disabled by default).

Does NOT invent tumor geometry or tumor size from AI classification scores.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

# RGBA vertex colors (0-255)
DEFAULT_BONE_COLOR = np.array([232, 226, 212, 255], dtype=np.uint8)
HIGHLIGHT_COLOR = np.array([235, 72, 62, 255], dtype=np.uint8)


def load_saved_manual_annotation(annotation_path: Path) -> Optional[Dict[str, Any]]:
    """Load a previously saved Phase 3 manual annotation JSON if it exists."""
    if not annotation_path.exists():
        return None
    try:
        return json.loads(annotation_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def apply_manual_highlight(
    vertices: np.ndarray,
    vertex_pixel_coords: np.ndarray,
    region_px: Optional[Dict[str, int]],
    simulate_deformation: bool = False,
    deformation_strength: float = 0.035,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Assign per-vertex RGBA colors and optional simulated local bump.

    Args:
        vertices: (N, 3) float32 array of mesh vertex positions (X, Y, Z).
        vertex_pixel_coords: (N, 2) float32 array storing each vertex's original
            X-ray pixel coordinates (px_x, px_y) for exact alignment.
        region_px: Optional dict {"x", "y", "width", "height"} in original pixels.
        simulate_deformation: If True, apply a subtle radial bump ONLY inside the
            manually selected region (clearly marked as simulated).

    Returns:
        (updated_vertices, vertex_colors_rgba, highlight_info)
    """
    n_verts = len(vertices)
    updated_verts = vertices.copy()
    colors = np.tile(DEFAULT_BONE_COLOR, (n_verts, 1))

    if not region_px:
        return updated_verts, colors, {
            "highlighted": False,
            "source": None,
            "region_px": None,
            "highlighted_vertex_count": 0,
            "simulated_deformation_applied": False,
        }

    rx = float(region_px["x"])
    ry = float(region_px["y"])
    rw = float(region_px["width"])
    rh = float(region_px["height"])

    px_x = vertex_pixel_coords[:, 0]
    px_y = vertex_pixel_coords[:, 1]

    inside = (px_x >= rx) & (px_x <= rx + rw) & (px_y >= ry) & (px_y <= ry + rh)
    hit_count = int(np.count_nonzero(inside))

    if hit_count > 0:
        colors[inside] = HIGHLIGHT_COLOR

        if simulate_deformation and rw > 0 and rh > 0:
            # Smooth cosine dome centered in the manually selected region
            cx = rx + rw * 0.5
            cy = ry + rh * 0.5
            nx = (px_x[inside] - cx) / max(1.0, rw * 0.5)
            ny = (px_y[inside] - cy) / max(1.0, rh * 0.5)
            r = np.sqrt(nx * nx + ny * ny)
            falloff = np.where(r < 1.0, 0.5 * (1.0 + np.cos(np.pi * r)), 0.0)
            signs = np.where(updated_verts[inside, 2] >= 0.0, 1.0, -1.0)
            updated_verts[inside, 2] += signs * (falloff * deformation_strength)

    return updated_verts, colors, {
        "highlighted": hit_count > 0,
        "source": "manual_user_selection",
        "region_px": {
            "x": int(rx),
            "y": int(ry),
            "width": int(rw),
            "height": int(rh),
        },
        "highlighted_vertex_count": hit_count,
        "highlight_color_rgba": HIGHLIGHT_COLOR.tolist(),
        "simulated_deformation_applied": bool(simulate_deformation and hit_count > 0),
        "note": (
            "Highlight reflects a manually selected region, not automated tumor "
            "segmentation. Any deformation is simulated for visual demonstration only."
        ),
    }
