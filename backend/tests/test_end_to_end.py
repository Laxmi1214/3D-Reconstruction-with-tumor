"""
End-to-end integration test for the complete Phase 7 workflow (Windows / CPU).

Verifies the single-file_id pipeline against a live FastAPI server:
    GET  /health
    POST /classify      (invalid .txt rejected, corrupted .png rejected, valid PNG -> score + Grad-CAM)
    POST /segment       (reuses file_id -> binary mask + segmented + transparent + contours)
    POST /annotations   (manual region confirmation -> JSON + preview PNG)
    POST /reconstruct   (reuses file_id + mask + annotation -> GLB, OBJ, depth map, highlighted vertices)
    Verify downloaded GLB & OBJ reload cleanly in Trimesh
    Verify original X-ray preserved byte-for-byte
    Verify missing file_id returns HTTP 404

Run from the project root:
    .\\backend\\venv\\Scripts\\python.exe backend\\tests\\test_end_to_end.py
"""

from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image
import trimesh

BACKEND_DIR = Path(__file__).resolve().parent.parent
PORT = 8017
BASE_URL = f"http://127.0.0.1:{PORT}"


def make_hand_xray_bytes(variant: str = "normal") -> bytes:
    arr = np.full((380, 280), 18, dtype=np.uint8)
    arr[60:320, 65:100] = 205
    arr[40:335, 125:162] = 220
    arr[75:310, 188:220] = 195
    if variant == "focal_artifact":
        arr[150:195, 130:175] = 255
        arr[168:178, 125:162] = 30
    buf = BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def post_multipart(url: str, filename: str, content_type: str, data: bytes) -> tuple[int, dict]:
    boundary = "----Phase7E2EBoundary"
    payload = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + data + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def post_form(url: str, fields: dict) -> tuple[int, dict]:
    body = urllib.parse.urlencode(fields).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def fetch_bytes(relative_url: str) -> bytes:
    with urllib.request.urlopen(f"{BASE_URL}{relative_url}", timeout=15) as resp:
        assert resp.status == 200, f"Expected 200 for {relative_url}, got {resp.status}"
        return resp.read()


def run_e2e() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(BACKEND_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    created_ids: list[str] = []
    try:
        # 1. Wait for startup & verify /health
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                    health = json.loads(r.read().decode("utf-8"))
                    break
            except Exception:
                time.sleep(0.3)
        else:
            raise RuntimeError("FastAPI server failed to start within timeout.")

        assert health["status"] == "ok"
        assert health["model_loaded"] is True, f"Model did not load: {health}"
        print(f"1. OK /health -> model_loaded=True, device={health['device']}, version={health['version']}")

        # 2. Invalid upload & missing file_id handling
        code_txt, _ = post_multipart(f"{BASE_URL}/classify", "bad.txt", "text/plain", b"not an image")
        assert code_txt == 400, f"Expected 400 for .txt upload, got {code_txt}"
        code_corrupt, _ = post_multipart(f"{BASE_URL}/classify", "corrupt.png", "image/png", b"broken-bytes")
        assert code_corrupt == 400, f"Expected 400 for corrupted PNG, got {code_corrupt}"
        code_missing, _ = post_form(f"{BASE_URL}/segment", {"file_id": "nonexistent123"})
        assert code_missing == 404, f"Expected 404 for unknown file_id, got {code_missing}"
        print("2. OK error handling -> .txt=400, corrupt.png=400, unknown file_id=404")

        # 3. Full single-file_id workflow for normal & focal_artifact examples
        for idx, variant in enumerate(["normal", "focal_artifact"], start=3):
            png_bytes = make_hand_xray_bytes(variant)
            code, cls_res = post_multipart(f"{BASE_URL}/classify", f"{variant}.png", "image/png", png_bytes)
            assert code == 200, f"/classify failed ({code}): {cls_res}"
            fid = cls_res["file_id"]
            created_ids.append(fid)

            assert cls_res["classification"] in {"normal", "abnormal"}
            assert 0.0 <= cls_res["abnormality_score"] <= 1.0
            assert cls_res["gradcam_overlay_url"] and cls_res["gradcam_heatmap_url"]

            # Original preserved byte-for-byte
            assert fetch_bytes(cls_res["original_url"]) == png_bytes
            assert len(fetch_bytes(cls_res["gradcam_overlay_url"])) > 1000
            assert len(fetch_bytes(cls_res["gradcam_heatmap_url"])) > 1000

            # Segment using SAME file_id
            code, seg_res = post_form(f"{BASE_URL}/segment", {"file_id": fid, "method": "otsu"})
            assert code == 200 and seg_res["file_id"] == fid
            assert seg_res["contours_kept"] >= 1
            assert len(fetch_bytes(seg_res["bone_mask_url"])) > 500
            assert len(fetch_bytes(seg_res["segmented_image_url"])) > 500
            assert len(fetch_bytes(seg_res["transparent_image_url"])) > 500
            assert len(fetch_bytes(seg_res["contour_overlay_url"])) > 500

            # Manual annotation using SAME file_id
            code, ann_res = post_form(
                f"{BASE_URL}/annotations",
                {
                    "file_id": fid,
                    "x": 120,
                    "y": 140,
                    "width": 55,
                    "height": 60,
                    "label": "suspected_region",
                    "note": "E2E manual verification",
                },
            )
            assert code == 200 and ann_res["file_id"] == fid
            assert len(fetch_bytes(ann_res["preview_url"])) > 1000

            # Reconstruct using SAME file_id (auto-reuses bone_mask.png + manual_annotation.json)
            code, rec_res = post_form(
                f"{BASE_URL}/reconstruct",
                {
                    "file_id": fid,
                    "depth_scale": 0.10,
                    "max_grid_size": 140,
                    "smooth_iterations": 3,
                    "export_format": "glb",
                    "use_manual_annotation": "true",
                    "simulate_deformation": "false",
                },
            )
            assert code == 200 and rec_res["file_id"] == fid
            assert rec_res["highlight_info"]["highlighted"] is True
            assert rec_res["highlight_info"]["highlighted_vertex_count"] > 0
            assert rec_res["highlight_info"]["simulated_deformation_applied"] is False

            glb_bytes = fetch_bytes(rec_res["glb_url"])
            obj_bytes = fetch_bytes(rec_res["obj_url"])
            depth_bytes = fetch_bytes(rec_res["depth_map_url"])
            assert len(glb_bytes) > 1000 and len(obj_bytes) > 1000 and len(depth_bytes) > 1000

            # Validate downloaded GLB & OBJ via Trimesh
            tmp_glb = BACKEND_DIR / "outputs" / fid / "_verify.glb"
            tmp_obj = BACKEND_DIR / "outputs" / fid / "_verify.obj"
            tmp_glb.write_bytes(glb_bytes)
            tmp_obj.write_bytes(obj_bytes)
            mesh_glb = trimesh.load(str(tmp_glb), force="mesh")
            mesh_obj = trimesh.load(str(tmp_obj), force="mesh")
            assert len(mesh_glb.vertices) > 0 and len(mesh_glb.faces) > 0
            assert len(mesh_obj.vertices) > 0 and len(mesh_obj.faces) > 0

            print(
                f"{idx}. OK full pipeline [{variant}, file_id={fid}] -> "
                f"class={cls_res['classification']} ({cls_res['abnormality_score']}), "
                f"contours={seg_res['contours_kept']}, "
                f"mesh={len(mesh_glb.vertices)}v/{len(mesh_glb.faces)}f, "
                f"highlighted={rec_res['highlight_info']['highlighted_vertex_count']} verts"
            )

        print("\nAll Phase 7 end-to-end integration tests passed successfully.")
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        for fid in created_ids:
            for p in (BACKEND_DIR / "uploads").glob(f"{fid}_original.*"):
                p.unlink(missing_ok=True)
            out_dir = BACKEND_DIR / "outputs" / fid
            if out_dir.exists():
                shutil.rmtree(out_dir)


if __name__ == "__main__":
    run_e2e()
