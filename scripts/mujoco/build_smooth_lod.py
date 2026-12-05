#!/usr/bin/env python3
"""Build seamless QEM normal-aware smooth LOD STL meshes for the Unitree G1 29-DoF model.

Why this exists:
- Official ``descriptions/robots/g1/meshes/`` contains 393,270 triangles across the 35 links
  (the two rubber hands alone are 89,600 triangles!). Rendered across multiple OpenGL passes
  (reflection + shadow + main), this causes low FPS on integrated/mid-range GPUs.
- Naive voxel clustering merges thin double-walled CAD shells (e.g. torso armor) and shifts
  curved vertices inward, causing crinkled armor and logo z-fighting.
- This script uses Lindstrom Quadric Error Metric (QEM) vertex placement with normal-sign
  wall splitting (preserving inner/outer shell separation and sharp bevels) while keeping
  tiny high-detail hero assets (``head_link.STL`` and ``logo_link.STL``) 100% original.
- Result: ``393,270 -> ~76,000`` triangles (**5.2x lighter**), visually indistinguishable
  even at close-up inspection, generated in ~2.5 seconds with pure NumPy.

Usage:
    D:\\pyenv\\myenv\\python.exe scripts\\mujoco\\build_smooth_lod.py
"""

from __future__ import annotations

import argparse
import shutil
import struct
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_G1_XML = _REPO_ROOT / "descriptions/robots/g1/g1_29dof_rev_1_0.xml"

# Visual-priority triangle budgets:
# - Hero close-up head & chest logo stay 100% original (zero visor pinholes / crisp UNITREE text).
# - Torso armor gets generous QEM budget (zero ripples, flush with logo).
# - Dense matte rubber hands, dark pelvis, and limbs are smoothly decimated 8x-19x.
HERO_ORIGINAL_FILES: set[str] = {
    "head_link.STL",
    "logo_link.STL",
}

DEFAULT_BUDGETS: dict[str, int] = {
    "torso_link_rev_1_0.STL": 10000,
    "left_rubber_hand.STL": 2200,
    "right_rubber_hand.STL": 2200,
    "pelvis_contour_link.STL": 2200,
    "pelvis.STL": 1200,
    "left_knee_link.STL": 2400,
    "right_knee_link.STL": 2400,
    "left_ankle_roll_link.STL": 2000,
    "right_ankle_roll_link.STL": 2000,
    "waist_yaw_link_rev_1_0.STL": 1000,
}
DEFAULT_OTHER_BUDGET = 1250


def read_binary_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    n_tri = struct.unpack("<I", data[80:84])[0]
    dt = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tri)
    return arr["v"].astype(np.float64)


def write_binary_stl(path: Path, tris: np.ndarray) -> None:
    n_tri = int(tris.shape[0])
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-12))

    dt = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    out = np.zeros(n_tri, dtype=dt)
    out["normal"] = normals.astype(np.float32)
    out["v"] = tris.astype(np.float32)
    header = b"Unitree G1 QEM normal-aware smooth LOD" + b"\x00" * (80 - 38)
    with path.open("wb") as f:
        f.write(header[:80])
        f.write(struct.pack("<I", n_tri))
        f.write(out.tobytes())


def decimate_qem_normal_aware(tris: np.ndarray, target_faces: int) -> np.ndarray:
    """Lindstrom QEM vertex placement + normal-split voxel clustering."""
    n0 = len(tris)
    if n0 <= target_faces:
        return tris

    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    raw_n = np.cross(e1, e2)
    area2 = np.linalg.norm(raw_n, axis=1)
    fn = np.divide(raw_n, np.maximum(area2[:, None], 1e-12))
    w_face = np.maximum(area2, 1e-12)
    corner_n = np.repeat(fn, 3, axis=0)
    corner_w = np.repeat(w_face, 3, axis=0)

    pts = tris.reshape(-1, 3)
    pmin = pts.min(axis=0)
    diag = float(np.linalg.norm(np.maximum(pts.max(axis=0) - pmin, 1e-4)))

    ndp = np.sum(corner_n * pts, axis=1)
    wn = corner_w[:, None] * corner_n
    q00 = wn[:, 0] * corner_n[:, 0]
    q01 = wn[:, 0] * corner_n[:, 1]
    q02 = wn[:, 0] * corner_n[:, 2]
    q11 = wn[:, 1] * corner_n[:, 1]
    q12 = wn[:, 1] * corner_n[:, 2]
    q22 = wn[:, 2] * corner_n[:, 2]
    b0 = wn[:, 0] * ndp
    b1 = wn[:, 1] * ndp
    b2 = wn[:, 2] * ndp

    lo, hi = diag / 320.0, diag / 14.0
    best_cand = tris
    best_err = abs(n0 - target_faces)

    for _ in range(10):
        mid = 0.5 * (lo + hi)
        q = np.floor((pts - pmin) / mid).astype(np.int64)
        qx = q[:, 0] - q[:, 0].min()
        qy = q[:, 1] - q[:, 1].min()
        qz = q[:, 2] - q[:, 2].min()
        sy = int(qy.max()) + 2
        sz = int(qz.max()) + 2
        base_keys = (qx * sy + qy) * sz + qz

        # Split opposite-facing walls (dot < 0) inside each voxel so thin CAD shells never collapse
        _, first_idx, inv_b = np.unique(base_keys, return_index=True, return_inverse=True)
        ref_n = corner_n[first_idx][inv_b]
        side_bit = (np.sum(corner_n * ref_n, axis=1) < 0.0).astype(np.int64)
        keys = base_keys * 2 + side_bit

        uniq, inv = np.unique(keys, return_inverse=True)
        tri_idx = inv.reshape(-1, 3)
        keep = (
            (tri_idx[:, 0] != tri_idx[:, 1])
            & (tri_idx[:, 1] != tri_idx[:, 2])
            & (tri_idx[:, 0] != tri_idx[:, 2])
        )
        tri_kept = tri_idx[keep]
        n_kept = len(tri_kept)

        if abs(n_kept - target_faces) < best_err:
            best_err = abs(n_kept - target_faces)
            V = len(uniq)
            w_sum = np.maximum(np.bincount(inv, weights=corner_w, minlength=V), 1e-15)
            cx = np.bincount(inv, weights=corner_w * pts[:, 0], minlength=V) / w_sum
            cy = np.bincount(inv, weights=corner_w * pts[:, 1], minlength=V) / w_sum
            cz = np.bincount(inv, weights=corner_w * pts[:, 2], minlength=V) / w_sum
            cent = np.stack([cx, cy, cz], axis=1)

            a00 = np.bincount(inv, weights=q00, minlength=V)
            a01 = np.bincount(inv, weights=q01, minlength=V)
            a02 = np.bincount(inv, weights=q02, minlength=V)
            a11 = np.bincount(inv, weights=q11, minlength=V)
            a12 = np.bincount(inv, weights=q12, minlength=V)
            a22 = np.bincount(inv, weights=q22, minlength=V)
            rhs0 = np.bincount(inv, weights=b0, minlength=V)
            rhs1 = np.bincount(inv, weights=b1, minlength=V)
            rhs2 = np.bincount(inv, weights=b2, minlength=V)

            lam = 0.04 * np.maximum((a00 + a11 + a22) / 3.0, 1e-15)
            A = np.empty((V, 3, 3), dtype=np.float64)
            A[:, 0, 0] = a00 + lam
            A[:, 0, 1] = a01
            A[:, 0, 2] = a02
            A[:, 1, 0] = a01
            A[:, 1, 1] = a11 + lam
            A[:, 1, 2] = a12
            A[:, 2, 0] = a02
            A[:, 2, 1] = a12
            A[:, 2, 2] = a22 + lam
            rhs = np.stack([rhs0 + lam * cx, rhs1 + lam * cy, rhs2 + lam * cz], axis=1)
            verts = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]

            disp = verts - cent
            dnorm = np.linalg.norm(disp, axis=1, keepdims=True)
            scale = np.minimum(1.0, (0.65 * mid) / np.maximum(dnorm, 1e-12))
            verts = cent + disp * scale
            best_cand = verts[tri_kept]

        if n_kept > target_faces:
            lo = mid
        else:
            hi = mid

    a2 = np.linalg.norm(
        np.cross(best_cand[:, 1] - best_cand[:, 0], best_cand[:, 2] - best_cand[:, 0]), axis=1
    )
    return best_cand[a2 > 1e-10]


def build_smooth_lod_meshes(g1_xml: Path = DEFAULT_G1_XML) -> tuple[int, int, Path]:
    src_dir = g1_xml.parent / "meshes"
    dst_dir = g1_xml.parent / "meshes_smooth_lod"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Official G1 meshes folder not found: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(str(g1_xml))
    used_stls = sorted({el.attrib["file"] for el in tree.getroot().findall("./asset/mesh")})

    tot_in = 0
    tot_out = 0
    for fname in used_stls:
        src = src_dir / fname
        dst = dst_dir / fname
        tris = read_binary_stl(src)
        tot_in += len(tris)
        if fname in HERO_ORIGINAL_FILES:
            shutil.copy2(src, dst)
            tot_out += len(tris)
        else:
            budget = DEFAULT_BUDGETS.get(fname, DEFAULT_OTHER_BUDGET)
            dec = decimate_qem_normal_aware(tris, target_faces=budget)
            write_binary_stl(dst, dec)
            tot_out += len(dec)
    return tot_in, tot_out, dst_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate QEM normal-aware smooth LOD STL meshes for Unitree G1.")
    parser.add_argument("--g1-xml", type=Path, default=DEFAULT_G1_XML, help="Path to g1_29dof_rev_1_0.xml")
    args = parser.parse_args()

    t0 = time.perf_counter()
    tot_in, tot_out, dst_dir = build_smooth_lod_meshes(args.g1_xml)
    print(
        f"[SmoothLOD] Built {dst_dir} in {time.perf_counter() - t0:.2f}s: "
        f"{tot_in:,} -> {tot_out:,} triangles ({tot_in / max(1, tot_out):.2f}x lighter)."
    )


if __name__ == "__main__":
    main()
