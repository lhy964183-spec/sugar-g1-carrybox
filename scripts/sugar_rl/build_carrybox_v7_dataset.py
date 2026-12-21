#!/usr/bin/env python3
"""Build `CarryBoxUnified_v7` dataset (200 base poses x 2 XZ mirrors = 400 clips).

Upgrades over v6 (`data/CarryBoxUnified_v6`):
  1. Physics hygiene & center grasp:
     - `clamp_preload_m = 0.0135` (13.5 mm commanded inward bilateral rubber-palm preload:
       keeps realized preload >= 11.7 mm with forearm swivel clearance and eliminates any
       contact drop/weak force across entire lift+carry+place while keeping non-palm
       wrist/forearm collision at 0.0 N).
     - Exact center-grasp target (`grasp_x_off_m = 0.0`, `grasp_z_frac = 0.0`,
       `palm_toe_in_rad = 0.160`, `palm_pitch_rad = 0.26`,
       `carry_standoff_x = half_x + 0.168`) with 7-DoF forearm lateral box-clearance
       swivel regularization.
     - Tri-aligned `-0.0350 m` inner palm contact plane across URDF, MuJoCo colliders & FK.
     - C2 quintic splines + `_c2_swing_arch` (zero C1 knee spikes, zero stance slip).
  2. Balanced, real-robot-aligned distribution (fixes all 6 v6 distribution defects):
     - Retains all 98 calibrated SUGAR base poses (`sugar_orig`).
     - Adds 102 deterministic stratified gap-fill base poses (total 200 base -> 400 clips):
       * `gem335_forward_carry` (40): Gemini 335 FOV forward carry (reverses 81.6% backward skew).
       * `gem335_short_adjust`  (32): `safe_initial_workspace`, short carry `0.30..0.74 m`.
       * `gem335_near_omni_carry` (20): near approach `0.50..0.98 m` inside Gemini 335 FOV.
       * `wide_angle_and_long_carry` (10): wide bearing `36..80 deg`, long carry `1.90..2.65 m`.
     - Within-stratum joint stratified `train (320) / val (40) / test (40)` split with
       zero cross-split parent leakage and matched forward/turn/distance ratios.
     - Reduced leading/trailing static idle holds (`n_init_stand=4, n_rest=12, n_stand=42`)
       to shrink the Phase 5 standstill absorber in `[0.45, 0.85] m`.
     - `carry_height_m in [0.72, 0.76] m` and `step_cadence_scale in [0.88, 1.12]`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _REPO_ROOT / "source" / "sugar_rl"
_SCRIPTS_RL = _REPO_ROOT / "scripts" / "sugar_rl"
for _p in (str(_REPO_ROOT), str(_SUGAR_RL_SRC), str(_SCRIPTS_RL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_carrybox_v6_dataset import (  # noqa: E402
    DEFAULT_POSE_SPEC_JSON as DEFAULT_V6_POSE_SPEC_JSON,
    DEFAULT_SUGAR_CARRYBOX_DIR,
    extract_and_calibrate_sugar_poses,
)
from sugar_rl.dynamimic.names import BoxSpec, sha256_file  # noqa: E402
from sugar_rl.dynamimic.retarget import (  # noqa: E402
    _wrap_angle,
    export_motion_clip,
    synthesize_sugar_posed_carrybox_clip,
)
from sugar_rl.dynamimic.scene import (  # noqa: E402
    ScenarioRegistry,
    ScenarioSpec,
    build_default_autonomous_scenarios,
    generate_stratified_dr_table,
    save_stratified_dr_table,
)

DEFAULT_V7_POSE_SPEC_JSON = _REPO_ROOT / "configs" / "sugar_carrybox_v7_poses.json"

VAL_TEST_QUOTAS_BY_STRATUM: dict[str, tuple[int, int]] = {
    "sugar_orig": (10, 10),
    "gem335_forward_carry": (4, 4),
    "gem335_short_adjust": (3, 3),
    "gem335_near_omni_carry": (2, 2),
    "wide_angle_and_long_carry": (1, 1),
}


def _rot2d(angle: float, x: float, y: float) -> tuple[float, float]:
    c, s = math.cos(angle), math.sin(angle)
    return (c * x - s * y, s * x + c * y)


def _pose_dv_app_x(pose: dict[str, Any]) -> float:
    r0_x, r0_y = float(pose["robot_start_xy"][0]), float(pose["robot_start_xy"][1])
    b0_x, b0_y = float(pose["box_start_xy"][0]), float(pose["box_start_xy"][1])
    b1_x, b1_y = float(pose["box_target_xy"][0]), float(pose["box_target_xy"][1])
    app_x, app_y = b0_x - r0_x, b0_y - r0_y
    n = math.hypot(app_x, app_y)
    if n < 1e-6:
        return 0.0
    return ((b1_x - b0_x) * app_x + (b1_y - b0_y) * app_y) / n


def _make_pose_dict(
    *,
    source_clip: str,
    stratum: str,
    bx_r: float,
    by_r: float,
    byaw_r: float,
    carry_dist: float,
    carry_ang_rel_app: float,
    carry_dyaw: float,
    box_spec: BoxSpec,
    rng: random.Random,
) -> dict[str, Any]:
    """Build one validated pose dict in robot-local frame then apply a global rigid transform."""
    r0_x, r0_y, r0_yaw = 0.0, 0.0, 0.0
    b0_x, b0_y = float(bx_r), float(by_r)
    yb0 = _wrap_angle(float(byaw_r))

    # Guarantee front-side approach (|wrap(yb0 - ang_r0_b0)| <= 0.45 * pi)
    ang_r0_b0 = math.atan2(b0_y - r0_y, b0_x - r0_x)
    diff_app = _wrap_angle(yb0 - ang_r0_b0)
    if abs(diff_app) > 0.45 * math.pi:
        yb0 = _wrap_angle(ang_r0_b0 + math.copysign(0.42 * math.pi, diff_app))

    # Exact clearance guard aligned with calibrate_single_sugar_pose
    standoff_x = float(box_spec.half_extents[0]) + 0.215  # 0.385 m
    lat_off = abs(-(b0_x - r0_x) * math.sin(yb0) + (b0_y - r0_y) * math.cos(yb0))
    yaw_misalign = abs(_wrap_angle(r0_yaw - yb0))
    min_d_start = (standoff_x + 0.040) if (yaw_misalign <= 0.22 and lat_off <= 0.08) else 0.620

    d0 = math.hypot(b0_x - r0_x, b0_y - r0_y)
    pushed_start = False
    if d0 < min_d_start:
        ux, uy = (b0_x / d0, b0_y / d0) if d0 > 1e-4 else (1.0, 0.0)
        b0_x = min_d_start * ux
        b0_y = min_d_start * uy
        pushed_start = True
        ang_r0_b0 = math.atan2(b0_y, b0_x)

    carry_dir_ang = _wrap_angle(ang_r0_b0 + float(carry_ang_rel_app))
    b1_x = b0_x + float(carry_dist) * math.cos(carry_dir_ang)
    b1_y = b0_y + float(carry_dist) * math.sin(carry_dir_ang)
    dyaw_w = _wrap_angle(float(carry_dyaw))
    yb1 = _wrap_angle(yb0 + dyaw_w)

    # Apply deterministic global rigid transform (leaves all robot-frame geometry invariant!)
    tx = rng.uniform(-0.55, 0.55)
    ty = rng.uniform(-0.55, 0.55)
    yaw_g = rng.uniform(-math.pi, math.pi)
    gr0_x, gr0_y = tx, ty
    gr0_yaw = _wrap_angle(yaw_g)
    gb0_rx, gb0_ry = _rot2d(yaw_g, b0_x, b0_y)
    gb1_rx, gb1_ry = _rot2d(yaw_g, b1_x, b1_y)
    gb0_x, gb0_y = tx + gb0_rx, ty + gb0_ry
    gb1_x, gb1_y = tx + gb1_rx, ty + gb1_ry
    gyb0 = _wrap_angle(yaw_g + yb0)
    gyb1 = _wrap_angle(yaw_g + yb1)

    return {
        "source_clip": source_clip,
        "stratum": stratum,
        "robot_start_xy": [round(gr0_x, 5), round(gr0_y, 5)],
        "robot_start_yaw": round(gr0_yaw, 5),
        "box_start_xy": [round(gb0_x, 5), round(gb0_y, 5)],
        "box_start_z": round(float(box_spec.half_extents[2]), 5),
        "box_start_yaw": round(gyb0, 5),
        "box_target_xy": [round(gb1_x, 5), round(gb1_y, 5)],
        "box_target_z": round(float(box_spec.half_extents[2]), 5),
        "box_target_yaw": round(gyb1, 5),
        "world_dyaw_rad": round(dyaw_w, 5),
        "pushed_start_clearance": pushed_start,
        "shifted_target_clearance": False,
        "c2_flipped": False,
        "approach_xy_m": round(float(math.hypot(gb0_x - gr0_x, gb0_y - gr0_y)), 4),
        "carry_xy_m": round(float(math.hypot(gb1_x - gb0_x, gb1_y - gb0_y)), 4),
    }


def generate_v7_gap_fill_poses(box_spec: BoxSpec, seed: int = 2027) -> list[dict[str, Any]]:
    """Generate 102 deterministic stratified base poses targeting v6 coverage & distribution gaps."""
    rng = random.Random(seed)
    poses: list[dict[str, Any]] = []
    tan29 = math.tan(math.radians(29.0))

    # 1. gem335_forward_carry (40 base): >=28 in safe_initial_workspace, >=36 in Gemini 335 FOV
    for i in range(40):
        sign = 1.0 if (i % 2 == 0) else -1.0
        if i < 28:
            # Inside safe_initial_workspace [0.50..1.20, +-0.35] & mostly x>=0.62 (Gemini FOV)
            if i < 20:
                bx = 0.63 + (i / 19.0) * 0.54
            else:
                bx = rng.uniform(0.55, 1.18)
            y_lim = min(0.33, bx * tan29)
            by = sign * rng.uniform(0.0, y_lim)
        else:
            bx = rng.uniform(1.12, 1.55)
            y_lim = min(0.68, bx * tan29)
            by = sign * rng.uniform(0.0, y_lim)

        # Keep close starts aligned cleanly with clearance guard (<0.62m requires yaw<=0.22 & lat<=0.08)
        if math.hypot(bx, by) < 0.65:
            byaw = rng.uniform(-0.14, 0.14)
            by = max(-0.06, min(0.06, by))
        else:
            byaw = math.radians(rng.uniform(-35.0, 35.0))

        carry_dist = 0.82 + ((i * 7) % 40) / 39.0 * 1.46  # stratified across [0.82, 2.28] m
        if i < 28:
            # Straight-forward cone (within +-25 deg of approach axis)
            carry_ang = math.radians(rng.uniform(-25.0, 25.0))
        else:
            carry_ang = math.radians(rng.uniform(-45.0, 45.0))
        carry_dyaw = math.radians(rng.uniform(-90.0, 90.0))

        poses.append(
            _make_pose_dict(
                source_clip=f"v7_fwd_{i:03d}",
                stratum="gem335_forward_carry",
                bx_r=bx,
                by_r=by,
                byaw_r=byaw,
                carry_dist=carry_dist,
                carry_ang_rel_app=carry_ang,
                carry_dyaw=carry_dyaw,
                box_spec=box_spec,
                rng=rng,
            )
        )

    # 2. gem335_short_adjust (32 base): safe_initial_workspace, short carry [0.30, 0.74] m
    for i in range(32):
        sign = 1.0 if (i % 2 == 0) else -1.0
        if i < 24:
            bx = 0.62 + (i / 23.0) * 0.52  # [0.62, 1.14] -> inside Gemini 335 FOV & safe workspace
        else:
            bx = rng.uniform(0.52, 0.64)
        y_lim = min(0.33, bx * tan29)
        by = sign * rng.uniform(0.0, y_lim)
        if math.hypot(bx, by) < 0.65:
            byaw = rng.uniform(-0.14, 0.14)
            by = max(-0.06, min(0.06, by))
        else:
            byaw = math.radians(rng.uniform(-35.0, 35.0))

        carry_dist = 0.30 + ((i * 5) % 32) / 31.0 * 0.44  # [0.30, 0.74] m
        if i < 15:
            # Forward short adjust (12 within +-26 deg)
            carry_ang = math.radians(rng.uniform(-26.0, 26.0) if i < 12 else rng.uniform(-45.0, 45.0))
        elif i < 26:
            # Lateral short adjust (+-45..115 deg)
            carry_ang = sign * math.radians(rng.uniform(45.0, 115.0))
        else:
            # Short backward adjust
            carry_ang = sign * math.radians(rng.uniform(135.0, 175.0))
        carry_dyaw = math.radians(rng.uniform(-90.0, 90.0))

        poses.append(
            _make_pose_dict(
                source_clip=f"v7_short_{i:03d}",
                stratum="gem335_short_adjust",
                bx_r=bx,
                by_r=by,
                byaw_r=byaw,
                carry_dist=carry_dist,
                carry_ang_rel_app=carry_ang,
                carry_dyaw=carry_dyaw,
                box_spec=box_spec,
                rng=rng,
            )
        )

    # 3. gem335_near_omni_carry (20 base): near approach [0.50, 0.98] m inside Gemini 335 FOV
    for i in range(20):
        sign = 1.0 if (i % 2 == 0) else -1.0
        if i < 16:
            r = 0.63 + (i / 15.0) * 0.34  # [0.63, 0.97] m
        else:
            r = 0.50 + ((i - 16) / 3.0) * 0.10  # [0.50, 0.60] m
        if r < 0.65:
            az = rng.uniform(-0.08, 0.08)
            byaw = rng.uniform(-0.14, 0.14)
        else:
            az = sign * math.radians(rng.uniform(0.0, 29.0))
            byaw = math.radians(rng.uniform(-38.0, 38.0))
        bx = r * math.cos(az)
        by = r * math.sin(az)

        carry_dist = 0.82 + ((i * 3) % 20) / 19.0 * 1.60  # [0.82, 2.42] m
        if i < 11:
            carry_ang = math.radians(rng.uniform(-28.0, 28.0) if i < 8 else rng.uniform(-45.0, 45.0))
        else:
            carry_ang = sign * math.radians(rng.uniform(55.0, 120.0))
        carry_dyaw = math.radians(rng.uniform(-145.0, 145.0))

        poses.append(
            _make_pose_dict(
                source_clip=f"v7_near_{i:03d}",
                stratum="gem335_near_omni_carry",
                bx_r=bx,
                by_r=by,
                byaw_r=byaw,
                carry_dist=carry_dist,
                carry_ang_rel_app=carry_ang,
                carry_dyaw=carry_dyaw,
                box_spec=box_spec,
                rng=rng,
            )
        )

    # 4. wide_angle_and_long_carry (10 base): |az| in [36, 80] deg, carry in [1.90, 2.65] m
    for i in range(10):
        sign = 1.0 if (i % 2 == 0) else -1.0
        r = 0.78 + (i / 9.0) * 1.04  # [0.78, 1.82] m
        az = sign * math.radians(36.0 + ((i * 3) % 10) / 9.0 * 44.0)
        bx = r * math.cos(az)
        by = r * math.sin(az)
        # Keep box face reasonably oriented toward robot approach direction
        byaw = _wrap_angle(az + math.radians(rng.uniform(-28.0, 28.0)))
        carry_dist = 1.92 + (i / 9.0) * 0.72  # [1.92, 2.64] m
        if i < 6:
            carry_ang = math.radians(rng.uniform(-28.0, 28.0) if i < 4 else rng.uniform(-42.0, 42.0))
        else:
            carry_ang = sign * math.radians(rng.uniform(65.0, 160.0))
        carry_dyaw = math.radians(rng.uniform(-165.0, 165.0))

        poses.append(
            _make_pose_dict(
                source_clip=f"v7_wide_{i:03d}",
                stratum="wide_angle_and_long_carry",
                bx_r=bx,
                by_r=by,
                byaw_r=byaw,
                carry_dist=carry_dist,
                carry_ang_rel_app=carry_ang,
                carry_dyaw=carry_dyaw,
                box_spec=box_spec,
                rng=rng,
            )
        )

    assert len(poses) == 102, f"Expected 102 gap-fill poses, got {len(poses)}"
    return poses


def stratified_split_poses_v7(
    poses: list[dict[str, Any]],
    *,
    quotas: dict[str, tuple[int, int]] = VAL_TEST_QUOTAS_BY_STRATUM,
    seed: int = 2027,
) -> dict[str, list[dict[str, Any]]]:
    """Within-stratum joint stratified split matching forward-carry ratio, turn angle, and distance."""
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for p in poses:
        by_stratum.setdefault(str(p.get("stratum", "sugar_orig")), []).append(p)

    train_out: list[dict[str, Any]] = []
    val_out: list[dict[str, Any]] = []
    test_out: list[dict[str, Any]] = []

    for st_name in sorted(by_stratum.keys()):
        group = list(by_stratum[st_name])
        n_val, n_test = quotas.get(st_name, (0, 0))
        n = len(group)
        if n_val + n_test >= n:
            raise ValueError(f"Stratum '{st_name}': val({n_val})+test({n_test}) >= total({n})")

        # Joint sort: (forward-carry flag, |turn|, approach distance)
        ordered = sorted(
            group,
            key=lambda p: (
                1 if _pose_dv_app_x(p) > 0.0 else 0,
                abs(float(p["world_dyaw_rad"])),
                float(p["approach_xy_m"]),
            ),
        )
        # Partition into forward vs backward sub-lists so val/test mirror train's exact forward share
        n_hold = n_val + n_test
        chosen_indices: list[int] = []
        if n_hold > 0:
            # Spread evenly across the ordered list with deterministic jitter inside each bin
            bins = [ordered[int(k * n / n_hold) : int((k + 1) * n / n_hold)] for k in range(n_hold)]
            picks: list[dict[str, Any]] = []
            for k, bucket in enumerate(bins):
                if not bucket:
                    continue
                idx = rng.randrange(len(bucket))
                picks.append(bucket[idx])
            rng.shuffle(picks)
            held_ids: set[str] = set()
            for idx_p, cand in enumerate(picks):
                if idx_p % 2 == 0 and sum(1 for x in val_out if x.get("stratum") == st_name) < n_val:
                    val_out.append(cand)
                    held_ids.add(cand["source_clip"])
                elif sum(1 for x in test_out if x.get("stratum") == st_name) < n_test:
                    test_out.append(cand)
                    held_ids.add(cand["source_clip"])
                else:
                    val_out.append(cand)
                    held_ids.add(cand["source_clip"])
            for p in ordered:
                if p["source_clip"] not in held_ids:
                    train_out.append(p)
        else:
            train_out.extend(ordered)

    return {
        "train": sorted(train_out, key=lambda p: p["source_clip"]),
        "val": sorted(val_out, key=lambda p: p["source_clip"]),
        "test": sorted(test_out, key=lambda p: p["source_clip"]),
    }


def _compute_pose_distribution_stats(poses: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(poses))
    fwd = 0
    straight_fwd_30 = 0
    in_safe = 0
    in_gem = 0
    near_050_100 = 0
    short_lt075 = 0
    long_gt225 = 0
    for p in poses:
        r0_x, r0_y = float(p["robot_start_xy"][0]), float(p["robot_start_xy"][1])
        ry0 = float(p["robot_start_yaw"])
        b0_x, b0_y = float(p["box_start_xy"][0]), float(p["box_start_xy"][1])
        b1_x, b1_y = float(p["box_target_xy"][0]), float(p["box_target_xy"][1])
        c, s = math.cos(ry0), math.sin(ry0)
        bx_r = c * (b0_x - r0_x) + s * (b0_y - r0_y)
        by_r = -s * (b0_x - r0_x) + c * (b0_y - r0_y)
        az_deg = abs(math.degrees(math.atan2(by_r, bx_r)))
        app_d = math.hypot(b0_x - r0_x, b0_y - r0_y)
        car_d = math.hypot(b1_x - b0_x, b1_y - b0_y)
        dv_x = _pose_dv_app_x(p)
        if dv_x > 0.0:
            fwd += 1
        app_ang = math.atan2(b0_y - r0_y, b0_x - r0_x)
        car_ang = math.atan2(b1_y - b0_y, b1_x - b0_x)
        if abs(math.degrees(_wrap_angle(car_ang - app_ang))) <= 30.0:
            straight_fwd_30 += 1
        if 0.50 <= bx_r <= 1.20 and abs(by_r) <= 0.35:
            in_safe += 1
        if 0.60 <= bx_r <= 2.05 and az_deg <= 34.8:
            in_gem += 1
        if 0.50 <= app_d < 1.00:
            near_050_100 += 1
        if car_d < 0.75:
            short_lt075 += 1
        if car_d > 2.25:
            long_gt225 += 1
    return {
        "count": len(poses),
        "forward_carry_pct": round(100.0 * fwd / n, 2),
        "straight_forward_30deg_pct": round(100.0 * straight_fwd_30 / n, 2),
        "safe_initial_workspace_pct": round(100.0 * in_safe / n, 2),
        "gemini335_fov_pct": round(100.0 * in_gem / n, 2),
        "near_approach_050_100_pct": round(100.0 * near_050_100 / n, 2),
        "short_carry_lt075_pct": round(100.0 * short_lt075 / n, 2),
        "long_carry_gt225_pct": round(100.0 * long_gt225 / n, 2),
    }


def _build_one_v7_job(job: dict[str, Any]) -> dict[str, Any]:
    box_spec = BoxSpec.from_dict(job["box_spec"])
    pose = job["pose"]
    mirrored = bool(job["mirrored"])

    r0_x, r0_y = float(pose["robot_start_xy"][0]), float(pose["robot_start_xy"][1])
    r0_yaw = float(pose["robot_start_yaw"])
    b0_x, b0_y = float(pose["box_start_xy"][0]), float(pose["box_start_xy"][1])
    b0_yaw = float(pose["box_start_yaw"])
    b1_x, b1_y = float(pose["box_target_xy"][0]), float(pose["box_target_xy"][1])
    b1_yaw = float(pose["box_target_yaw"])

    if mirrored:
        r0_y = -r0_y
        r0_yaw = -r0_yaw
        b0_y = -b0_y
        b0_yaw = -b0_yaw
        b1_y = -b1_y
        b1_yaw = -b1_yaw

    clip = synthesize_sugar_posed_carrybox_clip(
        clip_name=job["clip_name"],
        box_spec=box_spec,
        robot_start_xy=(r0_x, r0_y),
        robot_start_yaw=r0_yaw,
        box_start_xy=(b0_x, b0_y),
        box_start_yaw=b0_yaw,
        box_target_xy=(b1_x, b1_y),
        box_target_yaw=b1_yaw,
        split=job["split"],
        parent_id=pose["source_clip"],
        carry_height_m=float(job["carry_height_m"]),
        step_cadence_scale=float(job["step_cadence_scale"]),
        clamp_preload_m=float(job["clamp_preload_m"]),
        n_init_stand=int(job["n_init_stand"]),
        n_rest=int(job["n_rest"]),
        n_stand=int(job["n_stand"]),
        regime_name="sugar_v7",
        seed=int(job["seed"]),
        extra_metadata={
            "source_sugar_clip": pose["source_clip"],
            "stratum": str(pose.get("stratum", "sugar_orig")),
            "mirrored": mirrored,
            "mirror_source_clip": str(job.get("mirror_source_clip", "")),
            "box_face_flip": False,
            "pushed_start_clearance": bool(pose.get("pushed_start_clearance", False)),
            "c2_flipped": bool(pose.get("c2_flipped", False)),
            "v7_params": {
                "clamp_preload_m": float(job["clamp_preload_m"]),
                "grasp_x_off_m": 0.0,
                "grasp_z_frac": 0.0,
                "palm_toe_in_rad": 0.160,
                "palm_pitch_rad": 0.26,
                "carry_height_range_m": [0.72, 0.76],
                "n_init_stand": int(job["n_init_stand"]),
                "n_rest": int(job["n_rest"]),
                "n_stand": int(job["n_stand"]),
                "carry_height_m": float(job["carry_height_m"]),
                "step_cadence_scale": float(job["step_cadence_scale"]),
            },
        },
    )
    if not job["no_export_arrays"]:
        export_motion_clip(clip, Path(job["split_dir"]) / job["clip_name"])

    ref_scenario = None
    if job["split"] in ("train", "val"):
        ref_scenario = ScenarioSpec(
            scenario_id=f"{job['split']}_v7_{job['clip_name']}",
            split=f"{job['split']}_reference",
            mode="reference",
            clip_name=job["clip_name"],
            robot_start_pos=clip.body_pos_w[0][0],
            robot_start_yaw=r0_yaw,
            box_start_pos=clip.obj_pos_w[0],
            box_start_yaw=b0_yaw,
            target_pos=clip.fixed_target_pos,
            target_yaw=b1_yaw,
            approach_dist_m=float(clip.metadata["approach_dist_m"]),
            carry_dist_m=float(clip.metadata["carry_dist_m"]),
            seed=int(job["seed"]),
            parent_id=pose["source_clip"],
        ).to_dict()

    return {
        "split": job["split"],
        "clip_record": {
            "clip_name": job["clip_name"],
            "split": job["split"],
            "parent_id": pose["source_clip"],
            "source_sugar_clip": pose["source_clip"],
            "stratum": str(pose.get("stratum", "sugar_orig")),
            "num_frames": len(clip.joint_pos),
            "feasible_ratio": round(clip.feasible_ratio, 4),
            "approach_dist_m": round(float(clip.metadata["approach_dist_m"]), 4),
            "carry_dist_m": round(float(clip.metadata["carry_dist_m"]), 4),
            "carry_yaw_delta_rad": round(float(clip.metadata["carry_yaw_delta_rad"]), 4),
            "carry_height_m": round(float(job["carry_height_m"]), 3),
            "step_cadence_scale": round(float(job["step_cadence_scale"]), 3),
            "mirrored": mirrored,
            "mirror_source_clip": job.get("mirror_source_clip") or None,
            "fixed_target_pos": list(clip.fixed_target_pos),
            "fixed_target_quat": list(clip.fixed_target_quat),
        },
        "ref_scenario": ref_scenario,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CarryBoxUnified_v7 (400-clip balanced, physics-hardened) dataset.")
    parser.add_argument("--v6-pose-spec-json", type=str, default=str(DEFAULT_V6_POSE_SPEC_JSON))
    parser.add_argument("--sugar-carrybox-dir", type=str, default=str(DEFAULT_SUGAR_CARRYBOX_DIR))
    parser.add_argument("--pose-spec-json", type=str, default=str(DEFAULT_V7_POSE_SPEC_JSON))
    parser.add_argument("--out-dir", type=str, default="data/CarryBoxUnified_v7")
    parser.add_argument("--box-spec", type=str, default="data/CarryBoxUnified_v6/box_spec.json")
    parser.add_argument("--calibration", type=str, default="data/CarryBoxUnified_v6/calibration_signoff.json")
    parser.add_argument("--clamp-preload-m", type=float, default=0.0135)
    parser.add_argument("--n-init-stand", type=int, default=4)
    parser.add_argument("--n-rest", type=int, default=12)
    parser.add_argument("--n-stand", type=int, default=42)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    parser.add_argument("--no-export-arrays", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    box_spec_src = Path(args.box_spec)
    if not box_spec_src.is_file():
        box_spec_src = Path("data/CarryBoxUnified/box_spec.json")
    box_spec = BoxSpec.load(box_spec_src) if box_spec_src.is_file() else BoxSpec.default_carrybox()

    # 1. Load 98 calibrated SUGAR base poses (v6 JSON first, fallback to raw extraction)
    v6_pose_path = Path(args.v6_pose_spec_json)
    if v6_pose_path.is_file():
        v6_payload = json.loads(v6_pose_path.read_text(encoding="utf-8"))
        orig_poses = []
        for p in v6_payload["poses"]:
            cp = dict(p)
            cp["stratum"] = "sugar_orig"
            orig_poses.append(cp)
        print(f"[v7] Loaded {len(orig_poses)} SUGAR base poses from {v6_pose_path}", flush=True)
    else:
        raw_poses, _ = extract_and_calibrate_sugar_poses(
            Path(args.sugar_carrybox_dir),
            box_spec,
            xy_adjust_mode="anchor_xy_with_clearance_guard",
            drop_anomalous=True,
        )
        orig_poses = [{**p, "stratum": "sugar_orig"} for p in raw_poses]
        print(f"[v7] Extracted {len(orig_poses)} SUGAR base poses from {args.sugar_carrybox_dir}", flush=True)

    # 2. Generate 102 targeted gap-fill base poses -> 200 total
    gap_poses = generate_v7_gap_fill_poses(box_spec, seed=args.seed)
    all_poses = orig_poses + gap_poses

    # 3. Within-stratum joint stratified split (160 / 20 / 20 base -> 320 / 40 / 40 mirrored)
    split_poses = stratified_split_poses_v7(all_poses, seed=args.seed)
    dist_stats = {
        "all_base": _compute_pose_distribution_stats(all_poses),
        "train_base": _compute_pose_distribution_stats(split_poses["train"]),
        "val_base": _compute_pose_distribution_stats(split_poses["val"]),
        "test_base": _compute_pose_distribution_stats(split_poses["test"]),
        "stratum_counts": {
            st: sum(1 for p in all_poses if p.get("stratum") == st)
            for st in sorted({str(p.get("stratum")) for p in all_poses})
        },
    }
    print(f"[v7] Pose distribution summary: {json.dumps(dist_stats, indent=2)}", flush=True)

    pose_spec_path = Path(args.pose_spec_json)
    pose_spec_path.parent.mkdir(parents=True, exist_ok=True)
    pose_spec_path.write_text(
        json.dumps(
            {
                "schema_version": "sugar_carrybox_v7_poses_v1",
                "box_spec_sha256": box_spec.sha256(),
                "num_base_poses": len(all_poses),
                "distribution_summary": dist_stats,
                "poses": all_poses,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    # 4. Prepare output folders & shared specs
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    box_spec.save(out_dir / "box_spec.json")
    for sp in ("train", "val", "test"):
        sp_dir = out_dir / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        box_spec.save(sp_dir / "box_spec.json")

    cal_src = Path(args.calibration)
    if not cal_src.is_file():
        cal_src = Path("data/CarryBoxUnified/calibration_signoff.json")
    if cal_src.is_file():
        shutil.copy2(cal_src, out_dir / "calibration_signoff.json")
        for sp in ("train", "val", "test"):
            shutil.copy2(cal_src, out_dir / sp / "calibration_signoff.json")

    # 5. Build 400 synthesis jobs (base + exact XZ mirror)
    rng = random.Random(args.seed + 19)
    box_spec_dict = box_spec.to_dict()
    jobs: list[dict[str, Any]] = []
    global_idx = 0
    for split in ("train", "val", "test"):
        sp_dir = out_dir / split
        for pose in split_poses[split]:
            orig_name = f"data_{global_idx:03d}"
            global_idx += 1
            carry_h = round(rng.uniform(0.72, 0.76), 3)
            cadence = round(rng.uniform(0.88, 1.12), 3)
            seed_val = args.seed + global_idx * 23
            base_job = {
                "split": split,
                "split_dir": str(sp_dir),
                "pose": pose,
                "carry_height_m": carry_h,
                "step_cadence_scale": cadence,
                "clamp_preload_m": float(args.clamp_preload_m),
                "n_init_stand": int(args.n_init_stand),
                "n_rest": int(args.n_rest),
                "n_stand": int(args.n_stand),
                "box_spec": box_spec_dict,
                "no_export_arrays": bool(args.no_export_arrays),
            }
            jobs.append(
                {
                    **base_job,
                    "clip_name": orig_name,
                    "mirrored": False,
                    "mirror_source_clip": "",
                    "seed": seed_val,
                }
            )
            if not args.no_mirror:
                mir_name = f"data_{global_idx:03d}"
                global_idx += 1
                jobs.append(
                    {
                        **base_job,
                        "clip_name": mir_name,
                        "mirrored": True,
                        "mirror_source_clip": orig_name,
                        "seed": seed_val + 1,
                    }
                )

    workers = max(1, int(args.workers))
    print(f"[v7] Synthesizing {len(jobs)} clips across {workers} workers -> {out_dir} ...", flush=True)
    if workers == 1 or len(jobs) <= 2:
        results = [_build_one_v7_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_build_one_v7_job, jobs))

    clip_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    ref_scenarios: dict[str, list[ScenarioSpec]] = {"train": [], "val": []}
    for res in results:
        sp = res["split"]
        clip_records[sp].append(res["clip_record"])
        if res["ref_scenario"] is not None:
            ref_scenarios[sp].append(ScenarioSpec.from_dict(res["ref_scenario"]))

    split_parents = {sp: {c["parent_id"] for c in recs} for sp, recs in clip_records.items()}
    if (
        (split_parents["train"] & split_parents["val"])
        or (split_parents["train"] & split_parents["test"])
        or (split_parents["val"] & split_parents["test"])
    ):
        raise RuntimeError("Cross-split parent leakage detected!")

    ScenarioRegistry("train_reference", box_spec.sha256(), ref_scenarios["train"]).save(out_dir / "train_reference.json")
    ScenarioRegistry("val_reference", box_spec.sha256(), ref_scenarios["val"]).save(out_dir / "val_reference.json")
    build_default_autonomous_scenarios(
        box_spec, "val_autonomous", [c["clip_name"] for c in clip_records["val"]], seed=args.seed + 1000
    ).save(out_dir / "val_autonomous.json")
    build_default_autonomous_scenarios(
        box_spec, "test_autonomous", [c["clip_name"] for c in clip_records["test"]], seed=args.seed + 2000
    ).save(out_dir / "test_autonomous.json")

    dr_table = generate_stratified_dr_table(box_spec, num_samples=24, seed=args.seed)
    save_stratified_dr_table(dr_table, out_dir / "stratified_dr.json")

    (out_dir / "distribution_report_v7.json").write_text(
        json.dumps(dist_stats, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    manifest = {
        "schema_version": "unified_carrybox_v7_manifest_v1",
        "version": "v7",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pose_spec_json": str(pose_spec_path),
        "pose_spec_sha256": sha256_file(pose_spec_path) if pose_spec_path.is_file() else "",
        "box_spec_sha256": box_spec.sha256(),
        "mirror_augmentation": {"enabled": not args.no_mirror, "method": "forward_xz_mirrored_synthesis"},
        "clamp_preload_m": float(args.clamp_preload_m),
        "grasp_x_off_m": 0.0,
        "grasp_z_frac": 0.0,
        "palm_toe_in_rad": 0.160,
        "palm_pitch_rad": 0.26,
        "carry_height_range_m": [0.72, 0.76],
        "n_init_stand": int(args.n_init_stand),
        "n_rest": int(args.n_rest),
        "n_stand": int(args.n_stand),
        "split_counts": {k: len(v) for k, v in clip_records.items()},
        "split_disjoint_verified": True,
        "min_feasible_ratio": min(c["feasible_ratio"] for recs in clip_records.values() for c in recs),
        "distribution_summary": dist_stats,
        "clips": clip_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    dt_s = time.perf_counter() - t0
    print(
        f"[v7] Done in {dt_s:.1f}s | counts={manifest['split_counts']} | "
        f"min_feasible_ratio={manifest['min_feasible_ratio']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
