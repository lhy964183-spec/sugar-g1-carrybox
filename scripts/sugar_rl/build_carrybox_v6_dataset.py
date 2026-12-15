#!/usr/bin/env python3
"""Build `CarryBoxUnified_v6` from original SUGAR CarryBox start/target poses.

Workflow:
  1. Extract robot initial pose, bilateral palm-normal box grasp heading, world-frame
     carry delta rotation, and start/target positions from original SUGAR ``CarryBox``
     (or a frozen ``configs/sugar_carrybox_v6_poses.json`` when offline/remote).
  2. Filter vertically invalid/anomalous takes (e.g. elevated table or side-lying box)
     and apply box-size geometry calibration from SUGAR ``small_box``
     (~0.222 x 0.226 x 0.406 m) to ``CarryBoxUnified`` (0.340 x 0.300 x 0.280 m):
       - Vertical ground lock at ``z = box_spec.half_extents[2] = 0.1400 m``
       - Frame-0 toe clearance guard (Mode A pushes ``d0 < 0.425 m`` out to ``0.425 m``)
       - C2 180-deg approach clearance guard against hitting resting box corners.
  3. Deterministically stratify valid base clips into ``train / val / test`` BEFORE
     applying exact XZ-plane mirror forward synthesis (zero cross-split leakage).
  4. Synthesize 50 Hz 6-stage CarryBoxUnified motions with 4 mm inward palm preload,
     C2 splines, turn-in-place + adaptive Hermite steering, and exact zero-vel rest.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _REPO_ROOT / "source" / "sugar_rl"
if _SUGAR_RL_SRC.is_dir() and str(_SUGAR_RL_SRC) not in sys.path:
    sys.path.insert(0, str(_SUGAR_RL_SRC))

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

DEFAULT_SUGAR_CARRYBOX_DIR = Path(r"D:\ai_coding\robot\SUGAR\SUGAR-supermimic2\SUGAR-main\data\CarryBox")
DEFAULT_POSE_SPEC_JSON = _REPO_ROOT / "configs" / "sugar_carrybox_v6_poses.json"


def _quat_yaw(q: Any) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def calibrate_single_sugar_pose(
    *,
    source_clip: str,
    robot_start_xy: tuple[float, float],
    robot_start_yaw: float,
    box_start_pos_raw: tuple[float, float, float],
    box_target_pos_raw: tuple[float, float, float],
    box_start_yaw_from_hands: float,
    world_dyaw_rad: float,
    box_spec: BoxSpec,
    xy_adjust_mode: str = "anchor_xy_with_clearance_guard",
    drop_anomalous: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Apply box-size & orientation calibration to one extracted SUGAR CarryBox pose tuple."""
    b0_z = float(box_start_pos_raw[2])
    b1_z = float(box_target_pos_raw[2])
    is_anomalous = (b0_z < 0.12) or (b0_z > 0.25) or (b1_z < 0.12) or (b1_z > 0.25)
    anomaly_reason = ""
    if b1_z > 0.25:
        anomaly_reason = f"elevated_target_z:{b1_z:.3f}m"
    elif b0_z < 0.12 or b1_z < 0.12:
        anomaly_reason = f"side_lying_z:{b0_z:.3f}->{b1_z:.3f}m"
    elif b0_z > 0.25:
        anomaly_reason = f"elevated_start_z:{b0_z:.3f}m"

    r0_x, r0_y = float(robot_start_xy[0]), float(robot_start_xy[1])
    r0_yaw = _wrap_angle(float(robot_start_yaw))
    b0_raw_x, b0_raw_y = float(box_start_pos_raw[0]), float(box_start_pos_raw[1])
    b1_raw_x, b1_raw_y = float(box_target_pos_raw[0]), float(box_target_pos_raw[1])
    yb0 = _wrap_angle(float(box_start_yaw_from_hands))
    dyaw_w = _wrap_angle(float(world_dyaw_rad))
    yb1 = _wrap_angle(yb0 + dyaw_w)

    audit: dict[str, Any] = {
        "source_clip": source_clip,
        "anomalous": bool(is_anomalous),
        "anomaly_reason": anomaly_reason,
        "dropped": bool(drop_anomalous and is_anomalous),
        "raw_robot_start_xy": [r0_x, r0_y],
        "raw_robot_start_yaw": r0_yaw,
        "raw_box_start_pos": [b0_raw_x, b0_raw_y, b0_z],
        "raw_box_target_pos": [b1_raw_x, b1_raw_y, b1_z],
        "raw_approach_xy_m": float(math.hypot(b0_raw_x - r0_x, b0_raw_y - r0_y)),
        "raw_carry_xy_m": float(math.hypot(b1_raw_x - b0_raw_x, b1_raw_y - b0_raw_y)),
        "world_dyaw_rad": dyaw_w,
    }
    if drop_anomalous and is_anomalous:
        return None, audit

    # Mode B shifts start box along grasp forward axis by delta_hx = unified_hx - sugar_hx (~0.059 m)
    b0_x, b0_y = b0_raw_x, b0_raw_y
    b1_x, b1_y = b1_raw_x, b1_raw_y
    if xy_adjust_mode == "preserve_front_face_clearance":
        delta_hx = max(0.0, float(box_spec.half_extents[0]) - 0.111)
        b0_x += delta_hx * math.cos(yb0)
        b0_y += delta_hx * math.sin(yb0)

    # C2 180-deg symmetry clearance check on incoming approach direction
    c2_flipped = False
    ang_r0_b0 = math.atan2(b0_y - r0_y, b0_x - r0_x)
    if abs(_wrap_angle(yb0 - ang_r0_b0)) > 0.52 * math.pi:
        yb0 = _wrap_angle(yb0 + math.pi)
        yb1 = _wrap_angle(yb1 + math.pi)
        c2_flipped = True

    standoff_x = float(box_spec.half_extents[0]) + 0.215  # 0.385 m
    lat_off = abs(-(b0_x - r0_x) * math.sin(yb0) + (b0_y - r0_y) * math.cos(yb0))
    yaw_misalign = abs(_wrap_angle(r0_yaw - yb0))
    if yaw_misalign <= 0.22 and lat_off <= 0.08:
        min_d_start = standoff_x + 0.040                  # 0.425 m for already-aligned close starts
    else:
        min_d_start = 0.620                               # 0.620 m corner-safe staging distance for off-axis starts

    d0 = math.hypot(b0_x - r0_x, b0_y - r0_y)
    pushed_start = False
    shifted_target = False
    if d0 < min_d_start:
        if d0 > 1e-4:
            ux, uy = (b0_x - r0_x) / d0, (b0_y - r0_y) / d0
        else:
            ux, uy = math.cos(r0_yaw), math.sin(r0_yaw)
        new_b0_x = r0_x + min_d_start * ux
        new_b0_y = r0_y + min_d_start * uy
        sx, sy = new_b0_x - b0_x, new_b0_y - b0_y
        b0_x, b0_y = new_b0_x, new_b0_y
        pushed_start = True
        if math.hypot(b1_x - b0_x, b1_y - b0_y) < 0.50:
            b1_x += sx
            b1_y += sy
            shifted_target = True

    pose = {
        "source_clip": source_clip,
        "robot_start_xy": [round(r0_x, 5), round(r0_y, 5)],
        "robot_start_yaw": round(r0_yaw, 5),
        "box_start_xy": [round(b0_x, 5), round(b0_y, 5)],
        "box_start_z": round(float(box_spec.half_extents[2]), 5),
        "box_start_yaw": round(yb0, 5),
        "box_target_xy": [round(b1_x, 5), round(b1_y, 5)],
        "box_target_z": round(float(box_spec.half_extents[2]), 5),
        "box_target_yaw": round(yb1, 5),
        "world_dyaw_rad": round(dyaw_w, 5),
        "pushed_start_clearance": pushed_start,
        "shifted_target_clearance": shifted_target,
        "c2_flipped": c2_flipped,
        "approach_xy_m": round(float(math.hypot(b0_x - r0_x, b0_y - r0_y)), 4),
        "carry_xy_m": round(float(math.hypot(b1_x - b0_x, b1_y - b0_y)), 4),
    }
    audit.update(
        {
            "calibrated_box_start_xy": pose["box_start_xy"],
            "calibrated_box_target_xy": pose["box_target_xy"],
            "calibrated_box_start_yaw": pose["box_start_yaw"],
            "calibrated_box_target_yaw": pose["box_target_yaw"],
            "pushed_start_clearance": pushed_start,
            "shifted_target_clearance": shifted_target,
            "c2_flipped": c2_flipped,
        }
    )
    return pose, audit


def extract_and_calibrate_sugar_poses(
    sugar_dir: Path,
    box_spec: BoxSpec,
    *,
    xy_adjust_mode: str = "anchor_xy_with_clearance_guard",
    drop_anomalous: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract and calibrate poses across all clips in original SUGAR ``data/CarryBox``."""
    import numpy as np

    clip_dirs = sorted(p for p in sugar_dir.glob("data_*") if p.is_dir())
    if not clip_dirs:
        raise FileNotFoundError(f"No data_* clip directories found in {sugar_dir}")

    poses: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    for cdir in clip_dirs:
        with np.load(cdir / "robot_50hz.npz", allow_pickle=True) as rob:
            bp = np.asarray(rob["body_pos_w"], dtype=np.float64)
            bq = np.asarray(rob["body_quat_w"], dtype=np.float64)
        with (cdir / "obj_motion_global_50hz.pkl").open("rb") as f:
            obj = pickle.load(f)
        cl = np.load(cdir / "contact_labels_50hz.npy")

        ot = np.asarray(obj["obj_trans"], dtype=np.float64)
        orot = np.asarray(obj["obj_rot"], dtype=np.float64)
        T_valid = min(len(bp), len(ot), len(cl))
        c_idx = np.where(cl[:T_valid])[0]
        if len(c_idx) == 0:
            audits.append({"source_clip": cdir.name, "anomalous": True, "anomaly_reason": "no_contact", "dropped": True})
            continue
        cf = int(c_idx[0])
        clast = int(c_idx[-1])

        # Bilateral hand span vector (left_rubber_hand=33, right_rubber_hand=34) -> box +Y axis
        win_end = min(cf + 10, clast + 1)
        v_lr = np.mean(bp[cf:win_end, 33, :2] - bp[cf:win_end, 34, :2], axis=0)
        n_lr = float(np.linalg.norm(v_lr))
        if n_lr < 1e-4:
            r0_yaw = _quat_yaw(bq[0, 0])
            yb0 = r0_yaw
        else:
            u_gx = (float(v_lr[1]) / n_lr, -float(v_lr[0]) / n_lr)
            yb0 = math.atan2(u_gx[1], u_gx[0])

        # Left-multiplied world rotation delta is invariant to object local mesh frame!
        r_delta_w = orot[-1] @ orot[0].T
        dyaw_w = math.atan2(float(r_delta_w[1, 0]), float(r_delta_w[0, 0]))

        pose, audit = calibrate_single_sugar_pose(
            source_clip=cdir.name,
            robot_start_xy=(float(bp[0, 0, 0]), float(bp[0, 0, 1])),
            robot_start_yaw=_quat_yaw(bq[0, 0]),
            box_start_pos_raw=(float(ot[0, 0]), float(ot[0, 1]), float(ot[0, 2])),
            box_target_pos_raw=(float(ot[-1, 0]), float(ot[-1, 1]), float(ot[-1, 2])),
            box_start_yaw_from_hands=yb0,
            world_dyaw_rad=dyaw_w,
            box_spec=box_spec,
            xy_adjust_mode=xy_adjust_mode,
            drop_anomalous=drop_anomalous,
        )
        audits.append(audit)
        if pose is not None:
            poses.append(pose)

    return poses, audits


def stratified_split_poses(
    poses: list[dict[str, Any]],
    *,
    num_val: int = 10,
    num_test: int = 10,
    seed: int = 2026,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically partition base poses into train/val/test stratified by turn magnitude."""
    n = len(poses)
    if num_val + num_test >= n:
        raise ValueError(f"Requested val({num_val}) + test({num_test}) >= total poses({n})")

    # Sort by |world_dyaw_rad| then divide into decile strata so val/test span straight..178 deg turns evenly
    ordered = sorted(poses, key=lambda p: (abs(float(p["world_dyaw_rad"])), float(p["approach_xy_m"])))
    rng = random.Random(seed)
    n_hold = num_val + num_test
    n_strata = min(max(1, n_hold // 2), n)
    strata: list[list[dict[str, Any]]] = [[] for _ in range(n_strata)]
    for i, p in enumerate(ordered):
        strata[(i * n_strata) // n].append(p)

    val_set: list[dict[str, Any]] = []
    test_set: list[dict[str, Any]] = []
    held_names: set[str] = set()
    # Pick evenly across every turn-angle stratum
    for s_idx, bucket in enumerate(strata):
        idxs = list(range(len(bucket)))
        rng.shuffle(idxs)
        for j in idxs:
            if len(val_set) + len(test_set) >= n_hold:
                break
            cand = bucket[j]
            if (s_idx + j) % 2 == 0 and len(val_set) < num_val:
                val_set.append(cand)
                held_names.add(cand["source_clip"])
            elif len(test_set) < num_test:
                test_set.append(cand)
                held_names.add(cand["source_clip"])
            elif len(val_set) < num_val:
                val_set.append(cand)
                held_names.add(cand["source_clip"])

    # Fill any remainder if rounding left a shortfall
    rem = [p for p in ordered if p["source_clip"] not in held_names]
    rng.shuffle(rem)
    for cand in rem:
        if len(val_set) < num_val:
            val_set.append(cand)
            held_names.add(cand["source_clip"])
        elif len(test_set) < num_test:
            test_set.append(cand)
            held_names.add(cand["source_clip"])

    train_set = [p for p in poses if p["source_clip"] not in held_names]
    return {
        "train": sorted(train_set, key=lambda p: p["source_clip"]),
        "val": sorted(val_set, key=lambda p: p["source_clip"]),
        "test": sorted(test_set, key=lambda p: p["source_clip"]),
    }


def _build_one_v6_job(job: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint synthesizing either the base or exact XZ-mirrored v6 trajectory."""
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
        seed=int(job["seed"]),
        extra_metadata={
            "source_sugar_clip": pose["source_clip"],
            "mirrored": mirrored,
            "mirror_source_clip": str(job.get("mirror_source_clip", "")),
            "box_face_flip": False,
            "pushed_start_clearance": bool(pose.get("pushed_start_clearance", False)),
            "c2_flipped": bool(pose.get("c2_flipped", False)),
        },
    )
    if not job["no_export_arrays"]:
        export_motion_clip(clip, Path(job["split_dir"]) / job["clip_name"])

    ref_scenario = None
    if job["split"] in ("train", "val"):
        ref_scenario = ScenarioSpec(
            scenario_id=f"{job['split']}_v6_{job['clip_name']}",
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
            "num_frames": len(clip.joint_pos),
            "feasible_ratio": round(clip.feasible_ratio, 4),
            "approach_dist_m": round(float(clip.metadata["approach_dist_m"]), 4),
            "carry_dist_m": round(float(clip.metadata["carry_dist_m"]), 4),
            "carry_yaw_delta_rad": round(float(clip.metadata["carry_yaw_delta_rad"]), 4),
            "mirrored": mirrored,
            "mirror_source_clip": job.get("mirror_source_clip") or None,
            "fixed_target_pos": list(clip.fixed_target_pos),
            "fixed_target_quat": list(clip.fixed_target_quat),
        },
        "ref_scenario": ref_scenario,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CarryBoxUnified_v6 dataset anchored to SUGAR CarryBox poses.")
    parser.add_argument("--sugar-carrybox-dir", type=str, default=str(DEFAULT_SUGAR_CARRYBOX_DIR))
    parser.add_argument("--pose-spec-json", type=str, default=str(DEFAULT_POSE_SPEC_JSON))
    parser.add_argument("--out-dir", type=str, default="data/CarryBoxUnified_v6")
    parser.add_argument("--box-spec", type=str, default="data/CarryBoxUnified/box_spec.json")
    parser.add_argument("--calibration", type=str, default="data/CarryBoxUnified/calibration_signoff.json")
    parser.add_argument(
        "--xy-adjust-mode",
        choices=["anchor_xy_with_clearance_guard", "preserve_front_face_clearance"],
        default="anchor_xy_with_clearance_guard",
    )
    parser.add_argument("--keep-anomalous", action="store_true", help="Keep elevated/side-lying anomalies projected onto floor.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable exact XZ-plane mirror augmentation.")
    parser.add_argument("--clamp-preload-m", type=float, default=0.0100)
    parser.add_argument("--carry-height-m", type=float, default=0.72)
    parser.add_argument("--num-val", type=int, default=10)
    parser.add_argument("--num-test", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--no-export-arrays", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    box_spec_src = Path(args.box_spec)
    box_spec = BoxSpec.load(box_spec_src) if box_spec_src.is_file() else BoxSpec.default_carrybox()
    drop_anomalous = not args.keep_anomalous

    sugar_dir = Path(args.sugar_carrybox_dir)
    pose_spec_path = Path(args.pose_spec_json)
    if sugar_dir.is_dir():
        poses, audits = extract_and_calibrate_sugar_poses(
            sugar_dir,
            box_spec,
            xy_adjust_mode=args.xy_adjust_mode,
            drop_anomalous=drop_anomalous,
        )
        pose_spec_path.parent.mkdir(parents=True, exist_ok=True)
        pose_payload = {
            "schema_version": "sugar_carrybox_v6_poses_v1",
            "source_dir": str(sugar_dir),
            "box_spec_sha256": box_spec.sha256(),
            "xy_adjust_mode": args.xy_adjust_mode,
            "drop_anomalous": drop_anomalous,
            "num_valid_base_poses": len(poses),
            "poses": poses,
            "audits": audits,
        }
        pose_spec_path.write_text(json.dumps(pose_payload, indent=2, sort_keys=True), encoding="utf-8")
        print(f"[v6] Extracted & calibrated {len(poses)} base poses from {sugar_dir} -> {pose_spec_path}", flush=True)
    elif pose_spec_path.is_file():
        pose_payload = json.loads(pose_spec_path.read_text(encoding="utf-8"))
        poses = list(pose_payload["poses"])
        audits = list(pose_payload.get("audits", []))
        print(f"[v6] Loaded {len(poses)} frozen base poses from {pose_spec_path}", flush=True)
    else:
        raise FileNotFoundError(
            f"Neither --sugar-carrybox-dir ({sugar_dir}) nor --pose-spec-json ({pose_spec_path}) exists."
        )

    split_poses = stratified_split_poses(poses, num_val=args.num_val, num_test=args.num_test, seed=args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    box_spec.save(out_dir / "box_spec.json")
    for sp in ("train", "val", "test"):
        sp_dir = out_dir / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        box_spec.save(sp_dir / "box_spec.json")

    cal_src = Path(args.calibration)
    if cal_src.is_file():
        shutil.copy2(cal_src, out_dir / "calibration_signoff.json")
        for sp in ("train", "val", "test"):
            shutil.copy2(cal_src, out_dir / sp / "calibration_signoff.json")

    rng = random.Random(args.seed + 7)
    box_spec_dict = box_spec.to_dict()
    jobs: list[dict[str, Any]] = []
    global_idx = 0
    for split in ("train", "val", "test"):
        sp_dir = out_dir / split
        for pose in split_poses[split]:
            orig_name = f"data_{global_idx:03d}"
            global_idx += 1
            carry_h = round(max(0.69, min(0.73, float(args.carry_height_m) + rng.uniform(-0.015, 0.010))), 3)
            cadence = round(rng.uniform(0.92, 1.08), 3)
            seed_val = args.seed + global_idx * 17
            jobs.append(
                {
                    "split": split,
                    "split_dir": str(sp_dir),
                    "clip_name": orig_name,
                    "mirrored": False,
                    "mirror_source_clip": "",
                    "pose": pose,
                    "carry_height_m": carry_h,
                    "step_cadence_scale": cadence,
                    "clamp_preload_m": float(args.clamp_preload_m),
                    "seed": seed_val,
                    "box_spec": box_spec_dict,
                    "no_export_arrays": bool(args.no_export_arrays),
                }
            )
            if not args.no_mirror:
                mir_name = f"data_{global_idx:03d}"
                global_idx += 1
                jobs.append(
                    {
                        "split": split,
                        "split_dir": str(sp_dir),
                        "clip_name": mir_name,
                        "mirrored": True,
                        "mirror_source_clip": orig_name,
                        "pose": pose,
                        "carry_height_m": carry_h,
                        "step_cadence_scale": cadence,
                        "clamp_preload_m": float(args.clamp_preload_m),
                        "seed": seed_val + 1,
                        "box_spec": box_spec_dict,
                        "no_export_arrays": bool(args.no_export_arrays),
                    }
                )

    workers = max(1, int(args.workers))
    print(f"[v6] Synthesizing {len(jobs)} clips across {workers} workers -> {out_dir} ...", flush=True)
    if workers == 1 or len(jobs) <= 2:
        results = [_build_one_v6_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_build_one_v6_job, jobs))

    clip_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    ref_scenarios: dict[str, list[ScenarioSpec]] = {"train": [], "val": []}
    for res in results:
        sp = res["split"]
        clip_records[sp].append(res["clip_record"])
        if res["ref_scenario"] is not None:
            ref_scenarios[sp].append(ScenarioSpec.from_dict(res["ref_scenario"]))

    # Verify zero source_sugar_clip overlap across splits
    split_parents = {sp: {c["source_sugar_clip"] for c in recs} for sp, recs in clip_records.items()}
    if (split_parents["train"] & split_parents["val"]) or (split_parents["train"] & split_parents["test"]) or (split_parents["val"] & split_parents["test"]):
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

    (out_dir / "pose_adjustment_report.json").write_text(
        json.dumps(
            {
                "xy_adjust_mode": args.xy_adjust_mode,
                "drop_anomalous": drop_anomalous,
                "num_input_clips": len(audits),
                "num_valid_base_clips": len(poses),
                "dropped_clips": [a["source_clip"] for a in audits if a.get("dropped")],
                "pushed_start_clips": [p["source_clip"] for p in poses if p.get("pushed_start_clearance")],
                "c2_flipped_clips": [p["source_clip"] for p in poses if p.get("c2_flipped")],
                "audits": audits,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    manifest = {
        "schema_version": "unified_carrybox_v6_manifest_v1",
        "version": "v6",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_sugar_dir": str(sugar_dir),
        "pose_spec_sha256": sha256_file(pose_spec_path) if pose_spec_path.is_file() else "",
        "box_spec_sha256": box_spec.sha256(),
        "xy_adjust_mode": args.xy_adjust_mode,
        "drop_anomalous": drop_anomalous,
        "mirror_augmentation": {"enabled": not args.no_mirror, "method": "forward_xz_mirrored_synthesis"},
        "clamp_preload_m": float(args.clamp_preload_m),
        "split_counts": {k: len(v) for k, v in clip_records.items()},
        "split_disjoint_verified": True,
        "min_feasible_ratio": min(c["feasible_ratio"] for recs in clip_records.values() for c in recs),
        "clips": clip_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    dt_s = time.perf_counter() - t0
    print(
        f"[v6] Done in {dt_s:.1f}s | counts={manifest['split_counts']} | "
        f"min_feasible_ratio={manifest['min_feasible_ratio']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
