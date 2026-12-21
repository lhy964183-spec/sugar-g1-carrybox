#!/usr/bin/env python3
"""Comprehensive 12-gate kinematic, 200 Hz MuJoCo (nominal + low-mu), and distribution audit for `CarryBoxUnified_v7`."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import inspect
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _REPO_ROOT / "source" / "sugar_rl"
if _SUGAR_RL_SRC.is_dir() and str(_SUGAR_RL_SRC) not in sys.path:
    sys.path.insert(0, str(_SUGAR_RL_SRC))

from sugar_rl.dynamimic.names import (  # noqa: E402
    BoxSpec,
    CTRL_DT,
    DEFAULT_EFFORT_LIMIT_LIST,
    DEFAULT_KD_LIST,
    DEFAULT_KP_LIST,
    NUM_JOINTS,
    SUBSTEPS_PER_CTRL,
    TRACKED_BODY_NAMES,
)
from sugar_rl.dynamimic.whole_body import G1_JOINT_LIMITS, g1_forward_kinematics  # noqa: E402
from sugar_rl.mujoco_verify.scene_builder import _hand_collider_specs, build_carrybox_mjcf_xml  # noqa: E402
from sugar_rl.mujoco_verify.sim_runner import _extract_substep_contacts, _rotmat_to_quat_wxyz_np  # noqa: E402


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(ang: float) -> float:
    return ((float(ang) + math.pi) % (2.0 * math.pi)) - math.pi


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_to_rotmat_batch(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack(
        [
            np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1),
            np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1),
            np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1),
        ],
        axis=-2,
    )


def check_palm_collider_tri_alignment() -> dict[str, Any]:
    """Gate 0: Verify URDF, MuJoCo hand colliders, and FK `palm_offset_y` agree on -0.0350 m within 0.1 mm."""
    urdf_path = _REPO_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
    root = ET.parse(str(urdf_path)).getroot()

    joint_y = None
    for j_el in root.findall("joint"):
        ch = j_el.find("child")
        if ch is not None and ch.attrib.get("link") == "left_rubber_hand":
            org = j_el.find("origin")
            joint_y = float(org.attrib["xyz"].split()[1])
            break
    coll_y_inner_link = None
    for l_el in root.findall("link"):
        if l_el.attrib.get("name") == "left_rubber_hand":
            coll = l_el.find("collision")
            org = coll.find("origin")
            box = coll.find("geometry").find("box")
            cy = float(org.attrib["xyz"].split()[1])
            sy = float(box.attrib["size"].split()[1])
            coll_y_inner_link = cy - 0.5 * sy
            break
    assert joint_y is not None and coll_y_inner_link is not None
    urdf_wrist_y = joint_y + coll_y_inner_link

    mj_specs = {g["name"]: g for g in _hand_collider_specs("left", 1.0)}
    mj_palm_y = joint_y + (float(mj_specs["left_palm_geom"]["pos"].split()[1]) - float(mj_specs["left_palm_geom"]["size"].split()[1]))
    mj_fing_y = joint_y + (float(mj_specs["left_fingers_geom"]["pos"].split()[1]) - float(mj_specs["left_fingers_geom"]["size"].split()[1]))

    fk_y = float(inspect.signature(g1_forward_kinematics).parameters["palm_offset_y"].default)
    tol = 1e-4
    aligned = (
        abs(urdf_wrist_y - (-0.0350)) <= tol
        and abs(mj_palm_y - (-0.0350)) <= tol
        and abs(mj_fing_y - (-0.0350)) <= tol
        and abs(fk_y - (-0.0350)) <= tol
    )
    return {
        "aligned": bool(aligned),
        "urdf_wrist_y_m": round(urdf_wrist_y, 6),
        "mujoco_palm_wrist_y_m": round(mj_palm_y, 6),
        "mujoco_fingers_wrist_y_m": round(mj_fing_y, 6),
        "fk_default_palm_offset_y_m": round(fk_y, 6),
    }


def _audit_clip_kinematics_worker(args: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    clip_dir_str, split, box_spec_dict = args
    clip_dir = Path(clip_dir_str)
    box_spec = BoxSpec.from_dict(box_spec_dict)

    with np.load(clip_dir / "robot_50hz.npz", allow_pickle=True) as rob:
        jp = np.asarray(rob["joint_pos"], dtype=np.float64)
        jv = np.asarray(rob["joint_vel"], dtype=np.float64)
        bp = np.asarray(rob["body_pos_w"], dtype=np.float64)
        bq = np.asarray(rob["body_quat_w"], dtype=np.float64)
        blv = np.asarray(rob["body_lin_vel_w"], dtype=np.float64)
        bav = np.asarray(rob["body_ang_vel_w"], dtype=np.float64)
        joint_order = str(rob["joint_order"].item()) if "joint_order" in rob else ""
    with (clip_dir / "obj_motion_global_50hz.pkl").open("rb") as f:
        obj = pickle.load(f)
    op = np.asarray(obj["obj_trans"], dtype=np.float64)
    orot = np.asarray(obj["obj_rot"], dtype=np.float64)
    olv = np.asarray(obj["obj_lin_vel"], dtype=np.float64)
    oav = np.asarray(obj["obj_ang_vel"], dtype=np.float64)
    cl = np.load(clip_dir / "contact_labels_50hz.npy")
    with np.load(clip_dir / "phase_meta_50hz.npz", allow_pickle=True) as pm:
        phase_id = np.asarray(pm["phase_id"], dtype=np.int32)
        ftp = np.asarray(pm["fixed_target_pos"], dtype=np.float64)
    meta = json.loads((clip_dir / "clip_meta.json").read_text(encoding="utf-8"))

    T = len(jp)
    len_match = (T == len(op) == len(cl) == len(phase_id) == len(bp))

    j_viol = 0
    for j in range(NUM_JOINTS):
        lo, hi = G1_JOINT_LIMITS[j]
        if np.any(jp[:, j] < lo - 1e-3) or np.any(jp[:, j] > hi + 1e-3):
            j_viol += 1

    quat_flips = 0
    for b in range(bq.shape[1]):
        dots = np.sum(bq[1:, b] * bq[:-1, b], axis=-1)
        quat_flips += int(np.sum(dots < 0.0))

    qdd = np.diff(jv, axis=0) / CTRL_DT
    qdd_p99 = float(np.percentile(np.abs(qdd), 99.0))
    jp_qdd = np.diff(jp, 2, axis=0) / (CTRL_DT ** 2)
    knee_qdd_max = float(np.max(np.abs(jp_qdd[:, [3, 9]])))
    pelvis_z_dd_max = float(np.max(np.abs(np.diff(bp[:, 0, 2], 2) / (CTRL_DT ** 2))))

    l_idx = TRACKED_BODY_NAMES.index("left_ankle_roll_link")
    r_idx = TRACKED_BODY_NAMES.index("right_ankle_roll_link")
    max_sole_err_m = 0.0
    min_ankle_sep_m = 9.9
    max_contact_gap_m = -9.9
    min_preload_depth_m = 9.9
    carry_palm_mids_box: list[np.ndarray] = []

    c_indices = np.where(cl)[0]
    inner_c = set(c_indices[3:-3].tolist()) if len(c_indices) > 8 else set(c_indices.tolist())
    for t in range(T):
        fk = g1_forward_kinematics(bp[t, 0], bq[t, 0], jp[t])
        max_sole_err_m = max(max_sole_err_m, abs(min(fk.left_foot_sole_z, fk.right_foot_sole_z)))
        ankle_d = float(np.linalg.norm(bp[t, l_idx, :2] - bp[t, r_idx, :2]))
        min_ankle_sep_m = min(min_ankle_sep_m, ankle_d)
        if t in inner_c:
            r_mat = orot[t]
            pl_loc = r_mat.T @ (np.array(fk.left_palm_pos_w) - op[t])
            pr_loc = r_mat.T @ (np.array(fk.right_palm_pos_w) - op[t])
            gap_l = float(pl_loc[1] - box_spec.half_extents[1])
            gap_r = float(-box_spec.half_extents[1] - pr_loc[1])
            max_contact_gap_m = max(max_contact_gap_m, gap_l, gap_r)
            min_preload_depth_m = min(min_preload_depth_m, -gap_l, -gap_r)
            if int(phase_id[t]) == 3:
                carry_palm_mids_box.append(0.5 * (pl_loc + pr_loc))

    if carry_palm_mids_box:
        cpm_arr = np.asarray(carry_palm_mids_box, dtype=np.float64)
        carry_palm_mid_med_cm = np.median(cpm_arr, axis=0) * 100.0
        carry_palm_center_off_max_cm = float(np.max(np.linalg.norm(cpm_arr, axis=1)) * 100.0)
    else:
        carry_palm_mid_med_cm = np.zeros(3, dtype=np.float64)
        carry_palm_center_off_max_cm = 0.0

    f0_center_dist = float(np.linalg.norm(bp[0, 0, :2] - op[0, :2]))

    stance_slips = []
    lf_z = bp[:, l_idx, 2]
    rf_z = bp[:, r_idx, 2]
    for t in range(1, T):
        if lf_z[t] < 0.0365 and lf_z[t - 1] < 0.0365 and rf_z[t] > 0.042:
            stance_slips.append(float(np.linalg.norm(bp[t, l_idx, :2] - bp[t - 1, l_idx, :2]) / CTRL_DT))
        if rf_z[t] < 0.0365 and rf_z[t - 1] < 0.0365 and lf_z[t] > 0.042:
            stance_slips.append(float(np.linalg.norm(bp[t, r_idx, :2] - bp[t - 1, r_idx, :2]) / CTRL_DT))
    slip_p95 = float(np.percentile(stance_slips, 95.0)) if stance_slips else 0.0

    touchdown_vz = 0.0
    place_idx = np.where(phase_id == 4)[0]
    if len(place_idx) >= 2:
        t_td = int(place_idx[-1])
        touchdown_vz = float(abs(olv[max(0, t_td - 5), 2]))

    tail_v = max(
        float(np.max(np.abs(jv[-10:]))),
        float(np.max(np.abs(blv[-10:]))),
        float(np.max(np.abs(bav[-10:]))),
        float(np.max(np.abs(olv[-10:]))),
        float(np.max(np.abs(oav[-10:]))),
    )
    target_pos_err = float(np.linalg.norm(op[-1] - ftp))

    # Distribution stats per clip (including exact torso-frame [0.45, 0.85]m Phase 5 idle counts)
    r0_x, r0_y = float(meta["robot_start_xy"][0]), float(meta["robot_start_xy"][1])
    ry0 = float(meta["robot_start_yaw_rad"])
    b0_x, b0_y = float(meta["box_start_xy"][0]), float(meta["box_start_xy"][1])
    b1_x, b1_y = float(meta["box_target_xy"][0]), float(meta["box_target_xy"][1])
    c_r, s_r = math.cos(ry0), math.sin(ry0)
    bx_r = c_r * (b0_x - r0_x) + s_r * (b0_y - r0_y)
    by_r = -s_r * (b0_x - r0_x) + c_r * (b0_y - r0_y)
    az_deg = abs(math.degrees(math.atan2(by_r, bx_r)))
    app_ang = math.atan2(b0_y - r0_y, b0_x - r0_x)
    car_ang = math.atan2(b1_y - b0_y, b1_x - b0_x)
    dv_app_x = ((b1_x - b0_x) * (b0_x - r0_x) + (b1_y - b0_y) * (b0_y - r0_y)) / max(1e-6, math.hypot(b0_x - r0_x, b0_y - r0_y))

    obj_r_xy = np.linalg.norm(op[:, :2] - bp[:, 0, :2], axis=-1)
    in_band_xy = (obj_r_xy >= 0.35) & (obj_r_xy <= 0.85)
    base_v = np.linalg.norm(blv[:, 0, :2], axis=-1)
    max_jqd = np.max(np.abs(jv), axis=-1)
    is_idle = (base_v < 0.05) & (max_jqd < 0.25)
    p0_band = int(np.sum((phase_id == 0) & in_band_xy))
    p5_band_all = int(np.sum((phase_id == 5) & in_band_xy))
    p5_band_idle = int(np.sum((phase_id == 5) & in_band_xy & is_idle))
    p5_idle_global = int(np.sum((phase_id == 5) & is_idle))

    return {
        "clip_name": clip_dir.name,
        "split": split,
        "parent_id": str(meta.get("parent_id", meta.get("source_sugar_clip", clip_dir.name))),
        "source_sugar_clip": str(meta.get("source_sugar_clip", "")),
        "stratum": str(meta.get("stratum", "sugar_orig")),
        "mirrored": bool(meta.get("mirrored", False)),
        "num_frames": T,
        "len_match": bool(len_match),
        "joint_order": joint_order,
        "feasible_ratio": float(meta.get("feasible_ratio", 0.0)),
        "joint_limit_violations": j_viol,
        "quat_flips": quat_flips,
        "qdd_p99_rad_s2": round(qdd_p99, 2),
        "knee_qdd_max_rad_s2": round(knee_qdd_max, 2),
        "pelvis_z_dd_max_m_s2": round(pelvis_z_dd_max, 3),
        "max_sole_err_mm": round(max_sole_err_m * 1000.0, 4),
        "min_ankle_sep_m": round(min_ankle_sep_m, 4),
        "max_contact_gap_mm": round(max_contact_gap_m * 1000.0, 3),
        "min_preload_depth_mm": round(min_preload_depth_m * 1000.0, 3),
        "carry_palm_mid_box_med_cm": [round(float(v), 3) for v in carry_palm_mid_med_cm],
        "carry_palm_center_off_max_cm": round(carry_palm_center_off_max_cm, 3),
        "stance_slip_p95_m_s": round(slip_p95, 5),
        "f0_center_dist_m": round(f0_center_dist, 4),
        "touchdown_vz_m_s": round(touchdown_vz, 4),
        "tail_max_vel": round(tail_v, 8),
        "target_pos_err_mm": round(target_pos_err * 1000.0, 3),
        "approach_dist_m": float(meta.get("approach_dist_m", 0.0)),
        "carry_dist_m": float(meta.get("carry_dist_m", 0.0)),
        "carry_yaw_delta_rad": float(meta.get("carry_yaw_delta_rad", 0.0)),
        "is_forward_carry": bool(dv_app_x > 0.0),
        "is_straight_fwd_30": bool(abs(math.degrees(_wrap_angle(car_ang - app_ang))) <= 30.0),
        "in_safe_workspace": bool(0.50 <= bx_r <= 1.20 and abs(by_r) <= 0.35),
        "in_gemini335_fov": bool(0.60 <= bx_r <= 2.05 and az_deg <= 34.8),
        "is_near_050_100": bool(0.50 <= float(meta.get("approach_dist_m", 0.0)) < 1.00),
        "is_short_lt075": bool(float(meta.get("carry_dist_m", 0.0)) < 0.75),
        "p0_band_frames": p0_band,
        "p5_band_frames": p5_band_all,
        "p5_idle_band_frames": p5_band_idle,
        "p5_idle_global_frames": p5_idle_global,
    }


def _audit_mujoco_kin_chunk_worker(args: tuple[list[str], dict[str, Any]]) -> list[dict[str, Any]]:
    import mujoco
    from sugar_rl.dynamimic.names import JOINT_SDK_NAMES

    clip_dir_strs, box_spec_dict = args
    box_spec = BoxSpec.from_dict(box_spec_dict)
    xml = build_carrybox_mjcf_xml(
        box_spec,
        box_start_pos=(0.0, 0.0, box_spec.half_extents[2]),
        target_pos=(1.0, 0.0, box_spec.half_extents[2]),
        target_quat=(1.0, 0.0, 0.0, 0.0),
        robot_start_pos=(0.0, 0.0, 0.728),
        render_quality="fast",
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    box_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "carry_box_free")
    rob_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    if rob_jnt_id < 0:
        rob_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "robot_root_free")
    box_qpos_adr = int(model.jnt_qposadr[box_jnt_id])
    rob_qpos_adr = int(model.jnt_qposadr[rob_jnt_id])
    j_qpos = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in JOINT_SDK_NAMES]
    c_body_ids = {
        b: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
        for b in ("carry_box", "left_ankle_roll_link", "right_ankle_roll_link", "left_rubber_hand", "right_rubber_hand")
    }
    b_box = c_body_ids["carry_box"]
    b_world = 0

    out: list[dict[str, Any]] = []
    for cd_s in clip_dir_strs:
        clip_dir = Path(cd_s)
        with np.load(clip_dir / "robot_50hz.npz", allow_pickle=True) as rob:
            jp = np.asarray(rob["joint_pos"], dtype=np.float64)
            bp = np.asarray(rob["body_pos_w"], dtype=np.float64)
            bq = np.asarray(rob["body_quat_w"], dtype=np.float64)
        with (clip_dir / "obj_motion_global_50hz.pkl").open("rb") as f:
            obj = pickle.load(f)
        op = np.asarray(obj["obj_trans"], dtype=np.float64)
        orot = np.asarray(obj["obj_rot"], dtype=np.float64)
        oq = np.asarray([_rotmat_to_quat_wxyz_np(R) for R in orot], dtype=np.float64)
        with np.load(clip_dir / "phase_meta_50hz.npz", allow_pickle=True) as pm:
            phase_id = np.asarray(pm["phase_id"], dtype=np.int32)

        T = len(jp)
        kin_zero_contact_frames = 0
        kin_hold_frames = 0
        kin_forbid_box_max = 0.0
        kin_forbid_gnd_max = 0.0
        kin_self_coll_frames = 0
        kin_grip_forces = []
        kin_min_force = 999.0
        worst_forbid_detail = ""

        data.qvel[:] = 0.0
        for t in range(T):
            data.qpos[rob_qpos_adr : rob_qpos_adr + 3] = bp[t, 0]
            data.qpos[rob_qpos_adr + 3 : rob_qpos_adr + 7] = bq[t, 0]
            for j in range(NUM_JOINTS):
                data.qpos[j_qpos[j]] = jp[t, j]
            data.qpos[box_qpos_adr : box_qpos_adr + 3] = op[t]
            data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7] = oq[t]
            mujoco.mj_forward(model, data)

            pairs_f, fb_box, fb_gnd = _extract_substep_contacts(model, data, c_body_ids)
            if fb_box > kin_forbid_box_max:
                kin_forbid_box_max = fb_box
                for i_c in range(int(data.ncon)):
                    con = data.contact[i_c]
                    b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[int(con.geom1)]))
                    b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[int(con.geom2)]))
                    if (
                        "carry_box" in (b1, b2)
                        and b1 not in ("world", "left_rubber_hand", "right_rubber_hand")
                        and b2 not in ("world", "left_rubber_hand", "right_rubber_hand")
                    ):
                        worst_forbid_detail = f"t={t}:{b1}--{b2}"
                        break
            kin_forbid_gnd_max = max(kin_forbid_gnd_max, fb_gnd)
            for i_c in range(int(data.ncon)):
                con = data.contact[i_c]
                b1 = int(model.geom_bodyid[int(con.geom1)])
                b2 = int(model.geom_bodyid[int(con.geom2)])
                if b1 not in (b_world, b_box) and b2 not in (b_world, b_box):
                    kin_self_coll_frames += 1
                    break
            # Check EVERY frame across entire lift + carry + place (phase_id in {2, 3, 4})
            if int(phase_id[t]) in (2, 3, 4):
                kin_hold_frames += 1
                fl = float(np.linalg.norm(pairs_f[2]))
                fr = float(np.linalg.norm(pairs_f[3]))
                kin_grip_forces.append(0.5 * (fl + fr))
                kin_min_force = min(kin_min_force, fl, fr)
                if fl < 8.0 or fr < 8.0:
                    kin_zero_contact_frames += 1

        out.append(
            {
                "clip_name": clip_dir.name,
                "kin_airgap_pct": round(100.0 * kin_zero_contact_frames / max(1, kin_hold_frames), 2),
                "kin_min_grip_n": round(kin_min_force if kin_hold_frames else 0.0, 2),
                "kin_mean_grip_n": round(float(np.mean(kin_grip_forces)) if kin_grip_forces else 0.0, 2),
                "kin_forbid_box_max_n": round(kin_forbid_box_max, 2),
                "kin_forbid_gnd_max_n": round(kin_forbid_gnd_max, 2),
                "kin_self_coll_frames": kin_self_coll_frames,
                "kin_worst_forbid_detail": worst_forbid_detail,
            }
        )
    return out


def _audit_mujoco_dyn_worker(args: tuple[str, dict[str, Any], float]) -> dict[str, Any]:
    import mujoco
    from sugar_rl.dynamimic.names import JOINT_SDK_NAMES

    clip_dir_str, box_spec_dict, mu_test = args
    clip_dir = Path(clip_dir_str)
    bs_d = dict(box_spec_dict)
    bs_d["static_friction"] = float(mu_test)
    bs_d["dynamic_friction"] = float(mu_test)
    bs_d["mujoco_friction"] = [float(mu_test), 0.02, 0.001]
    box_spec = BoxSpec.from_dict(bs_d)

    with np.load(clip_dir / "robot_50hz.npz", allow_pickle=True) as rob:
        jp = np.asarray(rob["joint_pos"], dtype=np.float64)
        bp = np.asarray(rob["body_pos_w"], dtype=np.float64)
        bq = np.asarray(rob["body_quat_w"], dtype=np.float64)
        bav = np.asarray(rob["body_ang_vel_w"], dtype=np.float64)
    with (clip_dir / "obj_motion_global_50hz.pkl").open("rb") as f:
        obj = pickle.load(f)
    op = np.asarray(obj["obj_trans"], dtype=np.float64)
    orot = np.asarray(obj["obj_rot"], dtype=np.float64)
    olv = np.asarray(obj["obj_lin_vel"], dtype=np.float64)
    oq = np.asarray([_rotmat_to_quat_wxyz_np(R) for R in orot], dtype=np.float64)
    cl = np.load(clip_dir / "contact_labels_50hz.npy")
    with np.load(clip_dir / "phase_meta_50hz.npz", allow_pickle=True) as pm:
        ftp = np.asarray(pm["fixed_target_pos"], dtype=np.float64)
        ftq = np.asarray(pm["fixed_target_quat"], dtype=np.float64)
    meta_dyn = json.loads((clip_dir / "clip_meta.json").read_text(encoding="utf-8"))
    toe = float(meta_dyn.get("palm_toe_in_rad", 0.115))

    xml = build_carrybox_mjcf_xml(
        box_spec,
        box_start_pos=tuple(float(x) for x in op[0]),
        target_pos=tuple(float(x) for x in ftp),
        target_quat=tuple(float(x) for x in ftq),
        robot_start_pos=tuple(float(x) for x in bp[0, 0]),
        render_quality="fast",
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data_kin = mujoco.MjData(model)

    box_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "carry_box_free")
    rob_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    if rob_jnt_id < 0:
        rob_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "robot_root_free")
    box_qpos_adr = int(model.jnt_qposadr[box_jnt_id])
    box_qvel_adr = int(model.jnt_dofadr[box_jnt_id])
    rob_qpos_adr = int(model.jnt_qposadr[rob_jnt_id])
    rob_qvel_adr = int(model.jnt_dofadr[rob_jnt_id])

    j_qpos = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in JOINT_SDK_NAMES]
    j_qvel = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in JOINT_SDK_NAMES]
    c_body_ids = {
        b: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
        for b in ("carry_box", "left_ankle_roll_link", "right_ankle_roll_link", "left_rubber_hand", "right_rubber_hand")
    }
    lg_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_palm_geom")
    rg_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_palm_geom")

    kp = np.asarray(DEFAULT_KP_LIST, dtype=np.float64)
    kd = np.asarray(DEFAULT_KD_LIST, dtype=np.float64)
    eff_lim = np.asarray(DEFAULT_EFFORT_LIMIT_LIST, dtype=np.float64)

    T = len(jp)
    c_idx = np.where(cl)[0]
    c0, c1 = int(c_idx[0]), int(c_idx[-1])
    inner_c = set(c_idx[6:-6].tolist()) if len(c_idx) > 14 else set(c_idx.tolist())

    q_target = np.array(jp, dtype=np.float64).copy()
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    l_dofs = [j_qvel[j] for j in range(15, 22)]
    r_dofs = [j_qvel[j] for j in range(22, 29)]
    arm_dofs = l_dofs + r_dofs
    Jp_l_list, Jr_l_list, Jp_r_list, Jr_r_list = [], [], [], []

    for t in range(T):
        data_kin.qpos[rob_qpos_adr : rob_qpos_adr + 3] = bp[t, 0]
        data_kin.qpos[rob_qpos_adr + 3 : rob_qpos_adr + 7] = bq[t, 0]
        for j in range(NUM_JOINTS):
            data_kin.qpos[j_qpos[j]] = jp[t, j]
        data_kin.qpos[box_qpos_adr : box_qpos_adr + 3] = [0.0, 0.0, -5.0]
        data_kin.qvel[:] = 0.0
        mujoco.mj_forward(model, data_kin)
        q_target[t, 15:29] += np.array([data_kin.qfrc_bias[d] for d in arm_dofs], dtype=np.float64) / kp[15:29]

        mujoco.mj_jacGeom(model, data_kin, jacp, jacr, lg_id)
        Jp_l = jacp[:, l_dofs].copy()
        Jr_l = jacr[:, l_dofs].copy()
        mujoco.mj_jacGeom(model, data_kin, jacp, jacr, rg_id)
        Jp_r = jacp[:, r_dofs].copy()
        Jr_r = jacr[:, r_dofs].copy()
        Jp_l_list.append(Jp_l)
        Jr_l_list.append(Jr_l)
        Jp_r_list.append(Jp_r)
        Jr_r_list.append(Jr_r)

        if c0 <= t <= c1:
            ramp = min(1.0, (t - c0 + 4) / 6.0, (c1 - t + 4) / 6.0)
            u_sup = min(1.0, max(0.0, (t - c0 - 10) / 6.0)) * min(1.0, max(0.0, (c1 - 3 - t) / 5.0))
            x_box_w = orot[t][:, 0]
            y_box_w = orot[t][:, 1]
            acc_box = (olv[min(T - 1, t + 1)] - olv[max(0, t - 1)]) / (2.0 * CTRL_DT)
            f_clamp_nom = max(28.0, 18.5 / max(float(mu_test), 0.25))
            f_clamp = f_clamp_nom * ramp
            n_l_w = -math.cos(toe) * y_box_w - math.sin(toe) * x_box_w
            n_r_w = +math.cos(toe) * y_box_w - math.sin(toe) * x_box_w
            f_sup_w = 0.5 * box_spec.mass_kg * (np.array([0.0, 0.0, 9.81]) + acc_box) * u_sup
            dx_l = float(np.dot(op[t] - data_kin.geom_xpos[lg_id], x_box_w))
            m_pitch_ff = (-dx_l * float(f_sup_w[2])) * y_box_w
            q_target[t, 15:22] += (Jp_l.T @ (f_clamp * n_l_w + f_sup_w) + Jr_l.T @ m_pitch_ff) / kp[15:22]
            q_target[t, 22:29] += (Jp_r.T @ (f_clamp * n_r_w + f_sup_w) + Jr_r.T @ m_pitch_ff) / kp[22:29]

    model.dof_armature[rob_qvel_adr : rob_qvel_adr + 6] = 1e8
    for j in range(15):
        model.dof_armature[j_qvel[j]] = 1e8

    data = mujoco.MjData(model)
    data.qpos[rob_qpos_adr : rob_qpos_adr + 3] = bp[0, 0]
    data.qpos[rob_qpos_adr + 3 : rob_qpos_adr + 7] = bq[0, 0]
    for j in range(NUM_JOINTS):
        data.qpos[j_qpos[j]] = jp[0, j]
    data.qpos[box_qpos_adr : box_qpos_adr + 3] = op[0]
    data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7] = oq[0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    dyn_zero_contact_frames = 0
    dyn_grip_forces = []
    dyn_forbid_box_max = 0.0
    dyn_max_arm_tau = 0.0
    max_carry_box_err_m = 0.0

    for t in range(T - 1):
        v_root_w = (bp[t + 1, 0] - bp[t, 0]) / CTRL_DT
        qd_step = (jp[t + 1] - jp[t]) / CTRL_DT
        dq_fb_l = np.zeros(7, dtype=np.float64)
        dq_fb_r = np.zeros(7, dtype=np.float64)
        if c0 <= t <= c1:
            ramp = min(1.0, (t - c0 + 4) / 6.0, (c1 - t + 4) / 6.0)
            Rb_cur = _quat_to_rotmat(data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7])
            rot_err_w = 0.5 * (
                np.cross(Rb_cur[:, 0], orot[t][:, 0])
                + np.cross(Rb_cur[:, 1], orot[t][:, 1])
                + np.cross(Rb_cur[:, 2], orot[t][:, 2])
            )
            pos_err_w = op[t] - data.qpos[box_qpos_adr : box_qpos_adr + 3]
            y_box_w = orot[t][:, 1]
            lat_err = float(np.dot(pos_err_w, y_box_w)) * y_box_w
            sag_err = pos_err_w - lat_err
            w_box_w = Rb_cur @ data.qvel[box_qvel_adr + 3 : box_qvel_adr + 6]
            v_box_w = data.qvel[box_qvel_adr : box_qvel_adr + 3]
            f_fb = (360.0 * sag_err + 160.0 * lat_err + 10.0 * (olv[t] - v_box_w)) * ramp
            m_fb = (4.2 * rot_err_w - 0.22 * w_box_w) * ramp
            dq_fb_l = (Jp_l_list[t].T @ (0.5 * f_fb) + Jr_l_list[t].T @ (0.5 * m_fb)) / kp[15:22]
            dq_fb_r = (Jp_r_list[t].T @ (0.5 * f_fb) + Jr_r_list[t].T @ (0.5 * m_fb)) / kp[22:29]

        for s in range(SUBSTEPS_PER_CTRL):
            alpha0 = s / float(SUBSTEPS_PER_CTRL)
            alpha1 = (s + 1) / float(SUBSTEPS_PER_CTRL)
            rp_0 = (1.0 - alpha0) * bp[t, 0] + alpha0 * bp[t + 1, 0]
            rq_0 = (1.0 - alpha0) * bq[t, 0] + alpha0 * bq[t + 1, 0]
            rq_0 /= max(1e-8, float(np.linalg.norm(rq_0)))
            w_body = _quat_to_rotmat(rq_0).T @ (0.5 * (bav[t, 0] + bav[t + 1, 0]))
            jp_0 = (1.0 - alpha0) * jp[t] + alpha0 * jp[t + 1]
            qt_s = ((1.0 - alpha1) * q_target[t] + alpha1 * q_target[t + 1]).copy()
            qt_s[15:22] += dq_fb_l
            qt_s[22:29] += dq_fb_r

            data.qpos[rob_qpos_adr : rob_qpos_adr + 3] = rp_0
            data.qpos[rob_qpos_adr + 3 : rob_qpos_adr + 7] = rq_0
            data.qvel[rob_qvel_adr : rob_qvel_adr + 3] = v_root_w
            data.qvel[rob_qvel_adr + 3 : rob_qvel_adr + 6] = w_body
            for j in range(15):
                data.qpos[j_qpos[j]] = jp_0[j]
                data.qvel[j_qvel[j]] = qd_step[j]

            q_cur = np.array([data.qpos[a] for a in j_qpos], dtype=np.float64)
            qd_cur = np.array([data.qvel[a] for a in j_qvel], dtype=np.float64)
            tau = np.clip(kp * (qt_s - q_cur) + kd * (qd_step - qd_cur), -eff_lim, eff_lim)
            dyn_max_arm_tau = max(dyn_max_arm_tau, float(np.max(np.abs(tau[15:29]))))
            data.ctrl[:NUM_JOINTS] = tau
            mujoco.mj_step(model, data)

        pairs_f, fb_box, _ = _extract_substep_contacts(model, data, c_body_ids)
        dyn_forbid_box_max = max(dyn_forbid_box_max, fb_box)
        box_cur = np.array(data.qpos[box_qpos_adr : box_qpos_adr + 3], dtype=np.float64)
        if t + 1 in inner_c:
            fl = float(np.linalg.norm(pairs_f[2]))
            fr = float(np.linalg.norm(pairs_f[3]))
            dyn_grip_forces.append(0.5 * (fl + fr))
            if fl < 5.0 or fr < 5.0:
                dyn_zero_contact_frames += 1
            max_carry_box_err_m = max(max_carry_box_err_m, float(np.linalg.norm(box_cur - op[t + 1])))

    box_end_pos = np.array(data.qpos[box_qpos_adr : box_qpos_adr + 3], dtype=np.float64)
    box_end_quat = np.array(data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7], dtype=np.float64)
    final_xy_err_m = float(np.linalg.norm(box_end_pos[:2] - ftp[:2]))
    final_yaw_err_deg = abs(math.degrees(_wrap_angle(_quat_yaw(box_end_quat) - _quat_yaw(ftq))))

    return {
        "clip_name": clip_dir.name,
        "mu": float(mu_test),
        "dyn_airgap_pct": round(100.0 * dyn_zero_contact_frames / max(1, len(inner_c)), 2),
        "dyn_mean_grip_n": round(float(np.mean(dyn_grip_forces)) if dyn_grip_forces else 0.0, 2),
        "dyn_forbid_box_max_n": round(dyn_forbid_box_max, 2),
        "dyn_max_arm_tau_nm": round(dyn_max_arm_tau, 2),
        "dyn_max_carry_err_cm": round(max_carry_box_err_m * 100.0, 2),
        "dyn_final_xy_err_cm": round(final_xy_err_m * 100.0, 2),
        "dyn_final_yaw_err_deg": round(final_yaw_err_deg, 2),
    }


def _summarize_dyn(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "num_tested": len(results),
        "max_dyn_airgap_pct": max(r["dyn_airgap_pct"] for r in results),
        "min_dyn_mean_grip_n": min(r["dyn_mean_grip_n"] for r in results),
        "max_dyn_forbid_box_n": max(r["dyn_forbid_box_max_n"] for r in results),
        "max_dyn_arm_tau_nm": max(r["dyn_max_arm_tau_nm"] for r in results),
        "max_dyn_carry_err_cm": max(r["dyn_max_carry_err_cm"] for r in results),
        "max_dyn_final_xy_err_cm": max(r["dyn_final_xy_err_cm"] for r in results),
        "max_dyn_final_yaw_err_deg": max(r["dyn_final_yaw_err_deg"] for r in results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="12-gate physical + distribution audit for CarryBoxUnified_v7.")
    parser.add_argument("--dataset-dir", type=str, default="data/CarryBoxUnified_v7")
    parser.add_argument("--mujoco-samples", type=int, default=24)
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    args = parser.parse_args()

    t0 = time.perf_counter()
    ds_dir = Path(args.dataset_dir)
    box_spec = BoxSpec.load(ds_dir / "box_spec.json")
    box_spec_dict = box_spec.to_dict()
    workers = max(1, int(args.workers))

    # Gate 0: URDF / MuJoCo / FK tri-alignment
    tri_align = check_palm_collider_tri_alignment()
    print(f"[audit_v7] Gate 0 tri-alignment: {tri_align}", flush=True)

    # Collect all clip dirs
    kin_jobs: list[tuple[str, str, dict[str, Any]]] = []
    clip_paths_by_name: dict[str, Path] = {}
    ordered_clip_dirs: list[Path] = []
    for sp in ("train", "val", "test"):
        sp_dir = ds_dir / sp
        for cdir in sorted(p for p in sp_dir.glob("data_*") if p.is_dir()):
            kin_jobs.append((str(cdir), sp, box_spec_dict))
            clip_paths_by_name[cdir.name] = cdir
            ordered_clip_dirs.append(cdir)

    print(f"[audit_v7] Kinematic & distribution audit across {len(kin_jobs)} clips ({workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        all_kin = list(pool.map(_audit_clip_kinematics_worker, kin_jobs))

    split_sources: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in all_kin:
        split_sources[r["split"]].add(r["parent_id"])
    leakage = bool(
        (split_sources["train"] & split_sources["val"])
        or (split_sources["train"] & split_sources["test"])
        or (split_sources["val"] & split_sources["test"])
    )

    # 100% MuJoCo kinematic contact & non-palm collision audit across all clips (chunked)
    print(f"[audit_v7] 100% MuJoCo kinematic contact audit across {len(ordered_clip_dirs)} clips ({workers} workers)...", flush=True)
    cd_strs = [str(p) for p in ordered_clip_dirs]
    n_chunks = min(workers, len(cd_strs))
    chunks = [cd_strs[i::n_chunks] for i in range(n_chunks)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        kin_mj_nested = list(pool.map(_audit_mujoco_kin_chunk_worker, [(ch, box_spec_dict) for ch in chunks]))
    kin_mj_results = [r for sub in kin_mj_nested for r in sub]

    # Select stratified + extreme clips for 200 Hz MuJoCo dynamic audit (nominal mu=0.80 + low mu=0.45)
    by_short = sorted(all_kin, key=lambda r: r["carry_dist_m"])
    by_long = sorted(all_kin, key=lambda r: r["carry_dist_m"], reverse=True)
    by_turn = sorted(all_kin, key=lambda r: abs(r["carry_yaw_delta_rad"]), reverse=True)
    by_close = sorted(all_kin, key=lambda r: r["f0_center_dist_m"])
    by_fwd = [r for r in all_kin if r["stratum"] == "gem335_forward_carry"]
    by_wide = [r for r in all_kin if r["stratum"] == "wide_angle_and_long_carry"]
    selected_names: list[str] = []
    for pool_list in (by_short[:4], by_long[:4], by_turn[:4], by_close[:4], by_fwd[:4], by_wide[:4], all_kin):
        for r in pool_list:
            if r["clip_name"] not in selected_names:
                selected_names.append(r["clip_name"])
            if len(selected_names) >= args.mujoco_samples:
                break
        if len(selected_names) >= args.mujoco_samples:
            break

    print(
        f"[audit_v7] 200 Hz MuJoCo dynamic audit on {len(selected_names)} clips x 2 frictions (0.80, 0.45) ({workers} workers)...",
        flush=True,
    )
    dyn_jobs = [
        (str(clip_paths_by_name[name]), box_spec_dict, mu_v)
        for mu_v in (0.80, 0.45)
        for name in selected_names
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        dyn_all = list(pool.map(_audit_mujoco_dyn_worker, dyn_jobs))
    dyn_nom = [r for r in dyn_all if abs(r["mu"] - 0.80) < 1e-6]
    dyn_low = [r for r in dyn_all if abs(r["mu"] - 0.45) < 1e-6]
    dyn_nom_sum = _summarize_dyn(dyn_nom)
    dyn_low_sum = _summarize_dyn(dyn_low)

    # Distribution summary across all clips and per split
    n_all = len(all_kin)
    tot_frames = sum(r["num_frames"] for r in all_kin)
    p0_band_tot = sum(r["p0_band_frames"] for r in all_kin)
    p5_band_tot = sum(r["p5_band_frames"] for r in all_kin)
    p5_idle_tot = sum(r["p5_idle_band_frames"] for r in all_kin)
    p5_idle_global_tot = sum(r["p5_idle_global_frames"] for r in all_kin)
    tr_recs = [r for r in all_kin if r["split"] == "train"]
    va_recs = [r for r in all_kin if r["split"] == "val"]
    te_recs = [r for r in all_kin if r["split"] == "test"]
    dist_summary = {
        "forward_carry_pct": round(100.0 * sum(r["is_forward_carry"] for r in all_kin) / n_all, 2),
        "straight_forward_30deg_pct": round(100.0 * sum(r["is_straight_fwd_30"] for r in all_kin) / n_all, 2),
        "safe_initial_workspace_pct": round(100.0 * sum(r["in_safe_workspace"] for r in all_kin) / n_all, 2),
        "gemini335_fov_pct": round(100.0 * sum(r["in_gemini335_fov"] for r in all_kin) / n_all, 2),
        "near_approach_050_100_pct": round(100.0 * sum(r["is_near_050_100"] for r in all_kin) / n_all, 2),
        "short_carry_lt075_pct": round(100.0 * sum(r["is_short_lt075"] for r in all_kin) / n_all, 2),
        "phase5_static_idle_ratio_in_035_085_pct": round(100.0 * p5_idle_tot / max(1, p0_band_tot + p5_idle_tot), 2),
        "phase5_all_ratio_in_035_085_pct": round(100.0 * p5_band_tot / max(1, p0_band_tot + p5_band_tot), 2),
        "phase5_static_idle_global_pct": round(100.0 * p5_idle_global_tot / max(1, tot_frames), 2),
        "train_fwd_pct": round(100.0 * sum(r["is_forward_carry"] for r in tr_recs) / max(1, len(tr_recs)), 2),
        "val_fwd_pct": round(100.0 * sum(r["is_forward_carry"] for r in va_recs) / max(1, len(va_recs)), 2),
        "test_fwd_pct": round(100.0 * sum(r["is_forward_carry"] for r in te_recs) / max(1, len(te_recs)), 2),
    }

    kin_summary = {
        "num_clips": len(all_kin),
        "split_counts": {"train": len(tr_recs), "val": len(va_recs), "test": len(te_recs)},
        "split_leakage": leakage,
        "min_feasible_ratio": min(r["feasible_ratio"] for r in all_kin),
        "all_len_match": all(r["len_match"] for r in all_kin),
        "all_joint_order_sdk": all(r["joint_order"] == "sdk" for r in all_kin),
        "max_joint_limit_violations": max(r["joint_limit_violations"] for r in all_kin),
        "total_quat_flips": sum(r["quat_flips"] for r in all_kin),
        "max_qdd_p99_rad_s2": max(r["qdd_p99_rad_s2"] for r in all_kin),
        "max_knee_qdd_rad_s2": max(r["knee_qdd_max_rad_s2"] for r in all_kin),
        "median_knee_qdd_rad_s2": round(float(np.median([r["knee_qdd_max_rad_s2"] for r in all_kin])), 2),
        "max_pelvis_z_dd_m_s2": max(r["pelvis_z_dd_max_m_s2"] for r in all_kin),
        "max_sole_err_mm": max(r["max_sole_err_mm"] for r in all_kin),
        "min_ankle_sep_m": min(r["min_ankle_sep_m"] for r in all_kin),
        "max_contact_gap_mm": max(r["max_contact_gap_mm"] for r in all_kin),
        "min_preload_depth_mm": min(r["min_preload_depth_mm"] for r in all_kin),
        "carry_palm_mid_box_median_cm": [
            round(float(np.median([r["carry_palm_mid_box_med_cm"][i] for r in all_kin])), 3)
            for i in range(3)
        ],
        "max_carry_palm_center_offset_cm": max(r["carry_palm_center_off_max_cm"] for r in all_kin),
        "max_stance_slip_p95_m_s": max(r["stance_slip_p95_m_s"] for r in all_kin),
        "min_f0_center_dist_m": min(r["f0_center_dist_m"] for r in all_kin),
        "max_touchdown_vz_m_s": max(r["touchdown_vz_m_s"] for r in all_kin),
        "max_tail_vel": max(r["tail_max_vel"] for r in all_kin),
        "max_target_pos_err_mm": max(r["target_pos_err_mm"] for r in all_kin),
    }

    mj_summary = {
        "num_kinematic_tested": len(kin_mj_results),
        "max_kin_airgap_pct": max(r["kin_airgap_pct"] for r in kin_mj_results),
        "min_kin_grip_n": min(r["kin_min_grip_n"] for r in kin_mj_results),
        "min_kin_mean_grip_n": min(r["kin_mean_grip_n"] for r in kin_mj_results),
        "max_kin_forbid_box_n": max(r["kin_forbid_box_max_n"] for r in kin_mj_results),
        "max_kin_forbid_gnd_n": max(r["kin_forbid_gnd_max_n"] for r in kin_mj_results),
        "total_kin_self_coll_frames": sum(r["kin_self_coll_frames"] for r in kin_mj_results),
        "dynamic_nominal_mu080": dyn_nom_sum,
        "dynamic_low_mu045": dyn_low_sum,
    }

    gates = {
        "0_palm_collider_tri_alignment": bool(tri_align["aligned"]),
        "1_ik_feasible": kin_summary["min_feasible_ratio"] == 1.0 and kin_summary["max_joint_limit_violations"] == 0,
        "2_continuous_bilateral_grip_force": (
            kin_summary["max_contact_gap_mm"] <= -9.5
            and kin_summary["min_preload_depth_mm"] >= 11.0
            and mj_summary["max_kin_airgap_pct"] == 0.0
            and mj_summary["min_kin_mean_grip_n"] >= 22.0
            and dyn_nom_sum["max_dyn_airgap_pct"] == 0.0
            and dyn_nom_sum["min_dyn_mean_grip_n"] >= 20.0
            and dyn_low_sum["max_dyn_airgap_pct"] == 0.0
            and dyn_low_sum["min_dyn_mean_grip_n"] >= 20.0
        ),
        "3_no_nonpalm_or_self_collision": (
            mj_summary["max_kin_forbid_box_n"] < 1.0
            and mj_summary["max_kin_forbid_gnd_n"] < 1.0
            and mj_summary["total_kin_self_coll_frames"] == 0
            and dyn_nom_sum["max_dyn_forbid_box_n"] < 1.0
            and dyn_low_sum["max_dyn_forbid_box_n"] < 1.0
        ),
        "4_grounding_and_zero_slip": (
            kin_summary["max_sole_err_mm"] < 0.2
            and kin_summary["max_stance_slip_p95_m_s"] < 0.015
            and kin_summary["min_ankle_sep_m"] >= 0.16
        ),
        "5_c2_smoothness_no_knee_spike": (
            kin_summary["max_qdd_p99_rad_s2"] < 50.0
            and kin_summary["max_knee_qdd_rad_s2"] < 65.0
            and kin_summary["max_pelvis_z_dd_m_s2"] < 3.0
        ),
        "6_clearance_and_soft_touchdown": (
            kin_summary["min_f0_center_dist_m"] >= 0.424
            and kin_summary["max_touchdown_vz_m_s"] <= 0.035
        ),
        "7_mujoco_free_box_nominal_and_low_mu": (
            dyn_nom_sum["max_dyn_carry_err_cm"] < 4.0
            and dyn_nom_sum["max_dyn_final_xy_err_cm"] < 3.0
            and dyn_nom_sum["max_dyn_final_yaw_err_deg"] < 4.0
            and dyn_nom_sum["max_dyn_arm_tau_nm"] <= 25.0
            and dyn_low_sum["max_dyn_carry_err_cm"] < 4.0
            and dyn_low_sum["max_dyn_final_xy_err_cm"] < 3.0
            and dyn_low_sum["max_dyn_final_yaw_err_deg"] < 4.0
            and dyn_low_sum["max_dyn_arm_tau_nm"] <= 25.0
        ),
        "8_terminal_zero_vel": kin_summary["max_tail_vel"] == 0.0,
        "9_schema_sdk_quats": (
            kin_summary["all_len_match"]
            and kin_summary["all_joint_order_sdk"]
            and kin_summary["total_quat_flips"] == 0
        ),
        "10_split_disjoint": (not kin_summary["split_leakage"]),
        "11_balanced_distribution_and_low_idle": (
            dist_summary["forward_carry_pct"] >= 40.0
            and dist_summary["straight_forward_30deg_pct"] >= 15.0
            and dist_summary["safe_initial_workspace_pct"] >= 30.0
            and dist_summary["gemini335_fov_pct"] >= 55.0
            and dist_summary["near_approach_050_100_pct"] >= 22.0
            and dist_summary["short_carry_lt075_pct"] >= 14.0
            and dist_summary["phase5_static_idle_ratio_in_035_085_pct"] <= 10.5
            and abs(dist_summary["train_fwd_pct"] - dist_summary["val_fwd_pct"]) <= 12.0
            and abs(dist_summary["train_fwd_pct"] - dist_summary["test_fwd_pct"]) <= 12.0
        ),
    }

    report = {
        "passed_all_gates": all(gates.values()),
        "gates": gates,
        "tri_alignment": tri_align,
        "distribution_summary": dist_summary,
        "kinematic_summary": kin_summary,
        "mujoco_200hz_summary": mj_summary,
        "worst_kin_forbid_clips": sorted(
            [r for r in kin_mj_results if r["kin_forbid_box_max_n"] >= 0.5],
            key=lambda r: -r["kin_forbid_box_max_n"],
        )[:10],
        "worst_kin_airgap_clips": sorted(
            [r for r in kin_mj_results if r["kin_airgap_pct"] > 0.0],
            key=lambda r: -r["kin_airgap_pct"],
        )[:10],
        "worst_knee_qdd_clips": sorted(all_kin, key=lambda r: -r["knee_qdd_max_rad_s2"])[:5],
        "mujoco_dynamic_nominal": dyn_nom,
        "mujoco_dynamic_low_mu": dyn_low,
    }
    out_json = ds_dir / "audit_v7.json"
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print(f"[audit_v7] Finished in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)
    print("[audit_v7] DISTRIBUTION:", json.dumps(dist_summary, indent=2))
    print("[audit_v7] KINEMATIC SUMMARY:", json.dumps(kin_summary, indent=2))
    print("[audit_v7] MUJOCO SUMMARY:", json.dumps(mj_summary, indent=2))
    print("[audit_v7] HARD GATES:", json.dumps(gates, indent=2))
    if not report["passed_all_gates"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
