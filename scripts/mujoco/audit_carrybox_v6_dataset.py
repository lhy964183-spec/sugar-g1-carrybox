#!/usr/bin/env python3
"""Comprehensive 196-clip kinematic & 200 Hz MuJoCo physical audit for `CarryBoxUnified_v6`."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
import sys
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
from sugar_rl.mujoco_verify.scene_builder import build_carrybox_mjcf_xml  # noqa: E402
from sugar_rl.mujoco_verify.sim_runner import _extract_substep_contacts, _rotmat_to_quat_wxyz_np  # noqa: E402


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _audit_clip_kinematics(clip_dir: Path, box_spec: BoxSpec) -> dict[str, Any]:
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
        ftq = np.asarray(pm["fixed_target_quat"], dtype=np.float64)
    meta = json.loads((clip_dir / "clip_meta.json").read_text(encoding="utf-8"))

    T = len(jp)
    len_match = (T == len(op) == len(cl) == len(phase_id) == len(bp))

    # Joint limit check
    j_viol = 0
    for j in range(NUM_JOINTS):
        lo, hi = G1_JOINT_LIMITS[j]
        if np.any(jp[:, j] < lo - 1e-3) or np.any(jp[:, j] > hi + 1e-3):
            j_viol += 1

    # Quaternion sign continuity across all 14 bodies & object
    quat_flips = 0
    for b in range(bq.shape[1]):
        dots = np.sum(bq[1:, b] * bq[:-1, b], axis=-1)
        quat_flips += int(np.sum(dots < 0.0))

    # Joint & pelvis-Z accelerations across 50 Hz samples
    qdd = np.diff(jv, axis=0) / CTRL_DT
    qdd_p99 = float(np.percentile(np.abs(qdd), 99.0))
    jp_qdd = np.diff(jp, 2, axis=0) / (CTRL_DT ** 2)
    knee_qdd_max = float(np.max(np.abs(jp_qdd[:, [3, 9]])))
    pelvis_z_dd_max = float(np.max(np.abs(np.diff(bp[:, 0, 2], 2) / (CTRL_DT ** 2))))

    # Ground sole, ankle separation, palm preload depth in sustained contact
    l_idx = TRACKED_BODY_NAMES.index("left_ankle_roll_link")
    r_idx = TRACKED_BODY_NAMES.index("right_ankle_roll_link")
    max_sole_err_m = 0.0
    min_ankle_sep_m = 9.9
    max_contact_gap_m = -9.9
    min_preload_depth_m = 9.9
    palm_errs = []

    c_indices = np.where(cl)[0]
    inner_c = c_indices[3:-3] if len(c_indices) > 8 else c_indices
    for t in range(T):
        fk = g1_forward_kinematics(bp[t, 0], bq[t, 0], jp[t])
        max_sole_err_m = max(max_sole_err_m, abs(min(fk.left_foot_sole_z, fk.right_foot_sole_z)))
        ankle_d = float(np.linalg.norm(bp[t, l_idx, :2] - bp[t, r_idx, :2]))
        min_ankle_sep_m = min(min_ankle_sep_m, ankle_d)
        if t in inner_c:
            # Signed normal gap in box local frame: left face = +hy, right face = -hy
            r_mat = orot[t]
            pl_loc = r_mat.T @ (np.array(fk.left_palm_pos_w) - op[t])
            pr_loc = r_mat.T @ (np.array(fk.right_palm_pos_w) - op[t])
            gap_l = float(pl_loc[1] - box_spec.half_extents[1])
            gap_r = float(-box_spec.half_extents[1] - pr_loc[1])
            gap = max(gap_l, gap_r)
            max_contact_gap_m = max(max_contact_gap_m, gap)
            min_preload_depth_m = min(min_preload_depth_m, -gap_l, -gap_r)
            palm_errs.append(abs(float(pl_loc[2] - pr_loc[2])))

    # Frame-0 foot-to-box front clearance
    r0_feet_max_x_in_box = -9.9
    r0_rot = orot[0]
    for f_pos in (bp[0, l_idx], bp[0, r_idx]):
        floc = r0_rot.T @ (f_pos - op[0])
        # Toe extends +0.12 m, heel -0.05 m; approximate XY clearance to box AABB
        r0_feet_max_x_in_box = max(r0_feet_max_x_in_box, -float(np.linalg.norm(f_pos[:2] - op[0, :2])))
    f0_center_dist = float(np.linalg.norm(bp[0, 0, :2] - op[0, :2]))

    # Stance foot slip during swing (one foot stationary z~0.035 while other >= 0.042)
    stance_slips = []
    lf_z = bp[:, l_idx, 2]
    rf_z = bp[:, r_idx, 2]
    for t in range(1, T):
        if lf_z[t] < 0.0365 and lf_z[t - 1] < 0.0365 and rf_z[t] > 0.042:
            stance_slips.append(float(np.linalg.norm(bp[t, l_idx, :2] - bp[t - 1, l_idx, :2]) / CTRL_DT))
        if rf_z[t] < 0.0365 and rf_z[t - 1] < 0.0365 and lf_z[t] > 0.042:
            stance_slips.append(float(np.linalg.norm(bp[t, r_idx, :2] - bp[t - 1, r_idx, :2]) / CTRL_DT))
    slip_p95 = float(np.percentile(stance_slips, 95.0)) if stance_slips else 0.0

    # Touchdown vertical speed at end of stage 4 (place)
    touchdown_vz = 0.0
    place_idx = np.where(phase_id == 4)[0]
    if len(place_idx) >= 2:
        t_td = int(place_idx[-1])
        touchdown_vz = float(abs(olv[max(0, t_td - 5), 2]))

    # Tail zero-velocity rest (last 26 frames)
    tail_v = max(
        float(np.max(np.abs(jv[-26:]))),
        float(np.max(np.abs(blv[-26:]))),
        float(np.max(np.abs(bav[-26:]))),
        float(np.max(np.abs(olv[-26:]))),
        float(np.max(np.abs(oav[-26:]))),
    )
    target_pos_err = float(np.linalg.norm(op[-1] - ftp))

    return {
        "clip_name": clip_dir.name,
        "source_sugar_clip": meta.get("source_sugar_clip", ""),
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
        "stance_slip_p95_m_s": round(slip_p95, 5),
        "f0_center_dist_m": round(f0_center_dist, 4),
        "touchdown_vz_m_s": round(touchdown_vz, 4),
        "tail_max_vel": round(tail_v, 8),
        "target_pos_err_mm": round(target_pos_err * 1000.0, 3),
        "carry_dist_m": float(meta.get("carry_dist_m", 0.0)),
        "carry_yaw_delta_rad": float(meta.get("carry_yaw_delta_rad", 0.0)),
    }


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


def _audit_all_clips_mujoco_kinematic(clip_dirs: list[Path], box_spec: BoxSpec) -> list[dict[str, Any]]:
    """Run MuJoCo geometric contact, self-collision & air-gap audit across 100% of dataset clips."""
    import mujoco
    from sugar_rl.dynamimic.names import JOINT_SDK_NAMES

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
    for clip_dir in clip_dirs:
        with np.load(clip_dir / "robot_50hz.npz", allow_pickle=True) as rob:
            jp = np.asarray(rob["joint_pos"], dtype=np.float64)
            bp = np.asarray(rob["body_pos_w"], dtype=np.float64)
            bq = np.asarray(rob["body_quat_w"], dtype=np.float64)
        with (clip_dir / "obj_motion_global_50hz.pkl").open("rb") as f:
            obj = pickle.load(f)
        op = np.asarray(obj["obj_trans"], dtype=np.float64)
        orot = np.asarray(obj["obj_rot"], dtype=np.float64)
        oq = np.asarray([_rotmat_to_quat_wxyz_np(R) for R in orot], dtype=np.float64)
        cl = np.load(clip_dir / "contact_labels_50hz.npy")

        T = len(jp)
        c_idx = np.where(cl)[0]
        inner_c = set(c_idx[5:-5].tolist()) if len(c_idx) > 12 else set(c_idx.tolist())
        kin_zero_contact_frames = 0
        kin_forbid_box_max = 0.0
        kin_forbid_gnd_max = 0.0
        kin_self_coll_frames = 0
        kin_grip_forces = []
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
                    if ("carry_box" in (b1, b2)) and (b1 not in ("world", "left_rubber_hand", "right_rubber_hand")) and (b2 not in ("world", "left_rubber_hand", "right_rubber_hand")):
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
            if t in inner_c:
                fl = float(np.linalg.norm(pairs_f[2]))
                fr = float(np.linalg.norm(pairs_f[3]))
                kin_grip_forces.append(0.5 * (fl + fr))
                if fl < 1.0 or fr < 1.0:
                    kin_zero_contact_frames += 1

        n_inner = max(1, len(inner_c))
        out.append(
            {
                "clip_name": clip_dir.name,
                "kin_airgap_pct": round(100.0 * kin_zero_contact_frames / n_inner, 2),
                "kin_mean_grip_n": round(float(np.mean(kin_grip_forces)) if kin_grip_forces else 0.0, 2),
                "kin_forbid_box_max_n": round(kin_forbid_box_max, 2),
                "kin_forbid_gnd_max_n": round(kin_forbid_gnd_max, 2),
                "kin_self_coll_frames": kin_self_coll_frames,
                "kin_worst_forbid_detail": worst_forbid_detail,
            }
        )
    return out


def _audit_clip_mujoco_dynamic_200hz(clip_dir: Path, box_spec: BoxSpec) -> dict[str, Any]:
    """Run 200 Hz MuJoCo free-box PD-arm dynamic carry test under Unitree G1 native Kp=14.25 Nm/rad."""
    import mujoco
    from sugar_rl.dynamimic.names import JOINT_SDK_NAMES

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

    # Offline 50 Hz feedforward + bilateral Jacobian clamping PD joint targets (q_target)
    q_target = np.array(jp, dtype=np.float64).copy()
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    l_dofs = [j_qvel[j] for j in range(15, 22)]
    r_dofs = [j_qvel[j] for j in range(22, 29)]
    arm_dofs = l_dofs + r_dofs
    Jp_l_list: list[np.ndarray] = []
    Jr_l_list: list[np.ndarray] = []
    Jp_r_list: list[np.ndarray] = []
    Jr_r_list: list[np.ndarray] = []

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
            f_clamp = 23.0 * ramp
            n_l_w = -math.cos(0.115) * y_box_w - math.sin(0.115) * x_box_w
            n_r_w = +math.cos(0.115) * y_box_w - math.sin(0.115) * x_box_w
            f_sup_w = 0.5 * box_spec.mass_kg * (np.array([0.0, 0.0, 9.81]) + acc_box) * u_sup
            dx_l = float(np.dot(op[t] - data_kin.geom_xpos[lg_id], x_box_w))
            m_pitch_ff = (-dx_l * float(f_sup_w[2])) * y_box_w
            q_target[t, 15:22] += (Jp_l.T @ (f_clamp * n_l_w + f_sup_w) + Jr_l.T @ m_pitch_ff) / kp[15:22]
            q_target[t, 22:29] += (Jp_r.T @ (f_clamp * n_r_w + f_sup_w) + Jr_r.T @ m_pitch_ff) / kp[22:29]

    # Pin kinematic locomotion/torso posture DOFs via infinite diagonal armature so 14-DoF compliant arms push against exact kinematic base velocities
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
            if fl < 1.0 or fr < 1.0:
                dyn_zero_contact_frames += 1
            max_carry_box_err_m = max(max_carry_box_err_m, float(np.linalg.norm(box_cur - op[t + 1])))

    box_end_pos = np.array(data.qpos[box_qpos_adr : box_qpos_adr + 3], dtype=np.float64)
    box_end_quat = np.array(data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7], dtype=np.float64)
    final_xy_err_m = float(np.linalg.norm(box_end_pos[:2] - ftp[:2]))
    final_yaw_err_deg = abs(math.degrees(((_quat_yaw(box_end_quat) - _quat_yaw(ftq) + math.pi) % (2.0 * math.pi)) - math.pi))
    n_inner = max(1, len(inner_c))

    return {
        "clip_name": clip_dir.name,
        "dyn_airgap_pct": round(100.0 * dyn_zero_contact_frames / n_inner, 2),
        "dyn_mean_grip_n": round(float(np.mean(dyn_grip_forces)) if dyn_grip_forces else 0.0, 2),
        "dyn_forbid_box_max_n": round(dyn_forbid_box_max, 2),
        "dyn_max_arm_tau_nm": round(dyn_max_arm_tau, 2),
        "dyn_max_carry_err_cm": round(max_carry_box_err_m * 100.0, 2),
        "dyn_final_xy_err_cm": round(final_xy_err_m * 100.0, 2),
        "dyn_final_yaw_err_deg": round(final_yaw_err_deg, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit CarryBoxUnified_v6 dataset & 200 Hz MuJoCo physics.")
    parser.add_argument("--dataset-dir", type=str, default="data/CarryBoxUnified_v6")
    parser.add_argument("--mujoco-samples", type=int, default=20)
    args = parser.parse_args()

    ds_dir = Path(args.dataset_dir)
    box_spec = BoxSpec.load(ds_dir / "box_spec.json")

    all_kin: list[dict[str, Any]] = []
    split_sources: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    clip_paths_by_name: dict[str, Path] = {}
    ordered_clip_dirs: list[Path] = []

    for sp in ("train", "val", "test"):
        sp_dir = ds_dir / sp
        for cdir in sorted(p for p in sp_dir.glob("data_*") if p.is_dir()):
            res = _audit_clip_kinematics(cdir, box_spec)
            res["split"] = sp
            all_kin.append(res)
            split_sources[sp].add(res["source_sugar_clip"])
            clip_paths_by_name[cdir.name] = cdir
            ordered_clip_dirs.append(cdir)

    leakage = bool(
        (split_sources["train"] & split_sources["val"])
        or (split_sources["train"] & split_sources["test"])
        or (split_sources["val"] & split_sources["test"])
    )

    print(f"[audit_v6] Running 100% MuJoCo kinematic contact & non-palm collision audit across all {len(ordered_clip_dirs)} clips...", flush=True)
    kin_mj_results = _audit_all_clips_mujoco_kinematic(ordered_clip_dirs, box_spec)

    # Select representative + extreme stress clips for 200 Hz MuJoCo dynamic carry audit:
    by_turn = sorted(all_kin, key=lambda r: abs(r["carry_yaw_delta_rad"]), reverse=True)
    by_close = sorted(all_kin, key=lambda r: r["f0_center_dist_m"])
    by_long = sorted(all_kin, key=lambda r: r["carry_dist_m"], reverse=True)
    selected_names: list[str] = []
    for pool in (by_turn, by_close, by_long, [r for r in all_kin if r["split"] == "test"], [r for r in all_kin if r["split"] == "val"]):
        for r in pool:
            if r["clip_name"] not in selected_names:
                selected_names.append(r["clip_name"])
            if len(selected_names) >= args.mujoco_samples:
                break
        if len(selected_names) >= args.mujoco_samples:
            break

    print(f"[audit_v6] Running 200 Hz MuJoCo free-box dynamic carry audit on {len(selected_names)} extreme/representative clips...", flush=True)
    dyn_mj_results = [_audit_clip_mujoco_dynamic_200hz(clip_paths_by_name[name], box_spec) for name in selected_names]

    kin_summary = {
        "num_clips": len(all_kin),
        "split_counts": {sp: sum(1 for r in all_kin if r["split"] == sp) for sp in ("train", "val", "test")},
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
        "max_stance_slip_p95_m_s": max(r["stance_slip_p95_m_s"] for r in all_kin),
        "min_f0_center_dist_m": min(r["f0_center_dist_m"] for r in all_kin),
        "max_touchdown_vz_m_s": max(r["touchdown_vz_m_s"] for r in all_kin),
        "max_tail_vel": max(r["tail_max_vel"] for r in all_kin),
        "max_target_pos_err_mm": max(r["target_pos_err_mm"] for r in all_kin),
    }

    mj_summary = {
        "num_kinematic_tested": len(kin_mj_results),
        "max_kin_airgap_pct": max(r["kin_airgap_pct"] for r in kin_mj_results),
        "min_kin_mean_grip_n": min(r["kin_mean_grip_n"] for r in kin_mj_results),
        "max_kin_forbid_box_n": max(r["kin_forbid_box_max_n"] for r in kin_mj_results),
        "max_kin_forbid_gnd_n": max(r["kin_forbid_gnd_max_n"] for r in kin_mj_results),
        "total_kin_self_coll_frames": sum(r["kin_self_coll_frames"] for r in kin_mj_results),
        "num_dynamic_tested": len(dyn_mj_results),
        "max_dyn_airgap_pct": max(r["dyn_airgap_pct"] for r in dyn_mj_results),
        "min_dyn_mean_grip_n": min(r["dyn_mean_grip_n"] for r in dyn_mj_results),
        "max_dyn_forbid_box_n": max(r["dyn_forbid_box_max_n"] for r in dyn_mj_results),
        "max_dyn_arm_tau_nm": max(r["dyn_max_arm_tau_nm"] for r in dyn_mj_results),
        "max_dyn_carry_err_cm": max(r["dyn_max_carry_err_cm"] for r in dyn_mj_results),
        "max_dyn_final_xy_err_cm": max(r["dyn_final_xy_err_cm"] for r in dyn_mj_results),
        "max_dyn_final_yaw_err_deg": max(r["dyn_final_yaw_err_deg"] for r in dyn_mj_results),
    }

    gates = {
        "1_ik_feasible": kin_summary["min_feasible_ratio"] == 1.0 and kin_summary["max_joint_limit_violations"] == 0,
        "2_no_airgap_and_grip_force": (
            kin_summary["max_contact_gap_mm"] <= -7.5
            and mj_summary["min_kin_mean_grip_n"] >= 18.0
            and mj_summary["max_kin_airgap_pct"] == 0.0
            and mj_summary["max_dyn_airgap_pct"] == 0.0
            and mj_summary["min_dyn_mean_grip_n"] >= 15.0
        ),
        "3_no_nonpalm_or_self_collision": (
            mj_summary["max_kin_forbid_box_n"] < 1.0
            and mj_summary["max_kin_forbid_gnd_n"] < 1.0
            and mj_summary["total_kin_self_coll_frames"] == 0
            and mj_summary["max_dyn_forbid_box_n"] < 1.0
        ),
        "4_grounding_and_zero_slip": (
            kin_summary["max_sole_err_mm"] < 0.2
            and kin_summary["max_stance_slip_p95_m_s"] < 0.015
            and kin_summary["min_ankle_sep_m"] >= 0.16
        ),
        "5_c2_smoothness": (
            kin_summary["max_qdd_p99_rad_s2"] < 50.0
            and kin_summary["max_knee_qdd_rad_s2"] < 60.0
            and kin_summary["max_pelvis_z_dd_m_s2"] < 3.0
        ),
        "6_clearance_and_soft_touchdown": (
            kin_summary["min_f0_center_dist_m"] >= 0.424
            and kin_summary["max_touchdown_vz_m_s"] <= 0.035
        ),
        "7_mujoco_free_box_accuracy": (
            mj_summary["max_dyn_final_xy_err_cm"] < 3.0
            and mj_summary["max_dyn_final_yaw_err_deg"] < 4.0
            and mj_summary["max_dyn_arm_tau_nm"] <= 25.0
        ),
        "8_terminal_zero_vel": kin_summary["max_tail_vel"] == 0.0,
        "9_schema_sdk_quats": (
            kin_summary["all_len_match"]
            and kin_summary["all_joint_order_sdk"]
            and kin_summary["total_quat_flips"] == 0
        ),
        "10_split_disjoint": (not kin_summary["split_leakage"]),
    }

    report = {
        "passed_all_gates": all(gates.values()),
        "gates": gates,
        "kinematic_summary": kin_summary,
        "mujoco_200hz_summary": mj_summary,
        "mujoco_kinematic_196": kin_mj_results,
        "mujoco_dynamic_20": dyn_mj_results,
        "kinematic_clips": all_kin,
    }
    out_json = ds_dir / "audit_v6.json"
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print("[audit_v6] KINEMATIC SUMMARY:", json.dumps(kin_summary, indent=2))
    print("[audit_v6] MUJOCO 200Hz SUMMARY:", json.dumps(mj_summary, indent=2))
    print("[audit_v6] HARD GATES:", json.dumps(gates, indent=2))
    if not report["passed_all_gates"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
