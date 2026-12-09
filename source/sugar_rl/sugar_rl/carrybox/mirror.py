"""DiPLO-inspired bilateral XZ-plane mirror augmentation for Unitree G1 CarryBox datasets.

Implements exact left-right bilateral mirror reflection (``y -> -y`` across the world
XZ plane, ``M_y = diag(1, -1, 1)``) for coupled 29-DoF Unitree G1 + CarryBox trajectories:
- Swaps left/right leg joints (0..5 <-> 6..11) and left/right arm joints (15..21 <-> 22..28)
- Negates roll (X-axis) and yaw (Z-axis) joint angles & velocities while preserving pitch (Y-axis)
- Reflects root & tracked body positions ``(x, -y, z)``, orientations ``q' = (w, -x, +y, -z)``,
  linear velocities ``(vx, -vy, vz)``, and angular velocities ``(-wx, +wy, -wz)``
- Mirrors box trajectory ``(x, -y, z)`` and rotation ``R' = M_y R M_y`` WITHOUT box face-flipping
  (top ``+Z`` remains ``+Z``, front ``-X`` remains ``-X``; designed for uniform 6-identical-face boxes).

STRICT ISOLATION: Zero ``isaaclab`` or ``omni`` imports; pure Python stdlib with optional
NumPy / PyTorch helpers.
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any, Sequence

from sugar_rl.carrybox.names import (
    NUM_JOINTS,
    NUM_TRACKED_BODIES,
    quat_normalize_py,
)
from sugar_rl.carrybox.retarget import (
    SynthesizedClip,
    _finite_diff_angvel,
    _finite_diff_vec,
    ensure_quat_continuity,
    quat_to_rotmat_list,
)
from sugar_rl.carrybox.whole_body import (
    check_kinematic_feasibility,
    g1_forward_kinematics,
)

# ---------------------------------------------------------------------------
# Exact Unitree G1 29-DoF bilateral mirror permutation & sign maps
# Order matches JOINT_SDK_NAMES:
#   0..5  : L hip_pitch(Y+), hip_roll(X-), hip_yaw(Z-), knee(Y+), ankle_pitch(Y+), ankle_roll(X-)
#   6..11 : R hip_pitch(Y+), hip_roll(X-), hip_yaw(Z-), knee(Y+), ankle_pitch(Y+), ankle_roll(X-)
#  12..14 : waist_yaw(Z-), waist_roll(X-), waist_pitch(Y+)
#  15..21 : L sh_pitch(Y+), sh_roll(X-), sh_yaw(Z-), elbow(Y+), wr_roll(X-), wr_pitch(Y+), wr_yaw(Z-)
#  22..28 : R sh_pitch(Y+), sh_roll(X-), sh_yaw(Z-), elbow(Y+), wr_roll(X-), wr_pitch(Y+), wr_yaw(Z-)
# ---------------------------------------------------------------------------
G1_MIRROR_JOINT_PERM: tuple[int, ...] = (
    6, 7, 8, 9, 10, 11,
    0, 1, 2, 3, 4, 5,
    12, 13, 14,
    22, 23, 24, 25, 26, 27, 28,
    15, 16, 17, 18, 19, 20, 21,
)

G1_MIRROR_JOINT_SIGN: tuple[float, ...] = (
    # Left leg (sourced from Right leg)
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    # Right leg (sourced from Left leg)
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    # Waist: yaw(-), roll(-), pitch(+)
    -1.0, -1.0, 1.0,
    # Left arm (sourced from Right arm)
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
    # Right arm (sourced from Left arm)
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
)

# Tracked 14-body permutation (matches TRACKED_BODY_NAMES):
# 0:pelvis, 1..3:L_leg <-> 4..6:R_leg, 7:torso, 8..10:L_arm <-> 11..13:R_arm
G1_MIRROR_BODY_PERM: tuple[int, ...] = (
    0,
    4, 5, 6,
    1, 2, 3,
    7,
    11, 12, 13,
    8, 9, 10,
)

assert len(G1_MIRROR_JOINT_PERM) == NUM_JOINTS
assert len(G1_MIRROR_JOINT_SIGN) == NUM_JOINTS
assert len(G1_MIRROR_BODY_PERM) == NUM_TRACKED_BODIES


def mirror_pos_xz(v: Sequence[float]) -> tuple[float, float, float]:
    """Reflect a 3D polar vector (position / linear velocity) across the XZ plane: ``(x, -y, z)``."""
    return (float(v[0]), -float(v[1]), float(v[2]))


def mirror_angvel_xz(w: Sequence[float]) -> tuple[float, float, float]:
    """Reflect a 3D axial vector (angular velocity) across the XZ plane: ``(-wx, +wy, -wz)``."""
    return (-float(w[0]), float(w[1]), -float(w[2]))


def mirror_quat_xz(q: Sequence[float]) -> tuple[float, float, float, float]:
    """Reflect a unit quaternion ``(w, x, y, z)`` across the XZ plane: ``(w, -x, +y, -z)``.

    Corresponds strictly to proper SO(3) conjugation ``R' = M_y R M_y``:
    roll negates, pitch is preserved, yaw negates, and local ``+Z`` remains upright
    (no upside-down or cube face flipping).
    """
    qn = quat_normalize_py((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
    return (qn[0], -qn[1], qn[2], -qn[3])


def mirror_rotmat_xz(rotmat: Any) -> Any:
    """Reflect a 3x3 rotation matrix (or ``(..., 3, 3)`` array) via ``M_y R M_y`` without face flipping."""
    import numpy as np

    r = np.asarray(rotmat, dtype=np.float32).copy()
    # M_y = diag(1, -1, 1) negates entries (0,1), (1,0), (1,2), (2,1)
    r[..., 0, 1] *= -1.0
    r[..., 1, 0] *= -1.0
    r[..., 1, 2] *= -1.0
    r[..., 2, 1] *= -1.0
    return r


def mirror_joint_vec(vec: Sequence[float]) -> list[float]:
    """Apply exact G1 29-DoF left-right mirror permutation & axis sign flip (joint pos or vel)."""
    if len(vec) != NUM_JOINTS:
        raise ValueError(f"Expected {NUM_JOINTS} joint values, got {len(vec)}")
    return [float(vec[G1_MIRROR_JOINT_PERM[i]]) * G1_MIRROR_JOINT_SIGN[i] for i in range(NUM_JOINTS)]


def mirror_joint_array_np(arr: Any) -> Any:
    """Vectorized NumPy mirror for ``(..., 29)`` joint position, velocity, or action arrays."""
    import numpy as np

    a = np.asarray(arr)
    perm = np.asarray(G1_MIRROR_JOINT_PERM, dtype=np.int64)
    sign = np.asarray(G1_MIRROR_JOINT_SIGN, dtype=a.dtype)
    return a[..., perm] * sign


def mirror_action_29_torch(action: Any) -> Any:
    """Mirror a ``(..., 29)`` PyTorch G1 joint action tensor across the XZ plane."""
    import torch

    perm = torch.tensor(G1_MIRROR_JOINT_PERM, dtype=torch.long, device=action.device)
    sign = torch.tensor(G1_MIRROR_JOINT_SIGN, dtype=action.dtype, device=action.device)
    return action[..., perm] * sign


def mirror_coupled_state_84_torch(state: Any) -> Any:
    """Mirror a ``(..., 84)`` CarryBoxUnified coupled robot+box state tensor across the XZ plane."""
    import torch

    out = state.clone()
    # Robot root pos (0:3) & quat (3:7)
    out[..., 1] = -state[..., 1]
    out[..., 4] = -state[..., 4]
    out[..., 6] = -state[..., 6]
    # Robot joint pos (7:36)
    out[..., 7:36] = mirror_action_29_torch(state[..., 7:36])
    # Robot root lin vel w (36:39) & ang vel b (39:42)
    out[..., 37] = -state[..., 37]
    out[..., 39] = -state[..., 39]
    out[..., 41] = -state[..., 41]
    # Robot joint vel (42:71)
    out[..., 42:71] = mirror_action_29_torch(state[..., 42:71])
    # Box pos (71:74) & quat (74:78) — preserves upright +Z, no face flipping
    out[..., 72] = -state[..., 72]
    out[..., 75] = -state[..., 75]
    out[..., 77] = -state[..., 77]
    # Box lin vel w (78:81) & ang vel b (81:84)
    out[..., 79] = -state[..., 79]
    out[..., 81] = -state[..., 81]
    out[..., 83] = -state[..., 83]
    return out


def mirror_synthesized_clip(
    clip: SynthesizedClip,
    *,
    new_clip_name: str | None = None,
    dt: float = 0.02,
) -> SynthesizedClip:
    """Create an exact DiPLO-style XZ-plane bilateral mirror twin of a ``SynthesizedClip``.

    Recomputes exact 14-body FK from mirrored ``(root_pos, root_quat, joint_pos)`` and
    sign-continuous finite-difference velocities so the exported trajectory is 100%
    kinematically self-consistent, while keeping the 6-identical-face box upright (no flipping).
    """
    T = len(clip.joint_pos)
    m_name = new_clip_name if new_clip_name is not None else f"{clip.clip_name}_mirror"

    joint_pos_m: list[list[float]] = []
    body_pos_m: list[list[tuple[float, float, float]]] = []
    body_quat_m: list[list[tuple[float, float, float, float]]] = []
    obj_pos_m: list[tuple[float, float, float]] = []
    obj_quat_m: list[tuple[float, float, float, float]] = []
    feasible_count = 0

    for t in range(T):
        rp_m = mirror_pos_xz(clip.body_pos_w[t][0])
        rq_m = mirror_quat_xz(clip.body_quat_w[t][0])
        jp_m = mirror_joint_vec(clip.joint_pos[t])
        fk_m = g1_forward_kinematics(rp_m, rq_m, jp_m)

        # Enforce exact zero floor drift if tiny floating-point asymmetry (< 0.1 mm) exists
        min_sole = min(fk_m.left_foot_sole_z, fk_m.right_foot_sole_z)
        if abs(min_sole) > 1e-6:
            rp_m = (rp_m[0], rp_m[1], rp_m[2] - min_sole)
            fk_m = g1_forward_kinematics(rp_m, rq_m, jp_m)

        ok, _ = check_kinematic_feasibility(
            root_pos_w=rp_m,
            root_quat_w=rq_m,
            joint_pos=jp_m,
            fk=fk_m,
            box_spec=clip.box_spec,
        )
        if ok:
            feasible_count += 1

        joint_pos_m.append(jp_m)
        body_pos_m.append(fk_m.body_pos_w)
        body_quat_m.append(fk_m.body_quat_w)
        obj_pos_m.append(mirror_pos_xz(clip.obj_pos_w[t]))
        obj_quat_m.append(mirror_quat_xz(clip.obj_quat_w[t]))

    # Recompute exact sign-continuous finite-difference velocities at 50 Hz
    joint_vel_m: list[list[float]] = []
    for i in range(T):
        i0 = max(0, i - 1)
        i1 = min(T - 1, i + 1)
        h = dt if (i == 0 or i == T - 1) else 2.0 * dt
        joint_vel_m.append([(joint_pos_m[i1][j] - joint_pos_m[i0][j]) / h for j in range(NUM_JOINTS)])

    body_lin_vel_m: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * NUM_TRACKED_BODIES for _ in range(T)]
    body_ang_vel_m: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * NUM_TRACKED_BODIES for _ in range(T)]
    for b in range(NUM_TRACKED_BODIES):
        b_pos = [body_pos_m[t][b] for t in range(T)]
        b_quat = ensure_quat_continuity([body_quat_m[t][b] for t in range(T)])
        for t in range(T):
            body_quat_m[t][b] = b_quat[t]
        b_lv = _finite_diff_vec(b_pos, dt)
        b_av = _finite_diff_angvel(b_quat, dt)
        for t in range(T):
            body_lin_vel_m[t][b] = b_lv[t]
            body_ang_vel_m[t][b] = b_av[t]

    obj_quat_m = ensure_quat_continuity(obj_quat_m)
    obj_lin_vel_m = _finite_diff_vec(obj_pos_m, dt)
    obj_ang_vel_m = _finite_diff_angvel(obj_quat_m, dt)

    meta = dict(clip.metadata)
    meta["mirrored"] = True
    meta["mirror_axis"] = "xz_plane_y_negate"
    meta["box_face_flip"] = False
    meta["mirror_source_clip"] = clip.clip_name
    for _neg_k in ("carry_lateral_m", "box_yaw_rad", "approach_lateral_m", "robot_init_yaw_offset_rad", "target_yaw_delta_rad"):
        if _neg_k in meta:
            meta[_neg_k] = -float(meta[_neg_k])

    return SynthesizedClip(
        clip_name=m_name,
        split=clip.split,
        parent_id=clip.parent_id,
        box_spec=clip.box_spec,
        joint_pos=joint_pos_m,
        joint_vel=joint_vel_m,
        body_pos_w=body_pos_m,
        body_quat_w=body_quat_m,
        body_lin_vel_w=body_lin_vel_m,
        body_ang_vel_w=body_ang_vel_m,
        obj_pos_w=obj_pos_m,
        obj_quat_w=obj_quat_m,
        obj_lin_vel_w=obj_lin_vel_m,
        obj_ang_vel_w=obj_ang_vel_m,
        contact_labels=list(clip.contact_labels),
        phase_ids=list(clip.phase_ids),
        provenance_ids=list(clip.provenance_ids),
        fixed_target_pos=mirror_pos_xz(clip.fixed_target_pos),
        fixed_target_quat=mirror_quat_xz(clip.fixed_target_quat),
        source_start_frame=clip.source_start_frame,
        feasible_ratio=feasible_count / max(1, T),
        metadata=meta,
    )


def mirror_clip_dir(
    src_clip_dir: Path | str,
    dst_clip_dir: Path | str,
    *,
    new_clip_name: str | None = None,
) -> dict[str, Any]:
    """Mirror an existing exported SUGAR ``data_*`` clip folder on disk (no box face-flipping).

    Works on both ``CarryBoxUnified`` and legacy SUGAR ``CarryBox`` clips containing
    ``robot_50hz.npz``, ``obj_motion_global_50hz.pkl``, ``contact_labels_50hz.npy``, and
    optional ``phase_meta_50hz.npz`` / ``clip_meta.json``.
    """
    import numpy as np

    src = Path(src_clip_dir)
    dst = Path(dst_clip_dir)
    dst.mkdir(parents=True, exist_ok=True)
    m_name = new_clip_name if new_clip_name is not None else dst.name

    with np.load(src / "robot_50hz.npz", allow_pickle=True) as f:
        jp = np.asarray(f["joint_pos"], dtype=np.float32)
        jv = np.asarray(f["joint_vel"], dtype=np.float32)
        bp = np.asarray(f["body_pos_w"], dtype=np.float32)
        bq = np.asarray(f["body_quat_w"], dtype=np.float32)
        blv = np.asarray(f["body_lin_vel_w"], dtype=np.float32)
        bav = np.asarray(f["body_ang_vel_w"], dtype=np.float32)
        src_start = int(f["source_start_frame"]) if "source_start_frame" in f else 0

    T = int(jp.shape[0])
    jp_m = mirror_joint_array_np(jp).astype(np.float32)
    jv_m = mirror_joint_array_np(jv).astype(np.float32)

    b_perm = np.asarray(G1_MIRROR_BODY_PERM, dtype=np.int64)
    bp_m = bp[:, b_perm, :].copy()
    bp_m[:, :, 1] *= -1.0
    bq_m = bq[:, b_perm, :].copy()
    bq_m[:, :, 1] *= -1.0
    bq_m[:, :, 3] *= -1.0
    blv_m = blv[:, b_perm, :].copy()
    blv_m[:, :, 1] *= -1.0
    bav_m = bav[:, b_perm, :].copy()
    bav_m[:, :, 0] *= -1.0
    bav_m[:, :, 2] *= -1.0

    # Recompute exact FK for G1 29-DoF clips so body_pos/quat match joint_pos to machine precision
    if jp_m.shape[1] == NUM_JOINTS and bp_m.shape[1] == NUM_TRACKED_BODIES:
        for t in range(T):
            rp_t = (float(bp_m[t, 0, 0]), float(bp_m[t, 0, 1]), float(bp_m[t, 0, 2]))
            rq_t = (float(bq_m[t, 0, 0]), float(bq_m[t, 0, 1]), float(bq_m[t, 0, 2]), float(bq_m[t, 0, 3]))
            fk_t = g1_forward_kinematics(rp_t, rq_t, jp_m[t].tolist())
            bp_m[t] = np.asarray(fk_t.body_pos_w, dtype=np.float32)
            bq_m[t] = np.asarray(fk_t.body_quat_w, dtype=np.float32)

    np.savez(
        dst / "robot_50hz.npz",
        joint_pos=jp_m,
        joint_vel=jv_m,
        body_pos_w=bp_m,
        body_quat_w=bq_m,
        body_lin_vel_w=blv_m,
        body_ang_vel_w=bav_m,
        source_start_frame=np.int64(src_start),
    )

    with (src / "obj_motion_global_50hz.pkl").open("rb") as f:
        obj = pickle.load(f)
    obj_trans_m = np.asarray(obj["obj_trans"], dtype=np.float32).copy()
    obj_trans_m[:, 1] *= -1.0
    obj_rot_m = mirror_rotmat_xz(obj["obj_rot"])
    obj_lv_m = np.asarray(obj["obj_lin_vel"], dtype=np.float32).copy()
    obj_lv_m[:, 1] *= -1.0
    obj_av_m = np.asarray(obj["obj_ang_vel"], dtype=np.float32).copy()
    obj_av_m[:, 0] *= -1.0
    obj_av_m[:, 2] *= -1.0
    with (dst / "obj_motion_global_50hz.pkl").open("wb") as f:
        pickle.dump(
            {
                "obj_trans": obj_trans_m,
                "obj_rot": obj_rot_m,
                "obj_lin_vel": obj_lv_m,
                "obj_ang_vel": obj_av_m,
            },
            f,
        )

    contact = np.load(src / "contact_labels_50hz.npy")
    np.save(dst / "contact_labels_50hz.npy", np.asarray(contact, dtype=np.bool_))

    pm_src = src / "phase_meta_50hz.npz"
    if pm_src.is_file():
        with np.load(pm_src, allow_pickle=True) as pm:
            pm_dict = {k: pm[k] for k in pm.files}
        if "fixed_target_pos" in pm_dict:
            tp = np.asarray(pm_dict["fixed_target_pos"], dtype=np.float32).copy()
            tp[1] *= -1.0
            pm_dict["fixed_target_pos"] = tp
        if "fixed_target_quat" in pm_dict:
            tq = np.asarray(pm_dict["fixed_target_quat"], dtype=np.float32).copy()
            tq[1] *= -1.0
            tq[3] *= -1.0
            pm_dict["fixed_target_quat"] = tq
        pm_dict["source_motion_name"] = np.asarray(m_name)
        pm_dict["mirrored"] = np.bool_(True)
        pm_dict["mirror_source_clip"] = np.asarray(src.name)
        np.savez(dst / "phase_meta_50hz.npz", **pm_dict)

    (dst / "source_motion_name.txt").write_text(f"{m_name}\n", encoding="utf-8")

    meta_out: dict[str, Any] = {
        "clip_name": m_name,
        "num_frames": T,
        "mirrored": True,
        "mirror_axis": "xz_plane_y_negate",
        "box_face_flip": False,
        "mirror_source_clip": src.name,
    }
    meta_src = src / "clip_meta.json"
    if meta_src.is_file():
        orig_meta = json.loads(meta_src.read_text(encoding="utf-8"))
        meta_out = dict(orig_meta)
        meta_out["clip_name"] = m_name
        meta_out["mirrored"] = True
        meta_out["mirror_axis"] = "xz_plane_y_negate"
        meta_out["box_face_flip"] = False
        meta_out["mirror_source_clip"] = src.name
        if "fixed_target_pos" in meta_out and len(meta_out["fixed_target_pos"]) == 3:
            ftp = list(meta_out["fixed_target_pos"])
            ftp[1] = -float(ftp[1])
            meta_out["fixed_target_pos"] = ftp
        if "fixed_target_quat" in meta_out and len(meta_out["fixed_target_quat"]) == 4:
            ftq = list(meta_out["fixed_target_quat"])
            ftq[1] = -float(ftq[1])
            ftq[3] = -float(ftq[3])
            meta_out["fixed_target_quat"] = ftq
        if "carry_lateral_m" in meta_out:
            meta_out["carry_lateral_m"] = -float(meta_out["carry_lateral_m"])
        if "box_yaw_rad" in meta_out:
            meta_out["box_yaw_rad"] = -float(meta_out["box_yaw_rad"])
    (dst / "clip_meta.json").write_text(json.dumps(meta_out, indent=2, sort_keys=True), encoding="utf-8")
    return meta_out
