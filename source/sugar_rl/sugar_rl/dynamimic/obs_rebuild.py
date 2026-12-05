"""Exact 890-dim Refiner privileged observation rebuilder for DynaMimic.

Reconstructs SUGAR's ``BaseObservationsCfg.PrivilegedCfg`` (890 dims) purely in
PyTorch (zero ``isaaclab``/``omni`` imports) so both imagined DynaMimic world-model
rollouts and offline MuJoCo verification produce bit-consistent observations.

Exact field order (verified against ``base_refiner_env_cfg.py`` & ``observations.py``):
 1. ``joint_pos_vel_future``      (8 * 58 = 464)
 2. ``motion_anchor_pos_b_future``(8 * 3  =  24)  -- future ref anchor in CURRENT robot anchor frame
 3. ``motion_anchor_ori_b_future``(8 * 6  =  48)  -- first 2 cols of R in CURRENT robot anchor frame
 4. ``ref_obj_pos_b_future``      (8 * 3  =  24)  -- future ref obj pos in CURRENT OBJECT frame (obj_motion_pos_future)
 5. ``ref_obj_ori_b_future``      (8 * 6  =  48)  -- future ref obj ori in CURRENT OBJECT frame (obj_motion_ori_future)
 6. ``ref_obj_lin_vel_b_future``  (8 * 3  =  24)  -- future ref obj lin vel in CURRENT robot anchor frame
 7. ``ref_obj_ang_vel_b_future``  (8 * 3  =  24)  -- future ref obj ang vel in CURRENT robot anchor frame
 8. ``body_pos``                  (14 * 3 =  42)  -- 14 tracked bodies in CURRENT robot anchor frame
 9. ``body_ori``                  (14 * 6 =  84)  -- 14 tracked bodies (2-col R) in CURRENT robot anchor frame
10. ``base_lin_vel``              (3)             -- pelvis lin vel in pelvis frame
11. ``base_ang_vel``              (3)             -- pelvis ang vel in pelvis frame
12. ``joint_pos``                 (29)            -- joint_pos - default_joint_pos
13. ``joint_vel``                 (29)            -- joint_vel - default_joint_vel (0)
14. ``actions``                   (29)            -- last_action
15. ``obj_pos_b``                 (3)             -- current obj pos in CURRENT robot anchor frame
16. ``obj_ori_b``                 (6)             -- current obj ori (2-col R) in CURRENT robot anchor frame
17. ``obj_lin_vel_b``             (3)             -- current obj lin vel in CURRENT robot anchor frame
18. ``obj_ang_vel_b``             (3)             -- current obj ang vel in CURRENT robot anchor frame
Total: 890 dims.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from sugar_rl.dynamimic.dynamics import (
    quat_apply,
    quat_apply_inv,
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_to_rotmat,
)
from sugar_rl.dynamimic.names import (
    ANCHOR_BODY_NAME,
    COUPLED_STATE_DIM,
    DEFAULT_JOINT_POS_LIST,
    FUTURE_FRAMES,
    NUM_JOINTS,
    NUM_TRACKED_BODIES,
    REFINER_OBS_DIM,
    TRACKED_BODY_NAMES,
)

ANCHOR_TRACKED_INDEX: int = TRACKED_BODY_NAMES.index(ANCHOR_BODY_NAME)

REFINER_FIELD_SPECS: tuple[tuple[str, int], ...] = (
    ("joint_pos_vel_future", FUTURE_FRAMES * NUM_JOINTS * 2),
    ("motion_anchor_pos_b_future", FUTURE_FRAMES * 3),
    ("motion_anchor_ori_b_future", FUTURE_FRAMES * 6),
    ("ref_obj_pos_b_future", FUTURE_FRAMES * 3),
    ("ref_obj_ori_b_future", FUTURE_FRAMES * 6),
    ("ref_obj_lin_vel_b_future", FUTURE_FRAMES * 3),
    ("ref_obj_ang_vel_b_future", FUTURE_FRAMES * 3),
    ("body_pos", NUM_TRACKED_BODIES * 3),
    ("body_ori", NUM_TRACKED_BODIES * 6),
    ("base_lin_vel", 3),
    ("base_ang_vel", 3),
    ("joint_pos", NUM_JOINTS),
    ("joint_vel", NUM_JOINTS),
    ("actions", NUM_JOINTS),
    ("obj_pos_b", 3),
    ("obj_ori_b", 6),
    ("obj_lin_vel_b", 3),
    ("obj_ang_vel_b", 3),
)


def _build_slices(specs: tuple[tuple[str, int], ...]) -> dict[str, slice]:
    out: dict[str, slice] = {}
    offset = 0
    for name, dim in specs:
        out[name] = slice(offset, offset + dim)
        offset += dim
    return out


REFINER_OBS_SLICES: dict[str, slice] = _build_slices(REFINER_FIELD_SPECS)
assert sum(d for _, d in REFINER_FIELD_SPECS) == REFINER_OBS_DIM


def subtract_frame_transforms(
    t01: torch.Tensor,
    q01: torch.Tensor,
    t02: torch.Tensor,
    q02: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch exact equivalent of ``isaaclab.utils.math.subtract_frame_transforms``."""
    q01_n = quat_normalize(q01)
    q02_n = quat_normalize(q02)
    q12 = quat_mul(quat_conj(q01_n), q02_n)
    t12 = quat_apply_inv(q01_n, t02 - t01)
    return t12, q12


def quat_to_rot6d(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Return first two columns of rotation matrix flattened row-major (exact SUGAR convention)."""
    mat = quat_to_rotmat(q_wxyz)
    return mat[..., :2].reshape(*q_wxyz.shape[:-1], 6)


def _axis_angle_quat(axis_idx: int, angle: torch.Tensor) -> torch.Tensor:
    """Create unit quaternion ``(w, x, y, z)`` for rotation around principal axis 0/1/2."""
    half = 0.5 * angle
    c = torch.cos(half)
    s = torch.sin(half)
    z = torch.zeros_like(c)
    if axis_idx == 0:
        return torch.stack([c, s, z, z], dim=-1)
    if axis_idx == 1:
        return torch.stack([c, z, s, z], dim=-1)
    return torch.stack([c, z, z, s], dim=-1)


@dataclass
class RefinerFutureRef:
    """Batched ``FUTURE_FRAMES=8`` reference tensors for Refiner privileged observations."""

    joint_pos: torch.Tensor       # (B, F, 29)
    joint_vel: torch.Tensor       # (B, F, 29)
    anchor_pos_w: torch.Tensor    # (B, F, 3)  already includes env_origins if any
    anchor_quat_w: torch.Tensor   # (B, F, 4)
    obj_pos_w: torch.Tensor       # (B, F, 3)  already includes env_origins if any
    obj_quat_w: torch.Tensor      # (B, F, 4)
    obj_lin_vel_w: torch.Tensor   # (B, F, 3)
    obj_ang_vel_w: torch.Tensor   # (B, F, 3)

    def to(self, device: torch.device | str) -> "RefinerFutureRef":
        return RefinerFutureRef(
            joint_pos=self.joint_pos.to(device),
            joint_vel=self.joint_vel.to(device),
            anchor_pos_w=self.anchor_pos_w.to(device),
            anchor_quat_w=self.anchor_quat_w.to(device),
            obj_pos_w=self.obj_pos_w.to(device),
            obj_quat_w=self.obj_quat_w.to(device),
            obj_lin_vel_w=self.obj_lin_vel_w.to(device),
            obj_ang_vel_w=self.obj_ang_vel_w.to(device),
        )


def differentiable_g1_tracked_fk(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    joint_pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 14-body G1 forward kinematics from root pose + 29 SDK joints.

    Used during imagined world-model BPTT rollouts when PhysX/MuJoCo body transforms
    are not queried. Link offsets match the Unitree G1 29-DoF URDF kinematic tree.

    Returns:
        ``(body_pos_w[B, 14, 3], body_quat_w[B, 14, 4])`` ordered by ``TRACKED_BODY_NAMES``.
    """
    B = root_pos_w.shape[0]
    device = root_pos_w.device
    dtype = root_pos_w.dtype
    q = joint_pos
    rq = quat_normalize(root_quat_w)

    def _vec(x: float, y: float, z: float) -> torch.Tensor:
        return torch.tensor([x, y, z], device=device, dtype=dtype).expand(B, 3)

    def _compose(p_parent: torch.Tensor, q_parent: torch.Tensor, offset: torch.Tensor, q_local: torch.Tensor):
        p_child = p_parent + quat_apply(q_parent, offset)
        q_child = quat_mul(q_parent, q_local)
        return p_child, q_child

    # 0: pelvis
    p_pelvis, q_pelvis = root_pos_w, rq

    # Left leg: hip_pitch(0), hip_roll(1), hip_yaw(2), knee(3), ankle_pitch(4), ankle_roll(5)
    p_lhp, q_lhp = _compose(p_pelvis, q_pelvis, _vec(0.0, 0.06445, -0.1027), _axis_angle_quat(1, q[:, 0]))
    p_lhr, q_lhr = _compose(p_lhp, q_lhp, _vec(0.0, 0.052, -0.0305), _axis_angle_quat(0, q[:, 1]))
    p_lhy, q_lhy = _compose(p_lhr, q_lhr, _vec(0.025, 0.0, -0.124), _axis_angle_quat(2, q[:, 2]))
    p_lk, q_lk = _compose(p_lhy, q_lhy, _vec(-0.078, 0.0, -0.177), _axis_angle_quat(1, q[:, 3]))
    p_lap, q_lap = _compose(p_lk, q_lk, _vec(0.0, 0.0, -0.300), _axis_angle_quat(1, q[:, 4]))
    p_lar, q_lar = _compose(p_lap, q_lap, _vec(0.0, 0.0, -0.0175), _axis_angle_quat(0, q[:, 5]))

    # Right leg: hip_pitch(6), hip_roll(7), hip_yaw(8), knee(9), ankle_pitch(10), ankle_roll(11)
    p_rhp, q_rhp = _compose(p_pelvis, q_pelvis, _vec(0.0, -0.06445, -0.1027), _axis_angle_quat(1, q[:, 6]))
    p_rhr, q_rhr = _compose(p_rhp, q_rhp, _vec(0.0, -0.052, -0.0305), _axis_angle_quat(0, q[:, 7]))
    p_rhy, q_rhy = _compose(p_rhr, q_rhr, _vec(0.025, 0.0, -0.124), _axis_angle_quat(2, q[:, 8]))
    p_rk, q_rk = _compose(p_rhy, q_rhy, _vec(-0.078, 0.0, -0.177), _axis_angle_quat(1, q[:, 9]))
    p_rap, q_rap = _compose(p_rk, q_rk, _vec(0.0, 0.0, -0.300), _axis_angle_quat(1, q[:, 10]))
    p_rar, q_rar = _compose(p_rap, q_rap, _vec(0.0, 0.0, -0.0175), _axis_angle_quat(0, q[:, 11]))

    # Waist -> torso_link: waist_yaw(12), waist_roll(13), waist_pitch(14)
    p_wy, q_wy = _compose(p_pelvis, q_pelvis, _vec(0.0, 0.0, 0.0), _axis_angle_quat(2, q[:, 12]))
    p_wr, q_wr = _compose(p_wy, q_wy, _vec(-0.00396, 0.0, 0.044), _axis_angle_quat(0, q[:, 13]))
    p_torso, q_torso = _compose(p_wr, q_wr, _vec(0.0, 0.0, 0.0), _axis_angle_quat(1, q[:, 14]))

    # Left arm: shoulder_pitch(15), shoulder_roll(16), shoulder_yaw(17), elbow(18), wrist_roll(19), wrist_pitch(20), wrist_yaw(21)
    p_lsp, q_lsp = _compose(p_torso, q_torso, _vec(0.00395, 0.10022, 0.24778), _axis_angle_quat(1, q[:, 15]))
    p_lsr, q_lsr = _compose(p_lsp, q_lsp, _vec(0.0, 0.038, -0.01383), _axis_angle_quat(0, q[:, 16]))
    p_lsy, q_lsy = _compose(p_lsr, q_lsr, _vec(0.0, 0.00624, -0.1032), _axis_angle_quat(2, q[:, 17]))
    p_le, q_le = _compose(p_lsy, q_lsy, _vec(0.01578, 0.0, -0.08052), _axis_angle_quat(1, q[:, 18]))
    p_lwr, q_lwr = _compose(p_le, q_le, _vec(0.100, 0.00189, -0.010), _axis_angle_quat(0, q[:, 19]))
    p_lwp, q_lwp = _compose(p_lwr, q_lwr, _vec(0.038, 0.0, 0.0), _axis_angle_quat(1, q[:, 20]))
    p_lwy, q_lwy = _compose(p_lwp, q_lwp, _vec(0.046, 0.0, 0.0), _axis_angle_quat(2, q[:, 21]))

    # Right arm: shoulder_pitch(22), shoulder_roll(23), shoulder_yaw(24), elbow(25), wrist_roll(26), wrist_pitch(27), wrist_yaw(28)
    p_rsp, q_rsp = _compose(p_torso, q_torso, _vec(0.00395, -0.10022, 0.24778), _axis_angle_quat(1, q[:, 22]))
    p_rsr, q_rsr = _compose(p_rsp, q_rsp, _vec(0.0, -0.038, -0.01383), _axis_angle_quat(0, q[:, 23]))
    p_rsy, q_rsy = _compose(p_rsr, q_rsr, _vec(0.0, -0.00624, -0.1032), _axis_angle_quat(2, q[:, 24]))
    p_re, q_re = _compose(p_rsy, q_rsy, _vec(0.01578, 0.0, -0.08052), _axis_angle_quat(1, q[:, 25]))
    p_rwr, q_rwr = _compose(p_re, q_re, _vec(0.100, -0.00189, -0.010), _axis_angle_quat(0, q[:, 26]))
    p_rwp, q_rwp = _compose(p_rwr, q_rwr, _vec(0.038, 0.0, 0.0), _axis_angle_quat(1, q[:, 27]))
    p_rwy, q_rwy = _compose(p_rwp, q_rwp, _vec(0.046, 0.0, 0.0), _axis_angle_quat(2, q[:, 28]))

    body_pos = torch.stack(
        [
            p_pelvis, p_lhr, p_lk, p_lar,
            p_rhr, p_rk, p_rar, p_torso,
            p_lsr, p_le, p_lwy,
            p_rsr, p_re, p_rwy,
        ],
        dim=1,
    )
    body_quat = torch.stack(
        [
            q_pelvis, q_lhr, q_lk, q_lar,
            q_rhr, q_rk, q_rar, q_torso,
            q_lsr, q_le, q_lwy,
            q_rsr, q_re, q_rwy,
        ],
        dim=1,
    )
    return body_pos, quat_normalize(body_quat)


class ObsRebuilder(nn.Module):
    """Differentiable 890-dim Refiner privileged observation builder."""

    def __init__(
        self,
        default_joint_pos: torch.Tensor | list[float] | None = None,
        future_frames: int = FUTURE_FRAMES,
    ) -> None:
        super().__init__()
        self.future_frames = int(future_frames)
        djp = DEFAULT_JOINT_POS_LIST if default_joint_pos is None else default_joint_pos
        self.register_buffer("default_joint_pos", torch.as_tensor(djp, dtype=torch.float32))

    def rebuild_fields(
        self,
        state: torch.Tensor,
        future_ref: RefinerFutureRef,
        last_action: torch.Tensor,
        body_pos_w: torch.Tensor | None = None,
        body_quat_w: torch.Tensor | None = None,
        anchor_pos_w: torch.Tensor | None = None,
        anchor_quat_w: torch.Tensor | None = None,
        default_joint_pos: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute all 18 Refiner observation fields in exact SUGAR definitions."""
        if state.shape[-1] != COUPLED_STATE_DIM:
            raise ValueError(f"Expected coupled state dim {COUPLED_STATE_DIM}, got {state.shape[-1]}")

        B = state.shape[0]
        F = future_ref.joint_pos.shape[1]

        root_pos_w = state[:, 0:3]
        root_quat_w = quat_normalize(state[:, 3:7])
        joint_pos = state[:, 7:36]
        root_lin_vel_w = state[:, 36:39]
        root_ang_vel_w = state[:, 39:42]
        joint_vel = state[:, 42:71]
        obj_pos_w = state[:, 71:74]
        obj_quat_w = quat_normalize(state[:, 74:78])
        obj_lin_vel_w = state[:, 78:81]
        obj_ang_vel_w = state[:, 81:84]

        if body_pos_w is None or body_quat_w is None:
            fk_pos, fk_quat = differentiable_g1_tracked_fk(root_pos_w, root_quat_w, joint_pos)
            body_pos_w = fk_pos if body_pos_w is None else body_pos_w
            body_quat_w = fk_quat if body_quat_w is None else body_quat_w

        if anchor_pos_w is None:
            anchor_pos_w = body_pos_w[:, ANCHOR_TRACKED_INDEX]
        if anchor_quat_w is None:
            anchor_quat_w = body_quat_w[:, ANCHOR_TRACKED_INDEX]
        anchor_quat_w = quat_normalize(anchor_quat_w)

        djp = self.default_joint_pos.to(device=state.device, dtype=state.dtype)
        if default_joint_pos is not None:
            djp = default_joint_pos.to(device=state.device, dtype=state.dtype)

        # 1. joint_pos_vel_future: (B, F, 58) -> (B, F*58)
        jpv_future = torch.cat([future_ref.joint_pos, future_ref.joint_vel], dim=-1).reshape(B, -1)

        # 2 & 3. motion_anchor_pos_b_future / motion_anchor_ori_b_future (in CURRENT robot anchor frame)
        anc_pos_exp = anchor_pos_w.unsqueeze(1).expand(B, F, 3)
        anc_quat_exp = anchor_quat_w.unsqueeze(1).expand(B, F, 4)
        ma_pos_b, ma_ori_b = subtract_frame_transforms(
            anc_pos_exp.reshape(-1, 3),
            anc_quat_exp.reshape(-1, 4),
            future_ref.anchor_pos_w.reshape(-1, 3),
            future_ref.anchor_quat_w.reshape(-1, 4),
        )
        motion_anchor_pos_b_future = ma_pos_b.reshape(B, F * 3)
        motion_anchor_ori_b_future = quat_to_rot6d(ma_ori_b).reshape(B, F * 6)

        # 4 & 5. ref_obj_pos_b_future / ref_obj_ori_b_future (EXACT SUGAR: obj_motion_pos/ori_future -> CURRENT OBJ frame!)
        obj_pos_exp = obj_pos_w.unsqueeze(1).expand(B, F, 3)
        obj_quat_exp = obj_quat_w.unsqueeze(1).expand(B, F, 4)
        ro_pos_o, ro_ori_o = subtract_frame_transforms(
            obj_pos_exp.reshape(-1, 3),
            obj_quat_exp.reshape(-1, 4),
            future_ref.obj_pos_w.reshape(-1, 3),
            future_ref.obj_quat_w.reshape(-1, 4),
        )
        ref_obj_pos_b_future = ro_pos_o.reshape(B, F * 3)
        ref_obj_ori_b_future = quat_to_rot6d(ro_ori_o).reshape(B, F * 6)

        # 6 & 7. ref_obj_lin_vel_b_future / ref_obj_ang_vel_b_future (in CURRENT robot anchor frame)
        ro_lv_b = quat_apply_inv(anc_quat_exp.reshape(-1, 4), future_ref.obj_lin_vel_w.reshape(-1, 3))
        ro_av_b = quat_apply_inv(anc_quat_exp.reshape(-1, 4), future_ref.obj_ang_vel_w.reshape(-1, 3))
        ref_obj_lin_vel_b_future = ro_lv_b.reshape(B, F * 3)
        ref_obj_ang_vel_b_future = ro_av_b.reshape(B, F * 3)

        # 8 & 9. body_pos / body_ori (14 tracked bodies in CURRENT robot anchor frame)
        nb = body_pos_w.shape[1]
        anc_pos_nb = anchor_pos_w.unsqueeze(1).expand(B, nb, 3)
        anc_quat_nb = anchor_quat_w.unsqueeze(1).expand(B, nb, 4)
        bp_b, bo_b = subtract_frame_transforms(anc_pos_nb, anc_quat_nb, body_pos_w, body_quat_w)
        body_pos_flat = bp_b.reshape(B, nb * 3)
        body_ori_flat = quat_to_rot6d(bo_b).reshape(B, nb * 6)

        # 10 & 11. base_lin_vel / base_ang_vel (pelvis velocities in pelvis frame)
        base_lin_vel_b = quat_apply_inv(root_quat_w, root_lin_vel_w)
        base_ang_vel_b = quat_apply_inv(root_quat_w, root_ang_vel_w)

        # 12 & 13 & 14. joint_pos_rel / joint_vel_rel / last_action
        joint_pos_rel = joint_pos - djp
        joint_vel_rel = joint_vel
        actions = last_action

        # 15 & 16 & 17 & 18. Current object pose & velocities in CURRENT robot anchor frame
        cur_obj_pos_b, cur_obj_ori_b = subtract_frame_transforms(
            anchor_pos_w, anchor_quat_w, obj_pos_w, obj_quat_w
        )
        cur_obj_ori_b_6d = quat_to_rot6d(cur_obj_ori_b)
        cur_obj_lin_vel_b = quat_apply_inv(anchor_quat_w, obj_lin_vel_w)
        cur_obj_ang_vel_b = quat_apply_inv(anchor_quat_w, obj_ang_vel_w)

        return {
            "joint_pos_vel_future": jpv_future,
            "motion_anchor_pos_b_future": motion_anchor_pos_b_future,
            "motion_anchor_ori_b_future": motion_anchor_ori_b_future,
            "ref_obj_pos_b_future": ref_obj_pos_b_future,
            "ref_obj_ori_b_future": ref_obj_ori_b_future,
            "ref_obj_lin_vel_b_future": ref_obj_lin_vel_b_future,
            "ref_obj_ang_vel_b_future": ref_obj_ang_vel_b_future,
            "body_pos": body_pos_flat,
            "body_ori": body_ori_flat,
            "base_lin_vel": base_lin_vel_b,
            "base_ang_vel": base_ang_vel_b,
            "joint_pos": joint_pos_rel,
            "joint_vel": joint_vel_rel,
            "actions": actions,
            "obj_pos_b": cur_obj_pos_b,
            "obj_ori_b": cur_obj_ori_b_6d,
            "obj_lin_vel_b": cur_obj_lin_vel_b,
            "obj_ang_vel_b": cur_obj_ang_vel_b,
        }

    def rebuild(
        self,
        state: torch.Tensor,
        future_ref: RefinerFutureRef,
        last_action: torch.Tensor,
        body_pos_w: torch.Tensor | None = None,
        body_quat_w: torch.Tensor | None = None,
        anchor_pos_w: torch.Tensor | None = None,
        anchor_quat_w: torch.Tensor | None = None,
        default_joint_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return concatenated ``[B, 890]`` Refiner privileged observation tensor."""
        fields = self.rebuild_fields(
            state=state,
            future_ref=future_ref,
            last_action=last_action,
            body_pos_w=body_pos_w,
            body_quat_w=body_quat_w,
            anchor_pos_w=anchor_pos_w,
            anchor_quat_w=anchor_quat_w,
            default_joint_pos=default_joint_pos,
        )
        obs = torch.cat([fields[name] for name, _ in REFINER_FIELD_SPECS], dim=-1)
        if obs.shape[-1] != REFINER_OBS_DIM:
            raise RuntimeError(f"Rebuilt Refiner obs dim {obs.shape[-1]} != {REFINER_OBS_DIM}")
        return obs

    forward = rebuild


def extract_refiner_field_slices(obs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Slice an ``[*, 890]`` Refiner observation tensor into its 18 named fields."""
    if obs.shape[-1] != REFINER_OBS_DIM:
        raise ValueError(f"Expected last dim {REFINER_OBS_DIM}, got {obs.shape[-1]}")
    return {name: obs[..., sl] for name, sl in REFINER_OBS_SLICES.items()}


def verify_obs_parity(
    rebuilt_obs: torch.Tensor,
    env_obs: torch.Tensor,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Field-by-field parity check between ``ObsRebuilder`` and live IsaacLab/MuJoCo obs."""
    rebuilt_fields = extract_refiner_field_slices(rebuilt_obs)
    env_fields = extract_refiner_field_slices(env_obs)
    per_field: dict[str, dict[str, float | bool]] = {}
    overall_max = 0.0
    all_passed = True
    for name, _ in REFINER_FIELD_SPECS:
        diff = (rebuilt_fields[name] - env_fields[name]).abs()
        max_err = float(diff.max().item()) if diff.numel() > 0 else 0.0
        mean_err = float(diff.mean().item()) if diff.numel() > 0 else 0.0
        passed = max_err <= atol
        per_field[name] = {"max_abs_err": max_err, "mean_abs_err": mean_err, "passed": passed}
        overall_max = max(overall_max, max_err)
        if not passed:
            all_passed = False
    return {
        "passed": all_passed,
        "atol": float(atol),
        "max_abs_err": overall_max,
        "obs_dim": REFINER_OBS_DIM,
        "per_field": per_field,
    }
