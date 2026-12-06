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
    g1_29dof_fk,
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
    """Exact differentiable 14-body G1 forward kinematics from root pose + 29 SDK joints.

    Delegates to ``dynamics.g1_29dof_fk`` (exact Unitree G1 29-DoF XML/URDF offsets and
    static body quaternions, verified against MuJoCo ``mj_kinematics`` to < 1e-5 m).

    Returns:
        ``(body_pos_w[B, 14, 3], body_quat_w[B, 14, 4])`` ordered by ``TRACKED_BODY_NAMES``.
    """
    fk = g1_29dof_fk(root_pos_w, root_quat_w, joint_pos)
    return fk.tracked_pos_w, fk.tracked_quat_w


class ObsRebuilder(nn.Module):
    """Differentiable 890-dim Refiner privileged observation builder."""

    def __init__(
        self,
        default_joint_pos: torch.Tensor | list[float] | None = None,
        future_frames: int = FUTURE_FRAMES,
        sdk_to_sim_idx: torch.Tensor | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.future_frames = int(future_frames)
        djp = DEFAULT_JOINT_POS_LIST if default_joint_pos is None else default_joint_pos
        self.register_buffer("default_joint_pos", torch.as_tensor(djp, dtype=torch.float32))
        self.sdk_to_sim_idx: torch.Tensor | None = None
        if sdk_to_sim_idx is not None:
            self.set_sdk_to_sim_idx(sdk_to_sim_idx)

    def set_sdk_to_sim_idx(self, sdk_to_sim_idx: torch.Tensor | list[int] | None) -> None:
        if sdk_to_sim_idx is None:
            self.sdk_to_sim_idx = None
        else:
            self.sdk_to_sim_idx = torch.as_tensor(sdk_to_sim_idx, dtype=torch.long, device=self.default_joint_pos.device)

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
        sim_idx = self.sdk_to_sim_idx.to(device=state.device) if self.sdk_to_sim_idx is not None else None
        if sim_idx is not None:
            jpv_future = torch.cat([future_ref.joint_pos[..., sim_idx], future_ref.joint_vel[..., sim_idx]], dim=-1).reshape(B, -1)
        else:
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

        # 12 & 13 & 14. joint_pos_rel / joint_vel_rel / last_action (ordered to match policy / IsaacLab)
        joint_pos_rel = (joint_pos - djp)[..., sim_idx] if sim_idx is not None else (joint_pos - djp)
        joint_vel_rel = joint_vel[..., sim_idx] if sim_idx is not None else joint_vel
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
