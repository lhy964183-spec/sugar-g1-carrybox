"""Coupled Human-Box DynaMimic differentiable world model (4 x 5 ms rigid-body substeps).

Implements Section 5 of ``dynamimic_g1_carrybox_optimization_design.md`` and R2 of
``dynamimic_g1_carrybox_colab_mujoco_full_plan.md``:
- 84-dim coupled state ``[q_r(36), v_r(35), x_b(7), v_b(6)]``
- 29-dim low-level action -> explicit saturated PD torque approximation
- Single forward pass predicting 4 x 5 ms substep contact parameters for 5 contact pairs
  (left/right foot-ground, left/right palm-box, box-ground 4 corners) + bounded 29-DoF joint residual
- Exact-zero cubic smooth distance gate ``1 - 3u^2 + 2u^3``, non-negative normal force,
  Coulomb friction cone projection, equal-and-opposite palm-box action-reaction,
  semi-implicit Euler + ``R_next = R * Exp(dt [omega_B]x)`` box integration
- ``world_contract`` checkpoint serialization including running normalizer ``mean/var/count``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sugar_rl.dynamimic.names import (
    BoxSpec,
    COUPLED_STATE_DIM,
    DEFAULT_ACTION_SCALE_LIST,
    DEFAULT_ARMATURE_LIST,
    DEFAULT_EFFORT_LIMIT_LIST,
    DEFAULT_JOINT_POS_LIST,
    DEFAULT_KD_LIST,
    DEFAULT_KP_LIST,
    DEFAULT_VELOCITY_LIMIT_LIST,
    GRAVITY_Z,
    NUM_CONTACT_PAIRS,
    NUM_JOINTS,
    SIM_DT,
    SUBSTEPS_PER_CTRL,
)


def smooth_zero_distance_gate(dist: torch.Tensor, d0: float = 0.0, d1: float = 0.025) -> torch.Tensor:
    """Exact-zero C1 smooth cubic gate: 1 for d <= d0, 0 strictly for d >= d1 (Section 5.2)."""
    denom = max(float(d1 - d0), 1e-6)
    u = torch.clamp((dist - d0) / denom, 0.0, 1.0)
    return 1.0 - 3.0 * (u * u) + 2.0 * (u * u * u)


def quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=eps)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q)
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([r00, r01, r02, r10, r11, r12, r20, r21, r22], dim=-1).reshape(*q.shape[:-1], 3, 3)


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    R = quat_to_rotmat(q)
    return torch.matmul(R, v.unsqueeze(-1)).squeeze(-1)


def quat_apply_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    R = quat_to_rotmat(q)
    return torch.matmul(R.transpose(-1, -2), v.unsqueeze(-1)).squeeze(-1)


def quat_integrate_body_omega(q_wxyz: torch.Tensor, omega_b: torch.Tensor, dt: float) -> torch.Tensor:
    """Right-multiply exponential map ``R_next = R * Exp(dt [omega_b]x)`` in quaternion form."""
    dtheta = omega_b * dt
    angle = torch.linalg.norm(dtheta, dim=-1, keepdim=True)
    half = 0.5 * angle
    # Taylor-safe sinc(half) = sin(half)/angle
    small = angle < 1e-5
    scale = torch.where(small, 0.5 - (angle * angle) / 48.0, torch.sin(half) / angle.clamp(min=1e-8))
    dq = torch.cat([torch.cos(half), dtheta * scale], dim=-1)
    return quat_normalize(quat_mul(q_wxyz, dq))


def rotation_geodesic_loss(q_pred: torch.Tensor, q_gt: torch.Tensor) -> torch.Tensor:
    """Sign-flip invariant SO(3) rotation error ``1 - |q_pred . q_gt|``."""
    dot = torch.sum(quat_normalize(q_pred) * quat_normalize(q_gt), dim=-1).abs().clamp(max=1.0)
    return (1.0 - dot).mean()


def _axis_angle_quat(axis_idx: int, angle: torch.Tensor) -> torch.Tensor:
    """Unit quaternion ``(w, x, y, z)`` for rotation around principal axis 0(X)/1(Y)/2(Z)."""
    half = 0.5 * angle
    c = torch.cos(half)
    s = torch.sin(half)
    z = torch.zeros_like(c)
    if axis_idx == 0:
        return torch.stack([c, s, z, z], dim=-1)
    if axis_idx == 1:
        return torch.stack([c, z, s, z], dim=-1)
    return torch.stack([c, z, z, s], dim=-1)


def _quat_axis_col(q_wxyz: torch.Tensor, axis_idx: int) -> torch.Tensor:
    """Extract column ``axis_idx`` of ``R(q)`` = world-frame unit axis of local X/Y/Z."""
    w, x, y, z = q_wxyz.unbind(-1)
    if axis_idx == 0:
        return torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)], dim=-1)
    if axis_idx == 1:
        return torch.stack([2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)], dim=-1)
    return torch.stack([2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)], dim=-1)


# Exact Unitree G1 29-DoF kinematic tree from descriptions/robots/g1/g1_29dof_rev_1_0.xml
# Each tuple: (parent_joint_idx_or_-1_for_pelvis, pos_xyz, static_quat_wxyz_or_None, axis_idx)
_G1_KINEMATIC_CHAIN: tuple[tuple[int, tuple[float, float, float], tuple[float, float, float, float] | None, int], ...] = (
    # Left leg: 0..5
    (-1, (0.0, 0.064452, -0.1027), None, 1),
    (0, (0.0, 0.052, -0.030465), (0.996179, 0.0, -0.0873386, 0.0), 0),
    (1, (0.025001, 0.0, -0.12412), None, 2),
    (2, (-0.078273, 0.0021489, -0.17734), (0.996179, 0.0, 0.0873386, 0.0), 1),
    (3, (0.0, -9.4445e-05, -0.30001), None, 1),
    (4, (0.0, 0.0, -0.017558), None, 0),
    # Right leg: 6..11
    (-1, (0.0, -0.064452, -0.1027), None, 1),
    (6, (0.0, -0.052, -0.030465), (0.996179, 0.0, -0.0873386, 0.0), 0),
    (7, (0.025001, 0.0, -0.12412), None, 2),
    (8, (-0.078273, -0.0021489, -0.17734), (0.996179, 0.0, 0.0873386, 0.0), 1),
    (9, (0.0, 9.4445e-05, -0.30001), None, 1),
    (10, (0.0, 0.0, -0.017558), None, 0),
    # Waist -> torso: 12..14
    (-1, (0.0, 0.0, 0.0), None, 2),
    (12, (-0.0039635, 0.0, 0.044), None, 0),
    (13, (0.0, 0.0, 0.0), None, 1),
    # Left arm: 15..21
    (14, (0.0039563, 0.10022, 0.24778), (0.990264, 0.139201, 1.38722e-05, -9.86868e-05), 1),
    (15, (0.0, 0.038, -0.013831), (0.990268, -0.139172, 0.0, 0.0), 0),
    (16, (0.0, 0.00624, -0.1032), None, 2),
    (17, (0.015783, 0.0, -0.080518), None, 1),
    (18, (0.1, 0.00188791, -0.01), None, 0),
    (19, (0.038, 0.0, 0.0), None, 1),
    (20, (0.046, 0.0, 0.0), None, 2),
    # Right arm: 22..28
    (14, (0.0039563, -0.10021, 0.24778), (0.990264, -0.139201, 1.38722e-05, 9.86868e-05), 1),
    (22, (0.0, -0.038, -0.013831), (0.990268, 0.139172, 0.0, 0.0), 0),
    (23, (0.0, -0.00624, -0.1032), None, 2),
    (24, (0.015783, 0.0, -0.080518), None, 1),
    (25, (0.1, -0.00188791, -0.01), None, 0),
    (26, (0.038, 0.0, 0.0), None, 1),
    (27, (0.046, 0.0, 0.0), None, 2),
)

# Contact end-effector offsets in parent link frame (exact match to g1_29dof_rev_1_0.xml & scene_builder.py)
_FOOT_SOLE_LOCAL = (0.035, 0.0, -0.035)
_LEFT_PALM_LOCAL = (0.0765, 0.003, 0.0)
_RIGHT_PALM_LOCAL = (0.0765, -0.003, 0.0)
# Indices into [pelvis=-1, joint_0..joint_28] matching TRACKED_BODY_NAMES (14 bodies)
_TRACKED_JOINT_INDICES: tuple[int, ...] = (-1, 1, 3, 5, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28)


@dataclass
class G1FKResult:
    """Exact differentiable Unitree G1 29-DoF forward kinematics outputs."""

    joint_pos_w: torch.Tensor       # (B, 29, 3) world positions of all 29 revolute joints
    joint_axis_w: torch.Tensor      # (B, 29, 3) world unit rotation axes of all 29 joints
    lf_w: torch.Tensor              # (B, 3) left foot sole contact center
    rf_w: torch.Tensor              # (B, 3) right foot sole contact center
    lp_w: torch.Tensor              # (B, 3) left rubber palm contact center
    rp_w: torch.Tensor              # (B, 3) right rubber palm contact center
    tracked_pos_w: torch.Tensor     # (B, 14, 3) ordered by TRACKED_BODY_NAMES
    tracked_quat_w: torch.Tensor    # (B, 14, 4) ordered by TRACKED_BODY_NAMES


def g1_29dof_fk(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    joint_pos: torch.Tensor,
) -> G1FKResult:
    """Exact differentiable Unitree G1 29-DoF forward kinematics (matches URDF/MJCF < 1e-5 m)."""
    B = root_pos_w.shape[0]
    device = root_pos_w.device
    dtype = root_pos_w.dtype
    rq = quat_normalize(root_quat_w)

    pos_list: list[torch.Tensor] = []
    quat_list: list[torch.Tensor] = []
    axis_list: list[torch.Tensor] = []

    for j_idx, (parent_idx, off, sq, ax_idx) in enumerate(_G1_KINEMATIC_CHAIN):
        p_par = root_pos_w if parent_idx < 0 else pos_list[parent_idx]
        q_par = rq if parent_idx < 0 else quat_list[parent_idx]

        if off[0] == 0.0 and off[1] == 0.0 and off[2] == 0.0:
            p_cur = p_par
        else:
            off_t = torch.tensor(off, dtype=dtype, device=device).expand(B, 3)
            p_cur = p_par + quat_apply(q_par, off_t)

        if sq is not None:
            sq_t = quat_normalize(torch.tensor(sq, dtype=dtype, device=device)).expand(B, 4)
            q_base = quat_mul(q_par, sq_t)
        else:
            q_base = q_par

        q_cur = quat_mul(q_base, _axis_angle_quat(ax_idx, joint_pos[:, j_idx]))
        a_w = _quat_axis_col(q_base, ax_idx)
        pos_list.append(p_cur)
        quat_list.append(q_cur)
        axis_list.append(a_w)

    foot_off = torch.tensor(_FOOT_SOLE_LOCAL, dtype=dtype, device=device).expand(B, 3)
    lp_off = torch.tensor(_LEFT_PALM_LOCAL, dtype=dtype, device=device).expand(B, 3)
    rp_off = torch.tensor(_RIGHT_PALM_LOCAL, dtype=dtype, device=device).expand(B, 3)

    lf_w = pos_list[5] + quat_apply(quat_list[5], foot_off)
    rf_w = pos_list[11] + quat_apply(quat_list[11], foot_off)
    lp_w = pos_list[21] + quat_apply(quat_list[21], lp_off)
    rp_w = pos_list[28] + quat_apply(quat_list[28], rp_off)

    tracked_pos_w = torch.stack(
        [root_pos_w if idx < 0 else pos_list[idx] for idx in _TRACKED_JOINT_INDICES],
        dim=1,
    )
    tracked_quat_w = quat_normalize(
        torch.stack(
            [rq if idx < 0 else quat_list[idx] for idx in _TRACKED_JOINT_INDICES],
            dim=1,
        )
    )
    return G1FKResult(
        joint_pos_w=torch.stack(pos_list, dim=1),
        joint_axis_w=torch.stack(axis_list, dim=1),
        lf_w=lf_w,
        rf_w=rf_w,
        lp_w=lp_w,
        rp_w=rp_w,
        tracked_pos_w=tracked_pos_w,
        tracked_quat_w=tracked_quat_w,
    )


def compute_joint_contact_torques(fk: G1FKResult, pair_forces_w: torch.Tensor) -> torch.Tensor:
    """Exact analytic joint-space contact torques ``tau = sum_k J_k(q)^T f_{on_robot, k}``.

    Action-reaction convention:
      - ``pair_forces_w[:, 0]``: ground force ON left foot  (applied + to left leg joints 0..5)
      - ``pair_forces_w[:, 1]``: ground force ON right foot (applied + to right leg joints 6..11)
      - ``pair_forces_w[:, 2]``: left palm force ON box     (equal-and-opposite - applied to waist 12..14 & left arm 15..21)
      - ``pair_forces_w[:, 3]``: right palm force ON box    (equal-and-opposite - applied to waist 12..14 & right arm 22..28)
    """
    p_j = fk.joint_pos_w    # (B, 29, 3)
    a_j = fk.joint_axis_w   # (B, 29, 3)

    f_lf = pair_forces_w[:, 0, :]
    f_rf = pair_forces_w[:, 1, :]
    f_lp_on_robot = -pair_forces_w[:, 2, :]
    f_rp_on_robot = -pair_forces_w[:, 3, :]

    # Left leg (0..5)
    j_lf = torch.linalg.cross(a_j[:, 0:6], fk.lf_w.unsqueeze(1) - p_j[:, 0:6], dim=-1)
    tau_lleg = (j_lf * f_lf.unsqueeze(1)).sum(dim=-1)

    # Right leg (6..11)
    j_rf = torch.linalg.cross(a_j[:, 6:12], fk.rf_w.unsqueeze(1) - p_j[:, 6:12], dim=-1)
    tau_rleg = (j_rf * f_rf.unsqueeze(1)).sum(dim=-1)

    # Waist (12..14) carries reaction loads from BOTH palms
    j_w_lp = torch.linalg.cross(a_j[:, 12:15], fk.lp_w.unsqueeze(1) - p_j[:, 12:15], dim=-1)
    j_w_rp = torch.linalg.cross(a_j[:, 12:15], fk.rp_w.unsqueeze(1) - p_j[:, 12:15], dim=-1)
    tau_waist = (j_w_lp * f_lp_on_robot.unsqueeze(1) + j_w_rp * f_rp_on_robot.unsqueeze(1)).sum(dim=-1)

    # Left arm (15..21) & Right arm (22..28)
    j_la = torch.linalg.cross(a_j[:, 15:22], fk.lp_w.unsqueeze(1) - p_j[:, 15:22], dim=-1)
    tau_larm = (j_la * f_lp_on_robot.unsqueeze(1)).sum(dim=-1)

    j_ra = torch.linalg.cross(a_j[:, 22:29], fk.rp_w.unsqueeze(1) - p_j[:, 22:29], dim=-1)
    tau_rarm = (j_ra * f_rp_on_robot.unsqueeze(1)).sum(dim=-1)

    return torch.cat([tau_lleg, tau_rleg, tau_waist, tau_larm, tau_rarm], dim=-1)


class RunningNormalizer(nn.Module):
    """Differentiable feature normalizer persisted inside ``world_contract`` (mean, var, count)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1, self.dim).to(dtype=torch.float64, device=self.mean.device)
        n = flat.shape[0]
        if n == 0:
            return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        old_n = self.count.item()
        if old_n <= 0.0:
            self.mean.copy_(batch_mean.float())
            self.var.copy_(batch_var.float().clamp(min=self.eps))
            self.count.fill_(float(n))
            return
        tot = old_n + n
        delta = batch_mean - self.mean.double()
        new_mean = self.mean.double() + delta * (n / tot)
        m_a = self.var.double() * old_n
        m_b = batch_var * n
        m2 = m_a + m_b + (delta * delta) * (old_n * n / tot)
        self.mean.copy_(new_mean.float())
        self.var.copy_((m2 / tot).float().clamp(min=self.eps))
        self.count.fill_(tot)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps)


@dataclass
class PhysicsContext:
    """Per-environment physical & actuator parameters passed into the world model."""

    box_mass: torch.Tensor  # (B, 1)
    box_inertia_diag: torch.Tensor  # (B, 3)
    mu_foot_ground: torch.Tensor  # (B, 1)
    mu_palm_box: torch.Tensor  # (B, 1)
    mu_box_ground: torch.Tensor  # (B, 1)
    joint_offset: torch.Tensor  # (B, 29) actual offset (never double-add default offset)
    action_scale: torch.Tensor  # (B, 29)
    kp: torch.Tensor  # (B, 29)
    kd: torch.Tensor  # (B, 29)
    armature: torch.Tensor  # (B, 29)
    effort_limit: torch.Tensor  # (B, 29)
    velocity_limit: torch.Tensor  # (B, 29)
    box_half_extents: torch.Tensor  # (B, 3)
    robot_mass_kg: float = 35.0
    ground_height_m: float = 0.0

    @classmethod
    def from_box_spec(
        cls,
        batch_size: int,
        box_spec: BoxSpec,
        device: torch.device | str = "cpu",
        mass_scale: torch.Tensor | None = None,
    ) -> "PhysicsContext":
        dev = torch.device(device)
        m = torch.full((batch_size, 1), box_spec.mass_kg, dtype=torch.float32, device=dev)
        if mass_scale is not None:
            m = m * mass_scale.reshape(batch_size, 1).to(dev)
        base_inertia = torch.tensor(box_spec.inertia_diag, dtype=torch.float32, device=dev).unsqueeze(0).expand(batch_size, 3)
        inertia = base_inertia * (m / max(box_spec.mass_kg, 1e-6))
        return cls(
            box_mass=m,
            box_inertia_diag=inertia,
            mu_foot_ground=torch.full((batch_size, 1), 0.9, dtype=torch.float32, device=dev),
            mu_palm_box=torch.full((batch_size, 1), box_spec.static_friction, dtype=torch.float32, device=dev),
            mu_box_ground=torch.full((batch_size, 1), box_spec.dynamic_friction, dtype=torch.float32, device=dev),
            joint_offset=torch.tensor(DEFAULT_JOINT_POS_LIST, dtype=torch.float32, device=dev).unsqueeze(0).expand(batch_size, -1).clone(),
            action_scale=torch.tensor(DEFAULT_ACTION_SCALE_LIST, dtype=torch.float32, device=dev).unsqueeze(0).expand(batch_size, -1).clone(),
            kp=torch.tensor(DEFAULT_KP_LIST, dtype=torch.float32, device=dev).unsqueeze(0).expand(batch_size, -1).clone(),
            kd=torch.tensor(DEFAULT_KD_LIST, dtype=torch.float32, device=dev).unsqueeze(0).expand(batch_size, -1).clone(),
            armature=torch.tensor(DEFAULT_ARMATURE_LIST, dtype=torch.float32, device=dev).unsqueeze(0).expand(batch_size, -1).clone(),
            effort_limit=torch.tensor(DEFAULT_EFFORT_LIMIT_LIST, dtype=torch.float32, device=dev).unsqueeze(0).expand(batch_size, -1).clone(),
            velocity_limit=torch.tensor(DEFAULT_VELOCITY_LIMIT_LIST, dtype=torch.float32, device=dev).unsqueeze(0).expand(batch_size, -1).clone(),
            box_half_extents=torch.tensor(box_spec.half_extents_m, dtype=torch.float32, device=dev).unsqueeze(0).expand(batch_size, 3).clone(),
        )

    def context_vector(self) -> torch.Tensor:
        """Compact per-env physical conditioning vector: ``(B, 10)``."""
        return torch.cat(
            [
                self.box_mass,
                self.box_inertia_diag,
                self.mu_foot_ground,
                self.mu_palm_box,
                self.mu_box_ground,
                self.box_half_extents,
            ],
            dim=-1,
        )


class ContactWrenchPredictor(nn.Module):
    """Predicts 4x5ms substep contact parameters (5 pairs) + 29-DoF bounded joint residual torque."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (512, 512, 256),
        num_substeps: int = SUBSTEPS_PER_CTRL,
        max_joint_residual_nm: float = 15.0,
    ) -> None:
        super().__init__()
        self.num_substeps = num_substeps
        self.max_joint_residual_nm = max_joint_residual_nm

        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ELU())
            prev = h
        self.backbone = nn.Sequential(*layers)

        # Per substep:
        # - 5 contact groups x (1 normal_raw + 2 tangent_raw + 3 torque_raw + 3 cp_offset_raw) = 45
        # - 4 box bottom corner normal weights = 4
        # - 29 joint residual torques
        self.contact_head = nn.Linear(prev, num_substeps * (NUM_CONTACT_PAIRS * 9 + 4))
        self.residual_head = nn.Linear(prev, NUM_JOINTS)
        # Small initial output so early imagination starts close to pure PD + gravity
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        B = feat.shape[0]
        h = self.backbone(feat)
        raw_c = self.contact_head(h).reshape(B, self.num_substeps, NUM_CONTACT_PAIRS * 9 + 4)
        pair_raw = raw_c[..., : NUM_CONTACT_PAIRS * 9].reshape(B, self.num_substeps, NUM_CONTACT_PAIRS, 9)
        corner_logits = raw_c[..., NUM_CONTACT_PAIRS * 9 :]  # (B, S, 4)
        tau_res = self.max_joint_residual_nm * torch.tanh(self.residual_head(h))  # (B, 29)
        return {
            "normal_raw": pair_raw[..., 0],       # (B, S, 5)
            "tangent_raw": pair_raw[..., 1:3],    # (B, S, 5, 2)
            "torque_raw": pair_raw[..., 3:6],     # (B, S, 5, 3)
            "cp_offset_raw": pair_raw[..., 6:9],  # (B, S, 5, 3)
            "corner_weights": F.softmax(corner_logits, dim=-1),  # (B, S, 4)
            "tau_res": tau_res,                   # (B, 29)
        }


class DynaMimicWorldModel(nn.Module):
    """Differentiable coupled human-box world model with 4 x 5 ms physics substeps."""

    def __init__(
        self,
        box_spec: BoxSpec | None = None,
        hidden_dims: tuple[int, ...] = (512, 512, 256),
        gate_d0: float = 0.0,
        gate_d1: float = 0.025,
        max_joint_residual_nm: float = 15.0,
    ) -> None:
        super().__init__()
        self.box_spec = box_spec or BoxSpec()
        self.gate_d0 = gate_d0
        self.gate_d1 = gate_d1
        self.num_substeps = SUBSTEPS_PER_CTRL
        self.sim_dt = SIM_DT

        # Feature vector: state (84) + action (29) + physics context (10) = 123
        self.input_dim = COUPLED_STATE_DIM + NUM_JOINTS + 10
        self.input_normalizer = RunningNormalizer(self.input_dim)
        self.predictor = ContactWrenchPredictor(
            input_dim=self.input_dim,
            hidden_dims=hidden_dims,
            num_substeps=self.num_substeps,
            max_joint_residual_nm=max_joint_residual_nm,
        )
        # Learnable effective diagonal robot joint inertia (added once to physical armature)
        self.log_joint_inertia_diag = nn.Parameter(torch.full((NUM_JOINTS,), -2.2))
        self.log_robot_rot_inertia = nn.Parameter(torch.tensor([0.7, 0.7, 0.2], dtype=torch.float32))

    def _compute_fk(self, q_r: torch.Tensor) -> G1FKResult:
        """Exact differentiable Unitree G1 29-DoF forward kinematics from ``q_r``."""
        return g1_29dof_fk(q_r[..., 0:3], q_r[..., 3:7], q_r[..., 7:36])

    def _estimate_ee_world(self, q_r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact differentiable (lf, rf, lp, rp) contact positions in world frame from ``q_r``."""
        fk = self._compute_fk(q_r)
        return fk.lf_w, fk.rf_w, fk.lp_w, fk.rp_w

    def _compute_pd_torque(
        self,
        q_j: torch.Tensor,
        qd_j: torch.Tensor,
        action_applied: torch.Tensor,
        ctx: PhysicsContext,
    ) -> torch.Tensor:
        """Explicit saturated PD approximation matching ``q_target = actual_offset + scale * action``."""
        q_target = ctx.joint_offset + ctx.action_scale * action_applied
        tau_raw = ctx.kp * (q_target - q_j) - ctx.kd * qd_j
        # Soft speed-based torque derating when near velocity limit
        vel_excess = (qd_j.abs() - ctx.velocity_limit).clamp(min=0.0)
        tau_damped = tau_raw - 2.0 * vel_excess * torch.sign(qd_j)
        return torch.clamp(tau_damped, -ctx.effort_limit, ctx.effort_limit)

    compute_pd_torques = _compute_pd_torque

    @torch.no_grad()
    def update_normalizers(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        ctx: PhysicsContext,
    ) -> None:
        """Update running input normalizer statistics on real transitions."""
        feat = torch.cat([state, action, ctx.context_vector()], dim=-1)
        self.input_normalizer.update(feat)

    def _build_contact_forces_substep(
        self,
        pred: dict[str, torch.Tensor],
        substep_idx: int,
        q_r: torch.Tensor,
        v_r: torch.Tensor,
        x_b: torch.Tensor,
        v_b: torch.Tensor,
        ctx: PhysicsContext,
        fk: G1FKResult | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute geometrically gated, friction-cone-constrained contact forces and box wrench.

        Returns:
            ``(pair_forces_w[B,5,3], box_force_w[B,3], box_torque_b[B,3], gates[B,5])``
        """
        B = q_r.shape[0]
        box_pos = x_b[..., 0:3]
        box_quat = x_b[..., 3:7]
        R_b = quat_to_rotmat(box_quat)  # (B, 3, 3)
        hx, hy, hz = ctx.box_half_extents.unbind(-1)  # (B,) each

        if fk is None:
            fk = self._compute_fk(q_r)
        lf_w, rf_w, lp_w, rp_w = fk.lf_w, fk.rf_w, fk.lp_w, fk.rp_w

        # Signed separation distances (<=0 at contact, >d1 strictly zero gate)
        d_lf = lf_w[..., 2] - ctx.ground_height_m
        d_rf = rf_w[..., 2] - ctx.ground_height_m

        # Palm positions in canonical box frame: left hits +Y face, right hits -Y face
        lp_b = quat_apply_inv(box_quat, lp_w - box_pos)
        rp_b = quat_apply_inv(box_quat, rp_w - box_pos)
        # Check in-face patch bounds (outside face extends distance so gate -> 0)
        lp_face_out = (lp_b[..., 0].abs() - hx).clamp(min=0.0) + (lp_b[..., 2].abs() - hz).clamp(min=0.0)
        rp_face_out = (rp_b[..., 0].abs() - hx).clamp(min=0.0) + (rp_b[..., 2].abs() - hz).clamp(min=0.0)
        d_lp = (lp_b[..., 1] - hy).clamp(min=0.0) + lp_face_out
        d_rp = (-hy - rp_b[..., 1]).clamp(min=0.0) + rp_face_out

        # Box 4 bottom corners in world frame
        corner_signs = torch.tensor(
            [[-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0]],
            dtype=q_r.dtype,
            device=q_r.device,
        )  # (4, 3)
        corners_b = corner_signs.unsqueeze(0) * ctx.box_half_extents.unsqueeze(1)  # (B, 4, 3)
        corners_w = box_pos.unsqueeze(1) + torch.matmul(corners_b, R_b.transpose(-1, -2))  # (B, 4, 3)
        corner_z = corners_w[..., 2] - ctx.ground_height_m  # (B, 4)
        d_bg = corner_z.min(dim=-1).values  # (B,)

        dists = torch.stack([d_lf, d_rf, d_lp, d_rp, d_bg], dim=-1)  # (B, 5)
        gates = smooth_zero_distance_gate(dists, self.gate_d0, self.gate_d1)  # (B, 5)

        # Normal forces: strictly non-negative & strictly zero when separated (gate == 0).
        # Pair-aware scale: feet carry ~175 N each (35 kg G1), palms & box-ground carry ~10-30 N.
        pair_n_scale = torch.tensor(
            [180.0, 180.0, 25.0, 25.0, 25.0], dtype=q_r.dtype, device=q_r.device
        ).unsqueeze(0)
        n_mag = gates * F.softplus(pred["normal_raw"][:, substep_idx, :]) * pair_n_scale  # (B, 5)
        # Tangent forces clamped inside Coulomb friction cone ||f_t|| <= mu * N
        mu_vec = torch.cat(
            [ctx.mu_foot_ground, ctx.mu_foot_ground, ctx.mu_palm_box, ctx.mu_palm_box, ctx.mu_box_ground],
            dim=-1,
        )  # (B, 5)
        t_raw = pred["tangent_raw"][:, substep_idx, :, :]  # (B, 5, 2)
        t_norm = torch.linalg.norm(t_raw, dim=-1, keepdim=True).clamp(min=1e-6)
        # Smooth cone projection: tanh(||t_raw||) * mu * N * (t_raw / ||t_raw||)
        t_mag = torch.tanh(t_norm) * (mu_vec * n_mag).unsqueeze(-1)
        t_local = (t_raw / t_norm) * t_mag  # (B, 5, 2)

        # Map each pair's (normal, t1, t2) into world frame
        # Pairs 0, 1, 4 (ground contacts): normal = +Z_w, tangents = X_w, Y_w
        f_lf_w = torch.stack([t_local[:, 0, 0], t_local[:, 0, 1], n_mag[:, 0]], dim=-1)
        f_rf_w = torch.stack([t_local[:, 1, 0], t_local[:, 1, 1], n_mag[:, 1]], dim=-1)
        f_bg_w = torch.stack([t_local[:, 4, 0], t_local[:, 4, 1], n_mag[:, 4]], dim=-1)

        # Pair 2 (left palm on +Y box face): inward normal on box is -Y_b, tangents X_b, Z_b
        f_lp_b = torch.stack([t_local[:, 2, 0], -n_mag[:, 2], t_local[:, 2, 1]], dim=-1)
        f_lp_w = torch.matmul(R_b, f_lp_b.unsqueeze(-1)).squeeze(-1)

        # Pair 3 (right palm on -Y box face): inward normal on box is +Y_b, tangents X_b, Z_b
        f_rp_b = torch.stack([t_local[:, 3, 0], n_mag[:, 3], t_local[:, 3, 1]], dim=-1)
        f_rp_w = torch.matmul(R_b, f_rp_b.unsqueeze(-1)).squeeze(-1)

        pair_forces_w = torch.stack([f_lf_w, f_rf_w, f_lp_w, f_rp_w, f_bg_w], dim=1)  # (B, 5, 3)

        # Contact points on box for torque r x f + bounded free torque n_c
        cp_off = 0.04 * torch.tanh(pred["cp_offset_raw"][:, substep_idx, :, :])  # (B, 5, 3)
        r_lp_w = (lp_w - box_pos) + cp_off[:, 2, :]
        r_rp_w = (rp_w - box_pos) + cp_off[:, 3, :]
        # Distribute box-ground support across the 4 bottom corners gated by each corner's clearance
        corner_gates = smooth_zero_distance_gate(corner_z, self.gate_d0, self.gate_d1)  # (B, 4)
        cw = pred["corner_weights"][:, substep_idx, :] * (corner_gates + 1e-4)
        cw = cw / cw.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        r_bg_w = torch.sum(cw.unsqueeze(-1) * (corners_w - box_pos.unsqueeze(1)), dim=1)

        # Bounded free torsional moments gated by normal load & patch radius (0.04 m)
        n_free_scale = (0.04 * mu_vec * n_mag).unsqueeze(-1)  # (B, 5, 1)
        n_free_w = n_free_scale * torch.tanh(pred["torque_raw"][:, substep_idx, :, :])  # (B, 5, 3)

        box_force_w = f_lp_w + f_rp_w + f_bg_w
        tau_box_w = (
            torch.linalg.cross(r_lp_w, f_lp_w, dim=-1)
            + n_free_w[:, 2, :]
            + torch.linalg.cross(r_rp_w, f_rp_w, dim=-1)
            + n_free_w[:, 3, :]
            + torch.linalg.cross(r_bg_w, f_bg_w, dim=-1)
            + n_free_w[:, 4, :]
        )
        box_torque_b = torch.matmul(R_b.transpose(-1, -2), tau_box_w.unsqueeze(-1)).squeeze(-1)
        return pair_forces_w, box_force_w, box_torque_b, gates

    def step_control(
        self,
        state: torch.Tensor,
        action_applied: torch.Tensor,
        ctx: PhysicsContext,
    ) -> dict[str, torch.Tensor]:
        """Advance coupled state by 1 control step (4 x 5 ms rigid-body substeps)."""
        B = state.shape[0]
        feat = torch.cat([state, action_applied, ctx.context_vector()], dim=-1)
        pred = self.predictor(self.input_normalizer.normalize(feat))

        q_r = state[..., 0:36]
        v_r = state[..., 36:71]
        x_b = state[..., 71:78]
        v_b = state[..., 78:84]

        g_w = torch.tensor([0.0, 0.0, GRAVITY_Z], dtype=state.dtype, device=state.device).unsqueeze(0).expand(B, 3)
        m_j = F.softplus(self.log_joint_inertia_diag).unsqueeze(0) + ctx.armature  # armature included once
        i_root = F.softplus(self.log_robot_rot_inertia).unsqueeze(0).expand(B, 3)

        substep_forces = []
        substep_gates = []
        substep_states = []

        for s in range(self.num_substeps):
            fk = self._compute_fk(q_r)
            pair_f_w, box_f_w, box_tau_b, gates = self._build_contact_forces_substep(
                pred, s, q_r, v_r, x_b, v_b, ctx, fk=fk
            )
            substep_forces.append(pair_f_w)
            substep_gates.append(gates)

            # ---- 1. Free box Newton-Euler semi-implicit integration ----
            box_pos = x_b[..., 0:3]
            box_quat = x_b[..., 3:7]
            box_v_w = v_b[..., 0:3]
            box_w_b = v_b[..., 3:6]

            a_box_w = g_w + box_f_w / ctx.box_mass.clamp(min=1e-4)
            box_v_next = box_v_w + self.sim_dt * a_box_w
            box_pos_next = box_pos + self.sim_dt * box_v_next

            # I_B * w_dot_B = tau_B - w_B x (I_B * w_B)
            Iw = ctx.box_inertia_diag * box_w_b
            gyro = torch.linalg.cross(box_w_b, Iw, dim=-1)
            w_dot_b = (box_tau_b - gyro) / ctx.box_inertia_diag.clamp(min=1e-6)
            box_w_next = box_w_b + self.sim_dt * w_dot_b
            box_quat_next = quat_integrate_body_omega(box_quat, box_w_next, self.sim_dt)

            x_b = torch.cat([box_pos_next, box_quat_next], dim=-1)
            v_b = torch.cat([box_v_next, box_w_next], dim=-1)

            # ---- 2. Floating-base robot integration with equal-and-opposite palm reaction + J^T f ----
            r_pos = q_r[..., 0:3]
            r_quat = q_r[..., 3:7]
            q_j = q_r[..., 7:36]
            r_v_w = v_r[..., 0:3]
            r_w_b = v_r[..., 3:6]
            qd_j = v_r[..., 6:35]

            tau_act = self._compute_pd_torque(q_j, qd_j, action_applied, ctx)
            tau_contact = torch.clamp(
                compute_joint_contact_torques(fk, pair_f_w),
                -ctx.effort_limit,
                ctx.effort_limit,
            )
            tau_tot = tau_act + tau_contact + pred["tau_res"]

            # Net external contact force on robot: +feet_ground - palm_forces_on_box
            robot_ext_f_w = pair_f_w[:, 0, :] + pair_f_w[:, 1, :] - pair_f_w[:, 2, :] - pair_f_w[:, 3, :]
            r_a_w = g_w + robot_ext_f_w / ctx.robot_mass_kg
            r_v_next = r_v_w + self.sim_dt * r_a_w
            r_pos_next = r_pos + self.sim_dt * r_v_next

            # Root angular update from contact moments around robot pelvis
            tau_r_w = (
                torch.linalg.cross(fk.lf_w - r_pos, pair_f_w[:, 0, :], dim=-1)
                + torch.linalg.cross(fk.rf_w - r_pos, pair_f_w[:, 1, :], dim=-1)
                + torch.linalg.cross(fk.lp_w - r_pos, -pair_f_w[:, 2, :], dim=-1)
                + torch.linalg.cross(fk.rp_w - r_pos, -pair_f_w[:, 3, :], dim=-1)
            )
            tau_r_b = quat_apply_inv(r_quat, tau_r_w)
            r_w_dot = (tau_r_b - 0.5 * r_w_b) / i_root.clamp(min=1e-3)
            r_w_next = r_w_b + self.sim_dt * r_w_dot
            r_quat_next = quat_integrate_body_omega(r_quat, r_w_next, self.sim_dt)

            # Joint acceleration M_j * qdd = tau_act + J^T f_contact + tau_res
            qdd_j = tau_tot / m_j.clamp(min=1e-4)
            qd_j_next = torch.clamp(qd_j + self.sim_dt * qdd_j, -ctx.velocity_limit, ctx.velocity_limit)
            q_j_next = q_j + self.sim_dt * qd_j_next

            q_r = torch.cat([r_pos_next, r_quat_next, q_j_next], dim=-1)
            v_r = torch.cat([r_v_next, r_w_next, qd_j_next], dim=-1)
            substep_states.append(torch.cat([q_r, v_r, x_b, v_b], dim=-1))

        next_state = substep_states[-1]
        return {
            "next_state": next_state,
            "substep_states": torch.stack(substep_states, dim=1),  # (B, 4, 84)
            "substep_forces": torch.stack(substep_forces, dim=1),  # (B, 4, 5, 3)
            "substep_gates": torch.stack(substep_gates, dim=1),    # (B, 4, 5)
            "tau_res": pred["tau_res"],                            # (B, 29)
        }

    def rollout_open_loop(
        self,
        init_state: torch.Tensor,
        actions: torch.Tensor,
        ctx: PhysicsContext,
    ) -> dict[str, torch.Tensor]:
        """Roll out a sequence of control actions ``actions[B, H, 29]`` through the world model."""
        H = actions.shape[1]
        cur = init_state
        states = []
        forces = []
        tau_res_list = []
        for t in range(H):
            out = self.step_control(cur, actions[:, t, :], ctx)
            cur = out["next_state"]
            states.append(cur)
            forces.append(out["substep_forces"])
            tau_res_list.append(out["tau_res"])
        return {
            "states": torch.stack(states, dim=1),            # (B, H, 84)
            "substep_forces": torch.stack(forces, dim=1),    # (B, H, 4, 5, 3)
            "tau_res": torch.stack(tau_res_list, dim=1),     # (B, H, 29)
        }

    def compute_supervised_loss(
        self,
        init_state: torch.Tensor,
        actions: torch.Tensor,
        target_states: torch.Tensor,
        ctx: PhysicsContext,
        target_forces: torch.Tensor | None = None,
        force_valid_mask: torch.Tensor | None = None,
        force_loss_weight: float = 0.5,
        residual_reg_weight: float = 1e-4,
    ) -> dict[str, torch.Tensor]:
        """Multi-step state + normalized masked observable-force + residual regularization loss (Section 5.3)."""
        out = self.rollout_open_loop(init_state, actions, ctx)
        pred_s = out["states"]

        # Position, velocity, and sign-invariant SO(3) rotation losses
        l_r_pos = F.smooth_l1_loss(pred_s[..., 0:3], target_states[..., 0:3])
        l_r_rot = rotation_geodesic_loss(pred_s[..., 3:7], target_states[..., 3:7])
        l_j_pos = F.smooth_l1_loss(pred_s[..., 7:36], target_states[..., 7:36])
        l_r_vel = F.smooth_l1_loss(pred_s[..., 36:71], target_states[..., 36:71])

        l_b_pos = F.smooth_l1_loss(pred_s[..., 71:74], target_states[..., 71:74])
        l_b_rot = rotation_geodesic_loss(pred_s[..., 74:78], target_states[..., 74:78])
        l_b_vel = F.smooth_l1_loss(pred_s[..., 78:84], target_states[..., 78:84])

        state_loss = l_r_pos + 2.0 * l_r_rot + l_j_pos + 0.1 * l_r_vel + 2.0 * l_b_pos + 2.0 * l_b_rot + 0.2 * l_b_vel

        # Pair-normalized Huber force supervision (never supervise missing components as 0).
        # Normalizing by [100 N (feet), 20 N (palms/box)] keeps wm_force in O(0.1..2.0) balanced with state_loss
        # instead of letting raw ~175 N foot forces (175^2 ~ 30,000) drown out state gradients.
        force_loss = torch.zeros((), dtype=state_loss.dtype, device=state_loss.device)
        if target_forces is not None:
            f_scale = torch.tensor(
                [100.0, 100.0, 20.0, 20.0, 20.0],
                dtype=state_loss.dtype,
                device=state_loss.device,
            ).view(1, 1, 1, NUM_CONTACT_PAIRS, 1)
            diff = F.smooth_l1_loss(
                out["substep_forces"] / f_scale,
                target_forces / f_scale,
                reduction="none",
            )
            if force_valid_mask is not None:
                m = force_valid_mask.to(dtype=diff.dtype)
                while m.ndim < diff.ndim:
                    m = m.unsqueeze(-1)
                denom = (m.sum() * diff.shape[-1]).clamp(min=1.0)
                force_loss = (diff * m).sum() / denom
            else:
                force_loss = diff.mean()

        res_reg = (out["tau_res"] ** 2).mean()
        total = state_loss + force_loss_weight * force_loss + residual_reg_weight * res_reg
        return {
            "total": total,
            "state": state_loss,
            "force": force_loss,
            "residual_reg": res_reg,
            "box_pos": l_b_pos,
            "box_rot": l_b_rot,
            "joint_pos": l_j_pos,
        }

    def build_world_contract(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        contract: dict[str, Any] = {
            "format_version": "dynamimic_wm_v2",
            "kinematics": "exact_g1_29dof_fk_jt_f",
            "state_dim": COUPLED_STATE_DIM,
            "action_dim": NUM_JOINTS,
            "num_substeps": self.num_substeps,
            "sim_dt": self.sim_dt,
            "gate_d0": self.gate_d0,
            "gate_d1": self.gate_d1,
            "box_spec": self.box_spec.to_dict(),
            "box_spec_sha256": self.box_spec.sha256(),
            "normalizer": {
                "mean": self.input_normalizer.mean.detach().cpu().tolist(),
                "var": self.input_normalizer.var.detach().cpu().tolist(),
                "count": float(self.input_normalizer.count.item()),
            },
        }
        if extra:
            contract.update(extra)
        return contract

    def save_checkpoint(self, path: str | Path, extra_contract: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.state_dict(),
            "world_contract": self.build_world_contract(extra_contract),
        }
        torch.save(payload, p)
        return p

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> tuple["DynaMimicWorldModel", dict[str, Any]]:
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        contract = payload.get("world_contract", {})
        box_spec = BoxSpec.from_dict(contract["box_spec"]) if "box_spec" in contract else BoxSpec()
        model = cls(
            box_spec=box_spec,
            gate_d0=float(contract.get("gate_d0", 0.0)),
            gate_d1=float(contract.get("gate_d1", 0.025)),
        ).to(device)
        sd = {k: v for k, v in payload["state_dict"].items() if not k.startswith("ee_kin_head.")}
        model.load_state_dict(sd, strict=True)
        # Ensure normalizer buffers also stay synced if an older checkpoint stored them only in world_contract
        norm_meta = contract.get("normalizer")
        if norm_meta and float(model.input_normalizer.count.item()) == 0.0 and float(norm_meta.get("count", 0.0)) > 0.0:
            model.input_normalizer.mean.copy_(torch.tensor(norm_meta["mean"], dtype=torch.float32, device=device))
            model.input_normalizer.var.copy_(torch.tensor(norm_meta["var"], dtype=torch.float32, device=device))
            model.input_normalizer.count.fill_(float(norm_meta["count"]))
        return model, contract
