"""PyTorch Unitree G1 29-DoF kinematics, quaternion helpers & offline RSL-RL actor loader.

Zero ``isaaclab`` or ``omni`` imports so offline MuJoCo verification and video recording
scripts can rebuild Refiner/Tracker observations and load RSL-RL / BCPPO ``model_*.pt``
checkpoints cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from sugar_rl.carrybox.names import NUM_JOINTS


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

_FOOT_SOLE_LOCAL = (0.035, 0.0, -0.035)
_LEFT_PALM_LOCAL = (0.1035, -0.0350, 0.004)
_RIGHT_PALM_LOCAL = (0.1035, 0.0350, 0.004)
_TRACKED_JOINT_INDICES: tuple[int, ...] = (-1, 1, 3, 5, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28)


@dataclass
class G1FKResult:
    """Exact Unitree G1 29-DoF PyTorch forward kinematics outputs."""

    joint_pos_w: torch.Tensor       # (B, 29, 3)
    joint_axis_w: torch.Tensor      # (B, 29, 3)
    lf_w: torch.Tensor              # (B, 3)
    rf_w: torch.Tensor              # (B, 3)
    lp_w: torch.Tensor              # (B, 3)
    rp_w: torch.Tensor              # (B, 3)
    tracked_pos_w: torch.Tensor     # (B, 14, 3) ordered by TRACKED_BODY_NAMES
    tracked_quat_w: torch.Tensor    # (B, 14, 4) ordered by TRACKED_BODY_NAMES


def g1_29dof_fk(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    joint_pos: torch.Tensor,
) -> G1FKResult:
    """Exact Unitree G1 29-DoF forward kinematics matching URDF/MJCF (< 1e-5 m)."""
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


def _build_elu_mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    in_d = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(in_d, h))
        layers.append(nn.ELU())
        in_d = h
    layers.append(nn.Linear(in_d, output_dim))
    return nn.Sequential(*layers)


class RslRlActorCritic(nn.Module):
    """Lightweight standalone MLP matching RSL-RL ``ActorCritic`` & ``BCPPO`` checkpoint keys."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        num_actions: int = NUM_JOINTS,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        init_noise_std: float = 0.5,
    ) -> None:
        super().__init__()
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.num_actions = int(num_actions)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)

        self.actor = _build_elu_mlp(self.actor_obs_dim, self.hidden_dims, self.num_actions)
        self.critic = _build_elu_mlp(self.critic_obs_dim, self.hidden_dims, 1)
        self.std = nn.Parameter(torch.full((self.num_actions,), float(init_noise_std), dtype=torch.float32))

    def act_mean(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.actor(actor_obs)
