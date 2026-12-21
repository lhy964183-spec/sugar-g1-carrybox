"""Zero-IsaacLab PyTorch Sim2Real sensor distortion & rubber-palm FK fallback for PPO Tracker.

Implements the exact GPU-vectorized counterpart of onboard G1 D435i perception + bilateral
rubber-hand FK blindspot lock (`kinematics_np.py` & `pose_fusion_fsm.py`) so ``carrybox-v6``
PPO Tracker training and Windows unit tests execute the identical equations without importing
``isaaclab`` or ``omni``.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from sugar_rl.dynamimic.dynamics import quat_normalize, quat_to_rotmat

PALM_OFFSET_LEFT: tuple[float, float, float] = (0.1065, -0.019, 0.0)
PALM_OFFSET_RIGHT: tuple[float, float, float] = (0.1065, 0.019, 0.0)
DEFAULT_BOX_CENTER_FROM_PALM_MID: tuple[float, float, float] = (-0.0020, 0.0, 0.0007)

_C4_Z_ROTMATS: tuple[tuple[tuple[float, float, float], ...], ...] = (
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
)


def rotmat_to_sugar_rot6d(R: Tensor) -> Tensor:
    """Flatten first two columns row-wise: ``[r00, r01, r10, r11, r20, r21]``."""
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


def _rpy_to_rotmat_torch(rpy: Tensor) -> Tensor:
    """Convert `(..., 3)` roll-pitch-yaw radians into `(..., 3, 3)` `Rz @ Ry @ Rx` rotation matrices."""
    r, p, y = rpy.unbind(-1)
    cr, sr = torch.cos(r), torch.sin(r)
    cp, sp = torch.cos(p), torch.sin(p)
    cy, sy = torch.cos(y), torch.sin(y)
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr
    return torch.stack([r00, r01, r02, r10, r11, r12, r20, r21, r22], dim=-1).reshape(*rpy.shape[:-1], 3, 3)


def estimate_box_pose_b_from_rubber_palms_torch(
    torso_pos_w: Tensor,
    torso_quat_wxyz: Tensor,
    lw_pos_w: Tensor,
    lw_quat_wxyz: Tensor,
    rw_pos_w: Tensor,
    rw_quat_wxyz: Tensor,
    *,
    box_center_from_palm_mid: tuple[float, float, float] | Tensor = DEFAULT_BOX_CENTER_FROM_PALM_MID,
    ref_rotmat_b: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Estimate CarryBoxUnified pose `(palm_pos_b, palm_ori_6d)` in `torso_link` from rubber palms.

    Matches ``G1NumpyKinematics.compute_state`` (`kinematics_np.py` L504-520) bit-for-bit.
    When ``ref_rotmat_b`` is supplied (simulation training), selects the C4 Z-symmetry branch
    ``{R_box_b @ Rz(k * pi/2)}`` closest to ``ref_rotmat_b`` so grasps on rotated faces remain smooth.
    """
    dtype = torso_pos_w.dtype
    device = torso_pos_w.device

    R_torso_w = quat_to_rotmat(quat_normalize(torso_quat_wxyz))
    R_lw_w = quat_to_rotmat(quat_normalize(lw_quat_wxyz))
    R_rw_w = quat_to_rotmat(quat_normalize(rw_quat_wxyz))

    off_l = torch.tensor(PALM_OFFSET_LEFT, dtype=dtype, device=device)
    off_r = torch.tensor(PALM_OFFSET_RIGHT, dtype=dtype, device=device)
    mid_off = torch.as_tensor(box_center_from_palm_mid, dtype=dtype, device=device).reshape(3)

    p_lpalm_w = lw_pos_w + torch.matmul(R_lw_w, off_l)
    p_rpalm_w = rw_pos_w + torch.matmul(R_rw_w, off_r)
    p_mid_w = 0.5 * (p_lpalm_w + p_rpalm_w)

    diff_lr = p_lpalm_w - p_rpalm_w
    span = torch.linalg.norm(diff_lr, dim=-1, keepdim=True).clamp(min=1e-6)
    y_ax = diff_lr / span

    f_mid = 0.5 * (R_lw_w[..., :, 0] + R_rw_w[..., :, 0])
    z_raw = torch.linalg.cross(f_mid, y_ax, dim=-1)
    z_ax = z_raw / torch.linalg.norm(z_raw, dim=-1, keepdim=True).clamp(min=1e-6)
    x_ax = torch.linalg.cross(y_ax, z_ax, dim=-1)

    R_box_w = torch.stack([x_ax, y_ax, z_ax], dim=-1)  # (B, 3, 3)
    p_box_w = p_mid_w + torch.matmul(R_box_w, mid_off)

    R_torso_T = R_torso_w.transpose(-1, -2)
    palm_pos_b = torch.matmul(R_torso_T, (p_box_w - torso_pos_w).unsqueeze(-1)).squeeze(-1)
    R_box_b = torch.matmul(R_torso_T, R_box_w)

    if ref_rotmat_b is not None:
        c4 = torch.tensor(_C4_Z_ROTMATS, dtype=dtype, device=device)  # (4, 3, 3)
        cands = torch.matmul(R_box_b.unsqueeze(1), c4.unsqueeze(0))   # (B, 4, 3, 3)
        # Maximize trace(ref_rotmat_b^T @ cand) across the 4 C4 Z rotations
        traces = torch.einsum("bij,bkij->bk", ref_rotmat_b, cands)
        best_k = torch.argmax(traces, dim=-1)
        idx = best_k.view(-1, 1, 1, 1).expand(-1, 1, 3, 3)
        R_box_b = torch.gather(cands, dim=1, index=idx).squeeze(1)

    return palm_pos_b, rotmat_to_sugar_rot6d(R_box_b)


class Sim2RealActorObsBuffer:
    """Vectorized GPU observation corruption buffer mimicking onboard G1 D435i + IMU + FK blindspot."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        cam_zoh_period: int = 2,
        cam_delay_probs: Sequence[float] = (0.15, 0.50, 0.35),
        cam_pos_bias_lim_m: float = 0.025,
        cam_ori_bias_lim_rad: float = 0.052,
        fk_blindspot_dist_m: float = 0.36,
        fk_occlusion_prob: float = 0.25,
        imu_grav_bias_lim: float = 0.03,
        cam_dropout_prob: float = 0.0,
        cam_dropout_hold_max: int = 8,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dtype = dtype

        self.cam_zoh_period = max(1, int(cam_zoh_period))
        probs = torch.tensor(list(cam_delay_probs), dtype=torch.float32, device=self.device)
        if probs.numel() != 3 or float(probs.sum()) <= 0.0:
            probs = torch.tensor([0.15, 0.50, 0.35], dtype=torch.float32, device=self.device)
        self.cam_delay_probs = probs / probs.sum()
        self._delay_choices = torch.tensor([0, 2, 3], dtype=torch.long, device=self.device)

        self.cam_pos_bias_lim_m = float(cam_pos_bias_lim_m)
        self.cam_ori_bias_lim_rad = float(cam_ori_bias_lim_rad)
        self.fk_blindspot_dist_m = float(fk_blindspot_dist_m)
        self.fk_occlusion_prob = float(fk_occlusion_prob)
        self.imu_grav_bias_lim = float(imu_grav_bias_lim)
        self.cam_dropout_prob = float(cam_dropout_prob)
        self.cam_dropout_hold_max = max(1, int(cam_dropout_hold_max))

        # Ring buffer holds slots [0..3] where slot 0 is newest and slot 3 is 3 steps old
        self._hist_pos = torch.zeros(self.num_envs, 4, 3, dtype=self.dtype, device=self.device)
        self._hist_ori = torch.zeros(self.num_envs, 4, 6, dtype=self.dtype, device=self.device)
        self._zoh_pos = torch.zeros(self.num_envs, 3, dtype=self.dtype, device=self.device)
        self._zoh_ori = torch.zeros(self.num_envs, 6, dtype=self.dtype, device=self.device)

        self._pos_bias = torch.zeros(self.num_envs, 3, dtype=self.dtype, device=self.device)
        self._ori_bias_R = torch.eye(3, dtype=self.dtype, device=self.device).unsqueeze(0).expand(self.num_envs, 3, 3).clone()
        self._delay_steps = torch.full((self.num_envs,), 2, dtype=torch.long, device=self.device)
        self._zoh_phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._force_fk_on_contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._grav_bias = torch.zeros(self.num_envs, 3, dtype=self.dtype, device=self.device)
        self._dropout_remaining = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._needs_init = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        self._step_counter = -1
        self._cached_pos = torch.zeros(self.num_envs, 3, dtype=self.dtype, device=self.device)
        self._cached_ori = torch.zeros(self.num_envs, 6, dtype=self.dtype, device=self.device)
        self.reset()

    def reset(self, env_ids: Tensor | Sequence[int] | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        n = int(ids.numel())
        if n == 0:
            return

        delay_idx = torch.multinomial(self.cam_delay_probs, n, replacement=True)
        self._delay_steps[ids] = self._delay_choices[delay_idx]
        self._zoh_phase[ids] = torch.randint(0, self.cam_zoh_period, (n,), device=self.device)

        if self.cam_pos_bias_lim_m > 0.0:
            self._pos_bias[ids] = torch.empty(n, 3, dtype=self.dtype, device=self.device).uniform_(
                -self.cam_pos_bias_lim_m, self.cam_pos_bias_lim_m
            )
        else:
            self._pos_bias[ids] = 0.0

        if self.cam_ori_bias_lim_rad > 0.0:
            rpy = torch.empty(n, 3, dtype=self.dtype, device=self.device).uniform_(
                -self.cam_ori_bias_lim_rad, self.cam_ori_bias_lim_rad
            )
            self._ori_bias_R[ids] = _rpy_to_rotmat_torch(rpy)
        else:
            self._ori_bias_R[ids] = torch.eye(3, dtype=self.dtype, device=self.device)

        self._force_fk_on_contact[ids] = torch.rand(n, device=self.device) < self.fk_occlusion_prob

        if self.imu_grav_bias_lim > 0.0:
            self._grav_bias[ids] = torch.empty(n, 3, dtype=self.dtype, device=self.device).uniform_(
                -self.imu_grav_bias_lim, self.imu_grav_bias_lim
            )
        else:
            self._grav_bias[ids] = 0.0

        self._needs_init[ids] = True
        self._dropout_remaining[ids] = 0
        self._step_counter = -1

    def step_and_get(
        self,
        step_counter: int,
        true_pos_b: Tensor,
        true_rotmat_b: Tensor,
        palm_pos_b: Tensor,
        palm_ori_6d: Tensor,
        contact_label: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Advance camera ring buffer at most once per `step_counter` and return actor `(obj_pos_b, obj_ori_6d)`."""
        if int(step_counter) != self._step_counter:
            self._step_counter = int(step_counter)

            cam_pos = torch.matmul(self._ori_bias_R, true_pos_b.unsqueeze(-1)).squeeze(-1) + self._pos_bias
            cam_ori = rotmat_to_sugar_rot6d(torch.matmul(self._ori_bias_R, true_rotmat_b))

            init_mask = self._needs_init
            if init_mask.any():
                self._zoh_pos[init_mask] = cam_pos[init_mask]
                self._zoh_ori[init_mask] = cam_ori[init_mask]
                self._hist_pos[init_mask] = cam_pos[init_mask].unsqueeze(1).expand(-1, 4, -1)
                self._hist_ori[init_mask] = cam_ori[init_mask].unsqueeze(1).expand(-1, 4, -1)
                self._needs_init[init_mask] = False

            non_init = ~init_mask
            if non_init.any():
                refresh = non_init & (((int(step_counter) + self._zoh_phase) % self.cam_zoh_period) == 0)
                if self.cam_dropout_prob > 0.0:
                    self._dropout_remaining[non_init] = (self._dropout_remaining[non_init] - 1).clamp(min=0)
                    can_drop = non_init & (self._dropout_remaining == 0) & (~contact_label.bool())
                    if can_drop.any():
                        start_drop = can_drop & (torch.rand(self.num_envs, device=self.device) < self.cam_dropout_prob)
                        if start_drop.any():
                            n_drop = int(start_drop.sum().item())
                            self._dropout_remaining[start_drop] = torch.randint(
                                1, self.cam_dropout_hold_max + 1, (n_drop,), dtype=torch.long, device=self.device
                            )
                    refresh = refresh & (self._dropout_remaining == 0)
                if refresh.any():
                    self._zoh_pos[refresh] = cam_pos[refresh]
                    self._zoh_ori[refresh] = cam_ori[refresh]

                # Shift history right (slot 0 newest -> slot 3 oldest) for non-init envs
                self._hist_pos[non_init, 1:] = self._hist_pos[non_init, :-1].clone()
                self._hist_ori[non_init, 1:] = self._hist_ori[non_init, :-1].clone()
                self._hist_pos[non_init, 0] = self._zoh_pos[non_init]
                self._hist_ori[non_init, 0] = self._zoh_ori[non_init]

            env_idx = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            vis_pos = self._hist_pos[env_idx, self._delay_steps]
            vis_ori = self._hist_ori[env_idx, self._delay_steps]

            dist_b = torch.linalg.norm(true_pos_b, dim=-1)
            use_fk = contact_label.bool() & ((dist_b < self.fk_blindspot_dist_m) | self._force_fk_on_contact)
            self._cached_pos = torch.where(use_fk.unsqueeze(-1), palm_pos_b, vis_pos)
            self._cached_ori = torch.where(use_fk.unsqueeze(-1), palm_ori_6d, vis_ori)

        return self._cached_pos.clone(), self._cached_ori.clone()

    def corrupt_project_gravity(self, proj_grav: Tensor) -> Tensor:
        """Add episodic IMU gravity-projection bias and renormalize to unit sphere."""
        out = proj_grav + self._grav_bias
        return out / torch.linalg.norm(out, dim=-1, keepdim=True).clamp(min=1e-6)
