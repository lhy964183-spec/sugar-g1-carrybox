"""Exact 510-dim Tracker deployable observation builder with per-term 5-frame history.

Reconstructs SUGAR's ``BaseObservationsCfg.TrackerCfg`` (510 dims) purely in PyTorch
with zero ``isaaclab``/``omni`` dependencies, enforcing Section 6.4 parity semantics:
- History terms are grouped per observation term (oldest -> newest)
- On reset, all 5 history slots are filled with frame 0
- Uniform observation noise is sampled ONCE per newly arrived frame and reused
  verbatim as that frame shifts through the 5-frame history buffer
- Supports differentiable history stepping for Stage 2 DynaMimic BPTT rollouts

Exact field layout (verified against ``base_tracker_env_cfg.py`` & ``base_inference_env_cfg.py``):
1. ``command`` (36): ``ref_joint_pos(29) + root_lin_vel_b(3) + root_ang_vel_b(3) + contact_label(1)``
2. ``base_ang_vel_history`` (5 * 3  =  15)  -- pelvis ang vel in pelvis frame
3. ``joint_pos_history``    (5 * 29 = 145)  -- joint_pos - default_joint_pos
4. ``joint_vel_history``    (5 * 29 = 145)  -- joint_vel
5. ``actions_history``      (5 * 29 = 145)  -- last_action
6. ``project_gravity``      (5 * 3  =  15)  -- quat_apply_inv(root_quat_w, [0, 0, -1])
7. ``obj_pos_b``            (3)             -- current obj pos in robot anchor (torso) frame
8. ``obj_ori_b``            (6)             -- current obj ori (first 2 cols of R) in robot anchor frame
Total: 510 dims.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from sugar_rl.dynamimic.dynamics import quat_apply_inv, quat_normalize
from sugar_rl.dynamimic.names import (
    COUPLED_STATE_DIM,
    DEFAULT_JOINT_POS_LIST,
    GENERATOR_CMD_DIM,
    NUM_JOINTS,
    TRACKER_HISTORY_LENGTH,
    TRACKER_OBS_DIM,
)
from sugar_rl.dynamimic.obs_rebuild import (
    ANCHOR_TRACKED_INDEX,
    differentiable_g1_tracked_fk,
    quat_to_rot6d,
    subtract_frame_transforms,
)

TRACKER_FIELD_SPECS: tuple[tuple[str, int], ...] = (
    ("command", GENERATOR_CMD_DIM),
    ("base_ang_vel_history", TRACKER_HISTORY_LENGTH * 3),
    ("joint_pos_history", TRACKER_HISTORY_LENGTH * NUM_JOINTS),
    ("joint_vel_history", TRACKER_HISTORY_LENGTH * NUM_JOINTS),
    ("actions_history", TRACKER_HISTORY_LENGTH * NUM_JOINTS),
    ("project_gravity", TRACKER_HISTORY_LENGTH * 3),
    ("obj_pos_b", 3),
    ("obj_ori_b", 6),
)


def _build_slices(specs: tuple[tuple[str, int], ...]) -> dict[str, slice]:
    out: dict[str, slice] = {}
    offset = 0
    for name, dim in specs:
        out[name] = slice(offset, offset + dim)
        offset += dim
    return out


TRACKER_OBS_SLICES: dict[str, slice] = _build_slices(TRACKER_FIELD_SPECS)
assert sum(d for _, d in TRACKER_FIELD_SPECS) == TRACKER_OBS_DIM


@dataclass(frozen=True)
class TrackerNoiseCfg:
    """Additive uniform noise amplitudes ``[-amp, +amp]`` matching SUGAR configs."""

    ref_joint_pos: float = 0.0
    root_lin_vel_b: float = 0.0
    root_ang_vel_b: float = 0.0
    base_ang_vel: float = 0.0
    joint_pos: float = 0.0
    joint_vel: float = 0.0
    project_gravity: float = 0.0
    obj_pos_b: float = 0.0
    obj_ori_b: float = 0.0

    @classmethod
    def clean(cls) -> "TrackerNoiseCfg":
        return cls()

    @classmethod
    def train(cls) -> "TrackerNoiseCfg":
        """Matches ``base_tracker_env_cfg.py``."""
        return cls(
            ref_joint_pos=0.01,
            root_lin_vel_b=0.05,
            root_ang_vel_b=0.1,
            base_ang_vel=0.2,
            joint_pos=0.01,
            joint_vel=0.5,
            project_gravity=0.2,
            obj_pos_b=0.05,
            obj_ori_b=0.1,
        )

    @classmethod
    def inference(cls) -> "TrackerNoiseCfg":
        """Matches ``base_inference_env_cfg.py``."""
        return cls(
            ref_joint_pos=0.0,
            root_lin_vel_b=0.0,
            root_ang_vel_b=0.0,
            base_ang_vel=0.2,
            joint_pos=0.01,
            joint_vel=0.5,
            project_gravity=0.2,
            obj_pos_b=0.02,
            obj_ori_b=0.1,
        )


def _add_uniform_noise(
    x: torch.Tensor,
    amp: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if amp <= 0.0:
        return x
    noise = torch.empty_like(x).uniform_(-amp, amp, generator=generator)
    return x + noise


@dataclass
class TrackerHistoryState:
    """Functional snapshot of the 5-frame per-term history buffers (oldest -> newest)."""

    base_ang_vel: torch.Tensor     # (B, H, 3)
    joint_pos: torch.Tensor        # (B, H, 29)
    joint_vel: torch.Tensor        # (B, H, 29)
    actions: torch.Tensor          # (B, H, 29)
    project_gravity: torch.Tensor  # (B, H, 3)

    def clone(self) -> "TrackerHistoryState":
        return TrackerHistoryState(
            base_ang_vel=self.base_ang_vel.clone(),
            joint_pos=self.joint_pos.clone(),
            joint_vel=self.joint_vel.clone(),
            actions=self.actions.clone(),
            project_gravity=self.project_gravity.clone(),
        )

    def detach(self) -> "TrackerHistoryState":
        return TrackerHistoryState(
            base_ang_vel=self.base_ang_vel.detach(),
            joint_pos=self.joint_pos.detach(),
            joint_vel=self.joint_vel.detach(),
            actions=self.actions.detach(),
            project_gravity=self.project_gravity.detach(),
        )


class TrackerObsBuilder:
    """Stateful & differentiable 510-dim Tracker observation builder."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        history_length: int = TRACKER_HISTORY_LENGTH,
        noise_cfg: TrackerNoiseCfg | None = None,
        default_joint_pos: torch.Tensor | list[float] | None = None,
        sdk_to_sim_idx: torch.Tensor | list[int] | None = None,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dtype = dtype
        self.history_length = int(history_length)
        self.noise_cfg = noise_cfg if noise_cfg is not None else TrackerNoiseCfg.clean()
        djp = DEFAULT_JOINT_POS_LIST if default_joint_pos is None else default_joint_pos
        self.default_joint_pos = torch.as_tensor(djp, dtype=dtype, device=self.device)
        self.sdk_to_sim_idx = (
            torch.as_tensor(sdk_to_sim_idx, dtype=torch.long, device=self.device)
            if sdk_to_sim_idx is not None
            else None
        )
        self.history: TrackerHistoryState = self._allocate_empty(self.num_envs)

    def _allocate_empty(self, batch_size: int) -> TrackerHistoryState:
        H = self.history_length
        return TrackerHistoryState(
            base_ang_vel=torch.zeros(batch_size, H, 3, device=self.device, dtype=self.dtype),
            joint_pos=torch.zeros(batch_size, H, NUM_JOINTS, device=self.device, dtype=self.dtype),
            joint_vel=torch.zeros(batch_size, H, NUM_JOINTS, device=self.device, dtype=self.dtype),
            actions=torch.zeros(batch_size, H, NUM_JOINTS, device=self.device, dtype=self.dtype),
            project_gravity=torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=self.dtype)
            .view(1, 1, 3)
            .expand(batch_size, H, 3)
            .clone(),
        )

    def _extract_single_frame_terms(
        self,
        state: torch.Tensor,
        last_action: torch.Tensor,
        anchor_pos_w: torch.Tensor | None = None,
        anchor_quat_w: torch.Tensor | None = None,
        default_joint_pos: torch.Tensor | None = None,
        enable_noise: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        if state.shape[-1] != COUPLED_STATE_DIM:
            raise ValueError(f"Expected state dim {COUPLED_STATE_DIM}, got {state.shape[-1]}")

        B = state.shape[0]
        root_pos_w = state[:, 0:3]
        root_quat_w = quat_normalize(state[:, 3:7])
        joint_pos = state[:, 7:36]
        root_ang_vel_w = state[:, 39:42]
        joint_vel = state[:, 42:71]
        obj_pos_w = state[:, 71:74]
        obj_quat_w = quat_normalize(state[:, 74:78])

        if anchor_pos_w is None or anchor_quat_w is None:
            fk_pos, fk_quat = differentiable_g1_tracked_fk(root_pos_w, root_quat_w, joint_pos)
            anchor_pos_w = fk_pos[:, ANCHOR_TRACKED_INDEX] if anchor_pos_w is None else anchor_pos_w
            anchor_quat_w = fk_quat[:, ANCHOR_TRACKED_INDEX] if anchor_quat_w is None else anchor_quat_w
        anchor_quat_w = quat_normalize(anchor_quat_w)

        djp = self.default_joint_pos.to(device=state.device, dtype=state.dtype)
        if default_joint_pos is not None:
            djp = default_joint_pos.to(device=state.device, dtype=state.dtype)

        sim_idx = self.sdk_to_sim_idx.to(device=state.device) if self.sdk_to_sim_idx is not None else None
        base_ang_vel_b = quat_apply_inv(root_quat_w, root_ang_vel_w)
        joint_pos_rel = (joint_pos - djp)[..., sim_idx] if sim_idx is not None else (joint_pos - djp)
        joint_vel_rel = joint_vel[..., sim_idx] if sim_idx is not None else joint_vel
        gravity_w = torch.tensor([0.0, 0.0, -1.0], device=state.device, dtype=state.dtype).expand(B, 3)
        proj_grav = quat_apply_inv(root_quat_w, gravity_w)
        cur_obj_pos_b, cur_obj_ori_b = subtract_frame_transforms(
            anchor_pos_w, anchor_quat_w, obj_pos_w, obj_quat_w
        )
        cur_obj_ori_6d = quat_to_rot6d(cur_obj_ori_b)

        if enable_noise:
            cfg = self.noise_cfg
            base_ang_vel_b = _add_uniform_noise(base_ang_vel_b, cfg.base_ang_vel, generator)
            joint_pos_rel = _add_uniform_noise(joint_pos_rel, cfg.joint_pos, generator)
            joint_vel_rel = _add_uniform_noise(joint_vel_rel, cfg.joint_vel, generator)
            proj_grav = _add_uniform_noise(proj_grav, cfg.project_gravity, generator)
            cur_obj_pos_b = _add_uniform_noise(cur_obj_pos_b, cfg.obj_pos_b, generator)
            cur_obj_ori_6d = _add_uniform_noise(cur_obj_ori_6d, cfg.obj_ori_b, generator)

        return {
            "base_ang_vel": base_ang_vel_b,
            "joint_pos": joint_pos_rel,
            "joint_vel": joint_vel_rel,
            "actions": last_action,
            "project_gravity": proj_grav,
            "obj_pos_b": cur_obj_pos_b,
            "obj_ori_b": cur_obj_ori_6d,
        }

    def _noise_command(
        self,
        command_36: torch.Tensor,
        enable_noise: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if command_36.shape[-1] != GENERATOR_CMD_DIM:
            raise ValueError(f"Expected command dim {GENERATOR_CMD_DIM}, got {command_36.shape[-1]}")
        ref_jp = command_36[:, 0:29]
        if self.sdk_to_sim_idx is not None:
            ref_jp = ref_jp[..., self.sdk_to_sim_idx.to(device=command_36.device)]
        ref_lv = command_36[:, 29:32]
        ref_av = command_36[:, 32:35]
        contact = command_36[:, 35:36]
        if enable_noise:
            cfg = self.noise_cfg
            ref_jp = _add_uniform_noise(ref_jp, cfg.ref_joint_pos, generator)
            ref_lv = _add_uniform_noise(ref_lv, cfg.root_lin_vel_b, generator)
            ref_av = _add_uniform_noise(ref_av, cfg.root_ang_vel_b, generator)
        return torch.cat([ref_jp, ref_lv, ref_av, contact], dim=-1)

    @staticmethod
    def _assemble_obs(
        command_36: torch.Tensor,
        history: TrackerHistoryState,
        obj_pos_b: torch.Tensor,
        obj_ori_b: torch.Tensor,
    ) -> torch.Tensor:
        B = command_36.shape[0]
        obs = torch.cat(
            [
                command_36,
                history.base_ang_vel.reshape(B, -1),
                history.joint_pos.reshape(B, -1),
                history.joint_vel.reshape(B, -1),
                history.actions.reshape(B, -1),
                history.project_gravity.reshape(B, -1),
                obj_pos_b,
                obj_ori_b,
            ],
            dim=-1,
        )
        if obs.shape[-1] != TRACKER_OBS_DIM:
            raise RuntimeError(f"Assembled Tracker obs dim {obs.shape[-1]} != {TRACKER_OBS_DIM}")
        return obs

    def reset_from_state(
        self,
        state: torch.Tensor,
        command_36: torch.Tensor,
        last_action: torch.Tensor,
        env_ids: torch.Tensor | None = None,
        anchor_pos_w: torch.Tensor | None = None,
        anchor_quat_w: torch.Tensor | None = None,
        default_joint_pos: torch.Tensor | None = None,
        enable_noise: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Reset specified envs (or all envs), filling all 5 history slots with frame 0."""
        terms = self._extract_single_frame_terms(
            state=state,
            last_action=last_action,
            anchor_pos_w=anchor_pos_w,
            anchor_quat_w=anchor_quat_w,
            default_joint_pos=default_joint_pos,
            enable_noise=enable_noise,
            generator=generator,
        )
        cmd = self._noise_command(command_36, enable_noise=enable_noise, generator=generator)
        H = self.history_length

        if env_ids is None:
            if state.shape[0] != self.num_envs:
                self.num_envs = state.shape[0]
                self.history = self._allocate_empty(self.num_envs)
            self.history = TrackerHistoryState(
                base_ang_vel=terms["base_ang_vel"].unsqueeze(1).expand(-1, H, -1).clone(),
                joint_pos=terms["joint_pos"].unsqueeze(1).expand(-1, H, -1).clone(),
                joint_vel=terms["joint_vel"].unsqueeze(1).expand(-1, H, -1).clone(),
                actions=terms["actions"].unsqueeze(1).expand(-1, H, -1).clone(),
                project_gravity=terms["project_gravity"].unsqueeze(1).expand(-1, H, -1).clone(),
            )
            return self._assemble_obs(cmd, self.history, terms["obj_pos_b"], terms["obj_ori_b"])

        self.history.base_ang_vel[env_ids] = terms["base_ang_vel"].unsqueeze(1).expand(-1, H, -1)
        self.history.joint_pos[env_ids] = terms["joint_pos"].unsqueeze(1).expand(-1, H, -1)
        self.history.joint_vel[env_ids] = terms["joint_vel"].unsqueeze(1).expand(-1, H, -1)
        self.history.actions[env_ids] = terms["actions"].unsqueeze(1).expand(-1, H, -1)
        self.history.project_gravity[env_ids] = terms["project_gravity"].unsqueeze(1).expand(-1, H, -1)
        sub_hist = TrackerHistoryState(
            base_ang_vel=self.history.base_ang_vel[env_ids],
            joint_pos=self.history.joint_pos[env_ids],
            joint_vel=self.history.joint_vel[env_ids],
            actions=self.history.actions[env_ids],
            project_gravity=self.history.project_gravity[env_ids],
        )
        return self._assemble_obs(cmd, sub_hist, terms["obj_pos_b"], terms["obj_ori_b"])

    def step(
        self,
        state: torch.Tensor,
        command_36: torch.Tensor,
        last_action: torch.Tensor,
        anchor_pos_w: torch.Tensor | None = None,
        anchor_quat_w: torch.Tensor | None = None,
        default_joint_pos: torch.Tensor | None = None,
        enable_noise: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Roll history left by 1, append newly noised frame at slot -1, return ``[B, 510]``."""
        obs, new_history = self.step_functional(
            history=self.history,
            state=state,
            command_36=command_36,
            last_action=last_action,
            anchor_pos_w=anchor_pos_w,
            anchor_quat_w=anchor_quat_w,
            default_joint_pos=default_joint_pos,
            enable_noise=enable_noise,
            generator=generator,
        )
        self.history = new_history
        return obs

    def step_functional(
        self,
        history: TrackerHistoryState,
        state: torch.Tensor,
        command_36: torch.Tensor,
        last_action: torch.Tensor,
        anchor_pos_w: torch.Tensor | None = None,
        anchor_quat_w: torch.Tensor | None = None,
        default_joint_pos: torch.Tensor | None = None,
        enable_noise: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, TrackerHistoryState]:
        """Pure functional (autograd-safe) history shift + 510-dim Tracker obs assembly.

        Crucially, past history frames in ``history`` are NEVER re-noised; only the
        newly pushed frame receives fresh noise, matching IsaacLab's ``CircularBuffer``
        noise-once-reuse semantics.
        """
        terms = self._extract_single_frame_terms(
            state=state,
            last_action=last_action,
            anchor_pos_w=anchor_pos_w,
            anchor_quat_w=anchor_quat_w,
            default_joint_pos=default_joint_pos,
            enable_noise=enable_noise,
            generator=generator,
        )
        cmd = self._noise_command(command_36, enable_noise=enable_noise, generator=generator)

        new_history = TrackerHistoryState(
            base_ang_vel=torch.cat([history.base_ang_vel[:, 1:], terms["base_ang_vel"].unsqueeze(1)], dim=1),
            joint_pos=torch.cat([history.joint_pos[:, 1:], terms["joint_pos"].unsqueeze(1)], dim=1),
            joint_vel=torch.cat([history.joint_vel[:, 1:], terms["joint_vel"].unsqueeze(1)], dim=1),
            actions=torch.cat([history.actions[:, 1:], terms["actions"].unsqueeze(1)], dim=1),
            project_gravity=torch.cat(
                [history.project_gravity[:, 1:], terms["project_gravity"].unsqueeze(1)], dim=1
            ),
        )
        obs = self._assemble_obs(cmd, new_history, terms["obj_pos_b"], terms["obj_ori_b"])
        return obs, new_history

    def get_history_snapshot(self) -> TrackerHistoryState:
        return self.history.clone()

    def set_history_snapshot(self, snapshot: TrackerHistoryState) -> None:
        self.history = snapshot.clone()


def extract_tracker_field_slices(obs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Slice an ``[*, 510]`` Tracker observation tensor into its 8 named fields."""
    if obs.shape[-1] != TRACKER_OBS_DIM:
        raise ValueError(f"Expected last dim {TRACKER_OBS_DIM}, got {obs.shape[-1]}")
    return {name: obs[..., sl] for name, sl in TRACKER_OBS_SLICES.items()}


def verify_tracker_obs_parity(
    rebuilt_obs: torch.Tensor,
    env_obs: torch.Tensor,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Field-by-field parity check for 510-dim Tracker observations."""
    rebuilt_fields = extract_tracker_field_slices(rebuilt_obs)
    env_fields = extract_tracker_field_slices(env_obs)
    per_field: dict[str, dict[str, float | bool]] = {}
    overall_max = 0.0
    all_passed = True
    for name, _ in TRACKER_FIELD_SPECS:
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
        "obs_dim": TRACKER_OBS_DIM,
        "per_field": per_field,
    }
