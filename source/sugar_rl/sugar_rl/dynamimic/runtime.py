"""Runtime helpers: actuator extraction, 200 Hz substep contact collector & TransitionBuffer.

Implements Sections 5.1, 6.2, and 6.5 of ``dynamimic_g1_carrybox_optimization_design.md``:
- ``ActuatorContext`` extracts live PD gains, effort/velocity limits, armature, and
  default joint positions (with fallback to calibrated G1 SDK constants).
- ``SubstepContactCollector`` collects 200 Hz (4 x 5 ms) world-frame contact forces
  across the 5 CarryBox contact pairs plus forbidden body contacts, setting explicit
  validity flags when any required sensor is missing or unreadable.
- ``TransitionBuffer`` stores real transitions for world-model & critic updates while
  strictly guaranteeing:
  1. Single-episode contiguous windows (never crossing episode reset boundaries)
  2. Pre-reset terminal state/observation preservation (no post-auto-reset pollution)
  3. External-push boundary marking so unmodeled pushes never corrupt world-model loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from sugar_rl.dynamimic.names import (
    COUPLED_STATE_DIM,
    DEFAULT_ACTION_SCALE_LIST,
    DEFAULT_ARMATURE_LIST,
    DEFAULT_EFFORT_LIMIT_LIST,
    DEFAULT_JOINT_POS_LIST,
    DEFAULT_KD_LIST,
    DEFAULT_KP_LIST,
    DEFAULT_VELOCITY_LIMIT_LIST,
    NUM_CONTACT_PAIRS,
    NUM_JOINTS,
    SUBSTEPS_PER_CTRL,
)


@dataclass
class ActuatorContext:
    """Resolved per-joint actuator parameters synced with the live IsaacLab / MuJoCo robot."""

    default_joint_pos: torch.Tensor   # (29,)
    action_scale: torch.Tensor        # (29,)
    kp: torch.Tensor                  # (29,)
    kd: torch.Tensor                  # (29,)
    effort_limit: torch.Tensor        # (29,)
    velocity_limit: torch.Tensor      # (29,)
    armature: torch.Tensor            # (29,)

    @classmethod
    def default_g1(cls, device: torch.device | str = "cpu") -> "ActuatorContext":
        dev = torch.device(device)
        return cls(
            default_joint_pos=torch.tensor(DEFAULT_JOINT_POS_LIST, dtype=torch.float32, device=dev),
            action_scale=torch.tensor(DEFAULT_ACTION_SCALE_LIST, dtype=torch.float32, device=dev),
            kp=torch.tensor(DEFAULT_KP_LIST, dtype=torch.float32, device=dev),
            kd=torch.tensor(DEFAULT_KD_LIST, dtype=torch.float32, device=dev),
            effort_limit=torch.tensor(DEFAULT_EFFORT_LIMIT_LIST, dtype=torch.float32, device=dev),
            velocity_limit=torch.tensor(DEFAULT_VELOCITY_LIMIT_LIST, dtype=torch.float32, device=dev),
            armature=torch.tensor(DEFAULT_ARMATURE_LIST, dtype=torch.float32, device=dev),
        )

    @classmethod
    def from_isaaclab_env(cls, env: Any, device: torch.device | str | None = None) -> "ActuatorContext":
        """Read live actuator & default-joint tensors directly from an IsaacLab env."""
        base = cls.default_g1(device=device or getattr(env, "device", "cpu"))
        try:
            robot = env.scene["robot"]
            data = robot.data
            if hasattr(data, "default_joint_pos"):
                base.default_joint_pos = data.default_joint_pos[0, :NUM_JOINTS].detach().to(base.kp.device).float()
            if hasattr(data, "joint_stiffness") and data.joint_stiffness is not None:
                base.kp = data.joint_stiffness[0, :NUM_JOINTS].detach().to(base.kp.device).float()
            if hasattr(data, "joint_damping") and data.joint_damping is not None:
                base.kd = data.joint_damping[0, :NUM_JOINTS].detach().to(base.kp.device).float()
            if hasattr(data, "joint_effort_limits") and data.joint_effort_limits is not None:
                base.effort_limit = data.joint_effort_limits[0, :NUM_JOINTS].detach().to(base.kp.device).float()
            if hasattr(data, "joint_vel_limits") and data.joint_vel_limits is not None:
                base.velocity_limit = data.joint_vel_limits[0, :NUM_JOINTS].detach().to(base.kp.device).float()
            if hasattr(data, "joint_armature") and data.joint_armature is not None:
                base.armature = data.joint_armature[0, :NUM_JOINTS].detach().to(base.kp.device).float()
        except Exception:
            pass
        return base


def extract_coupled_state_from_env(env: Any) -> torch.Tensor:
    """Pack live IsaacLab scene robot + object state into ``[num_envs, 84]``."""
    robot = env.scene["robot"].data
    obj = env.scene["obj"].data
    origins = env.scene.env_origins

    root_pos = robot.root_pos_w - origins
    root_quat = robot.root_quat_w
    joint_pos = robot.joint_pos[:, :NUM_JOINTS]
    root_lin_vel = robot.root_lin_vel_w
    root_ang_vel = robot.root_ang_vel_w
    joint_vel = robot.joint_vel[:, :NUM_JOINTS]
    obj_pos = obj.root_pos_w - origins
    obj_quat = obj.root_quat_w
    obj_lin_vel = obj.root_lin_vel_w
    obj_ang_vel = obj.root_ang_vel_w

    return torch.cat(
        [
            root_pos, root_quat, joint_pos,
            root_lin_vel, root_ang_vel, joint_vel,
            obj_pos, obj_quat, obj_lin_vel, obj_ang_vel,
        ],
        dim=-1,
    )


class SubstepContactCollector:
    """Collects 200 Hz (4 x 5 ms) world-frame contact forces & validity flags from IsaacLab.

    Order of the 5 contact pairs matches ``CONTACT_PAIR_NAMES``:
      0: ``left_foot_ground``
      1: ``right_foot_ground``
      2: ``left_palm_box``
      3: ``right_palm_box``
      4: ``box_ground``
    """

    def __init__(self, env: Any) -> None:
        self.env = env
        self.num_envs = int(env.num_envs)
        self.device = env.device
        self._substep_forces: list[torch.Tensor] = []
        self._substep_valid: list[torch.Tensor] = []

    def reset_control_step(self) -> None:
        self._substep_forces.clear()
        self._substep_valid.clear()

    def _read_sensor_force(self, sensor_name: str, body_substr: str | None = None) -> tuple[torch.Tensor, bool]:
        scene = self.env.scene
        if sensor_name not in scene.sensors:
            return torch.zeros(self.num_envs, 3, device=self.device), False
        sensor = scene.sensors[sensor_name]
        data = sensor.data
        if hasattr(data, "force_matrix_w") and data.force_matrix_w is not None:
            # shape: (num_envs, num_bodies, num_filtered, 3) -> sum over bodies & filtered
            vec = data.force_matrix_w.sum(dim=(1, 2))
            return vec.to(self.device).float(), True
        if hasattr(data, "net_forces_w") and data.net_forces_w is not None:
            forces = data.net_forces_w
            if body_substr is not None and hasattr(sensor, "body_names"):
                idxs = [i for i, n in enumerate(sensor.body_names) if body_substr in n]
                if idxs:
                    return forces[:, idxs, :].sum(dim=1).to(self.device).float(), True
            return forces.sum(dim=1).to(self.device).float(), True
        return torch.zeros(self.num_envs, 3, device=self.device), False

    def record_substep(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample all 5 contact pairs at the current 5 ms physics substep."""
        lf, lf_ok = self._read_sensor_force("contact_forces", "left_ankle_roll_link")
        rf, rf_ok = self._read_sensor_force("contact_forces", "right_ankle_roll_link")
        lp, lp_ok = self._read_sensor_force("left_hand_forces")
        rp, rp_ok = self._read_sensor_force("right_hand_forces")
        bg, bg_ok = self._read_sensor_force("box_ground_forces")

        forces = torch.stack([lf, rf, lp, rp, bg], dim=1)  # (E, 5, 3)
        valid = torch.tensor(
            [lf_ok, rf_ok, lp_ok, rp_ok, bg_ok],
            dtype=torch.bool,
            device=self.device,
        ).unsqueeze(0).expand(self.num_envs, NUM_CONTACT_PAIRS)
        self._substep_forces.append(forces)
        self._substep_valid.append(valid)
        return forces, valid

    def finalize_control_step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(forces[E, 4, 5, 3], valid[E, 4, 5])`` for the completed 20 ms control step."""
        if not self._substep_forces:
            f, v = self.record_substep()
            self._substep_forces = [f for _ in range(SUBSTEPS_PER_CTRL)]
            self._substep_valid = [v for _ in range(SUBSTEPS_PER_CTRL)]
        while len(self._substep_forces) < SUBSTEPS_PER_CTRL:
            self._substep_forces.append(self._substep_forces[-1])
            self._substep_valid.append(self._substep_valid[-1])
        forces = torch.stack(self._substep_forces[-SUBSTEPS_PER_CTRL:], dim=1)
        valid = torch.stack(self._substep_valid[-SUBSTEPS_PER_CTRL:], dim=1)
        self.reset_control_step()
        return forces, valid


class TransitionBuffer:
    """Episode-aware replay buffer preventing cross-reset and external-push contamination.

    Each stored transition tracks:
    - ``state`` ``[84]``, ``action`` ``[29]``, ``next_state`` ``[84]`` (STRICTLY pre-reset!)
    - ``obs`` ``[obs_dim]``, ``next_obs`` ``[obs_dim]`` (pre-reset terminal obs if done)
    - ``reward`` ``scalar``, ``terminated`` ``bool``, ``truncated`` ``bool``
    - ``episode_id`` ``int64`` (incremented on reset so multi-step windows never cross episodes)
    - ``push_flag`` ``bool`` (marks unmodeled external impulse steps -> excluded from WM windows)
    - ``forces`` ``[4, 5, 3]``, ``force_valid`` ``[4, 5]``, ``phase_id`` ``int64``
    """

    def __init__(
        self,
        capacity: int,
        num_envs: int,
        obs_dim: int,
        device: torch.device | str = "cpu",
    ) -> None:
        self.capacity = int(capacity)
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.device = torch.device(device)

        self.ptr = 0
        self.size = 0
        self._env_episode_id = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        self._next_episode_id = int(self.num_envs)

        T = self.capacity
        E = self.num_envs
        self.state = torch.zeros(T, E, COUPLED_STATE_DIM, dtype=torch.float32, device=self.device)
        self.action = torch.zeros(T, E, NUM_JOINTS, dtype=torch.float32, device=self.device)
        self.next_state = torch.zeros(T, E, COUPLED_STATE_DIM, dtype=torch.float32, device=self.device)
        self.obs = torch.zeros(T, E, obs_dim, dtype=torch.float32, device=self.device)
        self.next_obs = torch.zeros(T, E, obs_dim, dtype=torch.float32, device=self.device)
        self.reward = torch.zeros(T, E, dtype=torch.float32, device=self.device)
        self.terminated = torch.zeros(T, E, dtype=torch.bool, device=self.device)
        self.truncated = torch.zeros(T, E, dtype=torch.bool, device=self.device)
        self.push_flag = torch.zeros(T, E, dtype=torch.bool, device=self.device)
        self.episode_id = torch.zeros(T, E, dtype=torch.int64, device=self.device)
        self.phase_id = torch.zeros(T, E, dtype=torch.int64, device=self.device)
        self.forces = torch.zeros(T, E, SUBSTEPS_PER_CTRL, NUM_CONTACT_PAIRS, 3, dtype=torch.float32, device=self.device)
        self.force_valid = torch.zeros(T, E, SUBSTEPS_PER_CTRL, NUM_CONTACT_PAIRS, dtype=torch.bool, device=self.device)

    def add_step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        push_flag: torch.Tensor | None = None,
        forces: torch.Tensor | None = None,
        force_valid: torch.Tensor | None = None,
        phase_id: torch.Tensor | None = None,
    ) -> None:
        """Append one vectorized step across all ``num_envs`` (using pre-reset terminal states)."""
        idx = self.ptr
        self.state[idx].copy_(state.detach().to(self.device))
        self.action[idx].copy_(action.detach().to(self.device))
        self.next_state[idx].copy_(next_state.detach().to(self.device))
        self.obs[idx].copy_(obs.detach().to(self.device))
        self.next_obs[idx].copy_(next_obs.detach().to(self.device))
        self.reward[idx].copy_(reward.detach().to(self.device))
        term_b = terminated.detach().to(dtype=torch.bool, device=self.device)
        trunc_b = truncated.detach().to(dtype=torch.bool, device=self.device)
        self.terminated[idx].copy_(term_b)
        self.truncated[idx].copy_(trunc_b)
        self.episode_id[idx].copy_(self._env_episode_id)

        if push_flag is not None:
            self.push_flag[idx].copy_(push_flag.detach().to(dtype=torch.bool, device=self.device))
        else:
            self.push_flag[idx].zero_()

        if forces is not None:
            self.forces[idx].copy_(forces.detach().to(self.device))
        else:
            self.forces[idx].zero_()

        if force_valid is not None:
            self.force_valid[idx].copy_(force_valid.detach().to(dtype=torch.bool, device=self.device))
        else:
            self.force_valid[idx].zero_()

        if phase_id is not None:
            self.phase_id[idx].copy_(phase_id.detach().to(dtype=torch.int64, device=self.device))
        else:
            self.phase_id[idx].zero_()

        # Advance episode IDs for any env that ended this step so the NEXT step cannot bridge episodes
        done_envs = (term_b | trunc_b).nonzero(as_tuple=False).squeeze(-1)
        for e in done_envs.tolist():
            self._env_episode_id[e] = self._next_episode_id
            self._next_episode_id += 1

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample_contiguous_windows(
        self,
        batch_size: int,
        window_len: int,
        exclude_push: bool = True,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Sample ``[B, H, ...]`` strictly contiguous single-episode windows without wrap/reset/push."""
        dev = self.device if device is None else torch.device(device)
        H = int(window_len)
        if self.size < H:
            return None

        # Valid chronological indices in ring buffer order
        if self.size < self.capacity:
            order = torch.arange(0, self.size, device=self.device)
        else:
            order = torch.cat(
                [torch.arange(self.ptr, self.capacity, device=self.device), torch.arange(0, self.ptr, device=self.device)]
            )

        max_start = len(order) - H
        if max_start < 0:
            return None

        # Gather valid (start_pos, env_id) candidates
        valid_pairs: list[tuple[int, int]] = []
        ep_chron = self.episode_id[order]        # (L, E)
        done_chron = self.terminated[order] | self.truncated[order]
        push_chron = self.push_flag[order]

        for s in range(max_start + 1):
            ep0 = ep_chron[s]
            same_ep = (ep_chron[s : s + H] == ep0.unsqueeze(0)).all(dim=0)
            # No internal done before the final step of the window
            no_mid_done = ~done_chron[s : s + H - 1].any(dim=0) if H > 1 else torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            ok = same_ep & no_mid_done
            if exclude_push:
                ok = ok & (~push_chron[s : s + H].any(dim=0))
            for e in ok.nonzero(as_tuple=False).squeeze(-1).tolist():
                valid_pairs.append((s, e))

        if not valid_pairs:
            return None

        chosen = torch.randint(0, len(valid_pairs), (batch_size,))
        t_indices = []
        e_indices = []
        for idx in chosen.tolist():
            s, e = valid_pairs[idx]
            t_indices.append(order[s : s + H])
            e_indices.append(e)

        t_idx = torch.stack(t_indices, dim=0)                                        # (B, H)
        e_idx = torch.tensor(e_indices, dtype=torch.long, device=self.device).unsqueeze(1).expand(-1, H)

        return {
            "state": self.state[t_idx, e_idx].to(dev),
            "action": self.action[t_idx, e_idx].to(dev),
            "next_state": self.next_state[t_idx, e_idx].to(dev),
            "obs": self.obs[t_idx, e_idx].to(dev),
            "next_obs": self.next_obs[t_idx, e_idx].to(dev),
            "reward": self.reward[t_idx, e_idx].to(dev),
            "terminated": self.terminated[t_idx, e_idx].to(dev),
            "truncated": self.truncated[t_idx, e_idx].to(dev),
            "forces": self.forces[t_idx, e_idx].to(dev),
            "force_valid": self.force_valid[t_idx, e_idx].to(dev),
            "phase_id": self.phase_id[t_idx, e_idx].to(dev),
        }

    def sample_transitions(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Sample flat single-step transitions for critic / TD / KL updates."""
        win = self.sample_contiguous_windows(batch_size=batch_size, window_len=1, exclude_push=False, device=device)
        if win is None:
            return None
        return {k: v[:, 0] for k, v in win.items()}
