"""Stage 1 (Refiner) & Stage 2 (Tracker) DynaMimic trainer, checkpointing & TensorBoard.

Implements Sections 6 & 7 of ``dynamimic_g1_carrybox_optimization_design.md`` and
Sections 5.1-5.4 of ``dynamimic_g1_carrybox_colab_mujoco_full_plan.md``:
- ``DynaMimicActorCritic`` with exact RSL-RL / ``BCPPO`` compatible state-dict keys
  (``actor.0.weight``, ``actor.2.weight``, ``actor.4.weight``, ``actor.6.weight``,
  ``critic.*``, and positive finite ``std`` of shape ``(29,)``)
- Stage 1 Refiner loop:
  real collect -> WM fit (``wm_updates``, multi-step window 1->4->8, ``horizon_by_phase``)
  -> frozen-WM differentiable BPTT with reparameterized Gaussian actions + target critic
  -> critic TD(lambda) / bootstrap update (time-limit truncation bootstraps, true term does not)
- Stage 2 Tracker loop:
  WM init (inherit Stage 1 WM or ``--independent-wm``) -> frozen Stage 1 Teacher KL
  distillation -> WM & critic adaptation -> joint BPTT + decaying KL -> optional budgeted
  PhysX fine-tune
- Resumable checkpoints (``fresh_environment_and_replay``), ``stage_state.json`` cursor,
  2-consecutive-pass gate, ``training.jsonl`` + TensorBoard ``SummaryWriter`` +
  ``rebuild_tensorboard_from_jsonl()``, and verified exports:
  1. Resumable DynaMimic checkpoint
  2. ``teacher_frozen.pt`` (verified against ``build_teacher`` + fixed-input equivalence)
  3. ``wm_dynamimic.pt`` (with ``world_contract`` & running normalizer)
  4. ``model_{iter}.pt`` (directly playable by ``scripts/sugar_rl/play.py``)
"""

from __future__ import annotations

from collections import deque
import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sugar_rl.dynamimic.dynamics import DynaMimicWorldModel, PhysicsContext
from sugar_rl.dynamimic.names import (
    BoxSpec,
    COUPLED_STATE_DIM,
    NUM_JOINTS,
    PHASE_NAMES,
    REFINER_OBS_DIM,
    TRACKER_OBS_DIM,
    sha256_file,
)
from sugar_rl.dynamimic.obs_rebuild import ObsRebuilder, RefinerFutureRef
from sugar_rl.dynamimic.qualification import compute_carrybox_phase_rewards
from sugar_rl.dynamimic.runtime import TransitionBuffer
from sugar_rl.dynamimic.tracker_obs import TrackerHistoryState, TrackerObsBuilder

DEFAULT_HORIZON_BY_PHASE: dict[str, int] = {
    "approach": 12,
    "grasp": 8,
    "lift": 8,
    "carry": 12,
    "place": 8,
    "release": 8,
}


def parse_horizon_by_phase(spec: str | dict[str, int] | None) -> dict[str, int]:
    """Parse CLI ``--horizon-by-phase approach=12,grasp=8,...`` into a full 6-phase map."""
    out = dict(DEFAULT_HORIZON_BY_PHASE)
    if spec is None:
        return out
    if isinstance(spec, dict):
        for k, v in spec.items():
            out[str(k)] = max(1, int(v))
        return out
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --horizon-by-phase token '{part}'; expected phase=int")
        k, v = part.split("=", 1)
        k = k.strip()
        if k not in out:
            raise ValueError(f"Unknown phase '{k}'; expected one of {list(PHASE_NAMES)}")
        out[k] = max(1, int(v.strip()))
    return out


def _build_elu_mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    in_d = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(in_d, h))
        layers.append(nn.ELU())
        in_d = h
    layers.append(nn.Linear(in_d, output_dim))
    return nn.Sequential(*layers)


class DynaMimicActorCritic(nn.Module):
    """Actor-Critic whose ``state_dict()`` matches RSL-RL ``ActorCritic`` & ``BCPPO`` keys.

    Keys guaranteed:
    - ``actor.0.weight``, ``actor.0.bias``, ``actor.2.*``, ``actor.4.*``, ``actor.6.*``
    - ``critic.0.weight``, ..., ``critic.6.bias``
    - ``std`` parameter of shape ``(num_actions,)`` (kept strictly positive & finite)
    """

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

    def clamp_std_(self, min_std: float = 1e-2, max_std: float = 2.0) -> None:
        with torch.no_grad():
            self.std.clamp_(min=min_std, max=max_std)

    def act_mean(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.actor(actor_obs)

    def act_reparameterized(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reparameterized Gaussian sample ``a = mu + sigma * eps`` for differentiable BPTT."""
        mu = self.actor(actor_obs)
        sigma = self.std.clamp(min=1e-2, max=2.0)
        eps = torch.randn_like(mu)
        return mu + eps * sigma, mu, sigma

    def evaluate(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)

    def export_rsl_rl_state_dict(self) -> dict[str, torch.Tensor]:
        """Return clean CPU state dict compatible with RSL-RL ``OnPolicyRunner`` & ``BCPPO``."""
        self.clamp_std_()
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}


@dataclass
class DynaMimicStageConfig:
    """Hyperparameters & schedule for Stage 1 (Refiner) or Stage 2 (Tracker)."""

    stage: str = "refiner"                     # refiner | tracker
    actor_obs_dim: int = REFINER_OBS_DIM
    critic_obs_dim: int = REFINER_OBS_DIM
    num_actions: int = NUM_JOINTS
    hidden_dims: tuple[int, ...] = (512, 256, 128)
    gamma: float = 0.99
    gae_lambda: float = 0.95
    wm_lr: float = 3e-4
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    target_tau: float = 0.005
    grad_clip_norm: float = 1.0
    wm_updates: int = 8
    wm_batch_size: int = 64
    bptt_batch_size: int = 64
    critic_updates: int = 4
    entropy_coef: float = 1e-3
    kl_distill_coef_start: float = 1.0
    kl_distill_coef_end: float = 0.05
    kl_decay_steps: int = 500
    horizon_by_phase: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_HORIZON_BY_PHASE))
    window_schedule_steps: tuple[int, int] = (200, 500)  # step < 200 -> 1, < 500 -> 4, >= 500 -> 8
    wm_warmup_iters: int = 30                            # Fit WM + Critic first before enabling Actor BPTT
    bptt_ramp_iters: int = 50                            # First N post-warmup iters cap BPTT horizon at 4
    seed: int = 42
    device: str = "cpu"

    def wm_window_len(self, iteration: int) -> int:
        s1, s2 = self.window_schedule_steps
        if iteration < s1:
            return 1
        if iteration < s2:
            return 4
        return 8

    def bptt_horizon_cap(self, iteration: int) -> int | None:
        if iteration < self.wm_warmup_iters:
            return 0
        if self.bptt_ramp_iters > 0 and (iteration - self.wm_warmup_iters) < self.bptt_ramp_iters:
            return 4
        return None

    def current_kl_coef(self, iteration: int) -> float:
        if self.stage != "tracker":
            return 0.0
        frac = min(1.0, max(0.0, float(iteration) / max(1, self.kl_decay_steps)))
        return self.kl_distill_coef_start * (1.0 - frac) + self.kl_distill_coef_end * frac


def gaussian_kl_teacher_to_student(
    mu_t: torch.Tensor,
    std_t: torch.Tensor,
    mu_s: torch.Tensor,
    std_s: torch.Tensor,
) -> torch.Tensor:
    """Exact ``KL(N(mu_t, std_t^2) || N(mu_s, std_s^2))`` matching ``BCPPO``."""
    std_t_c = std_t.clamp(min=1e-4)
    std_s_c = std_s.clamp(min=1e-4)
    kl = (
        torch.log(std_s_c / std_t_c)
        + (std_t_c.pow(2) + (mu_t - mu_s).pow(2)) / (2.0 * std_s_c.pow(2))
        - 0.5
    )
    return kl.sum(dim=-1).mean()


def verify_teacher_export_equivalence(
    teacher_ckpt_path: str | Path,
    source_policy: DynaMimicActorCritic,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Validate exported ``teacher_frozen.pt`` loads identically and matches fixed-input outputs."""
    ckpt = torch.load(teacher_ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    actor_keys = sorted([k for k in sd if k.startswith("actor.") and k.endswith(".weight")], key=lambda x: int(x.split(".")[1]))
    in_dim = int(sd[actor_keys[0]].shape[1])
    out_dim = int(sd[actor_keys[-1]].shape[0])
    hidden = tuple(int(sd[k].shape[0]) for k in actor_keys[:-1])
    std = sd["std"]
    if std.shape != (out_dim,) or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError(f"Invalid exported teacher std: shape={tuple(std.shape)}")

    reloaded = _build_elu_mlp(in_dim, hidden, out_dim)
    reloaded.load_state_dict({k.replace("actor.", ""): v for k, v in sd.items() if k.startswith("actor.")})
    reloaded.eval()

    gen = torch.Generator().manual_seed(12345)
    probe = torch.randn(4, in_dim, generator=gen)
    with torch.no_grad():
        y_src = source_policy.actor.to("cpu")(probe)
        y_rel = reloaded(probe)
        max_diff = float((y_src - y_rel).abs().max().item())

    if max_diff > atol:
        raise RuntimeError(f"Teacher export equivalence failed: max_diff={max_diff:.3e} > {atol}")

    return {
        "passed": True,
        "max_abs_diff": max_diff,
        "input_dim": in_dim,
        "hidden_dims": list(hidden),
        "output_dim": out_dim,
        "std_min": float(std.min().item()),
        "std_max": float(std.max().item()),
        "sha256": sha256_file(teacher_ckpt_path),
    }


_TB_LOSS_KEYS = frozenset(
    {"actor_loss", "critic_loss", "kl_loss", "kl_coef", "imagined_return", "bptt_horizon"}
)
_TB_SKIP_KEYS = frozenset({"iteration", "timestamp"})


def format_tb_tag(key: str) -> str | None:
    """Map flat or hierarchical metric keys into clean TensorBoard panel groups.

    Preserves existing flat keys in ``training.jsonl`` for backward compatibility while
    organizing TensorBoard scalars under collapsible sections:
    ``Task/``, ``Tracking/``, ``Episode/``, ``Contact/``, ``Reward/``, ``Termination/``,
    ``Loss/``, ``WorldModel/``, ``Policy/``, ``Perf/``.
    """
    if key in _TB_SKIP_KEYS:
        return None
    if "/" in key:
        return key
    if key.startswith("wm_"):
        return f"WorldModel/{key}"
    if key in _TB_LOSS_KEYS:
        return f"Loss/{key}"
    if key.startswith("policy_"):
        return f"Policy/{key}"
    if key == "true_substeps_captured":
        return "Contact/true_substeps_captured"
    if key == "wall_clock_s":
        return "Perf/wall_clock_s"
    if key == "step":
        return "Perf/total_env_steps"
    return f"Misc/{key}"


def _quat_geodesic_deg(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Batch quaternion geodesic angle in degrees (handles ``q`` / ``-q`` double cover)."""
    q1n = F.normalize(q1, dim=-1, eps=1e-8)
    q2n = F.normalize(q2, dim=-1, eps=1e-8)
    dot = (q1n * q2n).sum(dim=-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(dot) * (180.0 / math.pi)


def _quat_tilt_deg(q: torch.Tensor) -> torch.Tensor:
    """Tilt angle (deg) between local +Z axis rotated by ``q=(w,x,y,z)`` and world +Z."""
    qn = F.normalize(q, dim=-1, eps=1e-8)
    qx, qy = qn[..., 1], qn[..., 2]
    cos_tilt = (1.0 - 2.0 * (qx * qx + qy * qy)).clamp(-1.0, 1.0)
    return torch.acos(cos_tilt) * (180.0 / math.pi)


class RolloutMetricsTracker:
    """Aggregates task success rate, tracking errors, episode stats & contact quality.

    Zero ``isaaclab`` / ``omni`` imports so the exact same metrics run identically in
    live IsaacLab PhysX training and ``--offline-sim`` validation.
    """

    def __init__(
        self,
        num_envs: int,
        box_spec: BoxSpec,
        device: torch.device | str = "cpu",
        window_episodes: int = 100,
        ctrl_dt: float = 0.02,
    ) -> None:
        self.num_envs = int(num_envs)
        self.box_spec = box_spec
        self.device = torch.device(device)
        self.ctrl_dt = float(ctrl_dt)
        self.half_box_z = float(box_spec.half_extents[2])

        self.ep_return = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.ep_len = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.ep_obj_err_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.ep_max_progress = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self.recent_success: deque[float] = deque(maxlen=window_episodes)
        self.recent_returns: deque[float] = deque(maxlen=window_episodes)
        self.recent_lengths: deque[float] = deque(maxlen=window_episodes)
        self.recent_ep_obj_err: deque[float] = deque(maxlen=window_episodes)
        self.recent_max_progress: deque[float] = deque(maxlen=window_episodes)
        self.total_episodes: int = 0
        self.total_successes: int = 0

        self._iter_sums: dict[str, float] = {}
        self._iter_counts: dict[str, int] = {}
        self._iter_ep_total: int = 0
        self._iter_ep_success: int = 0

    def begin_iteration(self) -> None:
        self._iter_sums.clear()
        self._iter_counts.clear()
        self._iter_ep_total = 0
        self._iter_ep_success = 0

    def _accum(self, name: str, value: float, weight: int = 1) -> None:
        if math.isfinite(value) and weight > 0:
            self._iter_sums[name] = self._iter_sums.get(name, 0.0) + float(value) * weight
            self._iter_counts[name] = self._iter_counts.get(name, 0) + int(weight)

    @staticmethod
    def _to_float_mean(val: Any) -> float | None:
        if isinstance(val, torch.Tensor):
            if val.numel() == 0:
                return None
            f = float(val.detach().float().mean().item())
            return f if math.isfinite(f) else None
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            f = float(val)
            return f if math.isfinite(f) else None
        return None

    @torch.no_grad()
    def record_step(
        self,
        *,
        state: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        phase_id: torch.Tensor,
        time_step: torch.Tensor,
        clip_length: torch.Tensor | None = None,
        forces: torch.Tensor | None = None,
        ref_obj_pos: torch.Tensor | None = None,
        ref_obj_quat: torch.Tensor | None = None,
        ref_joint_pos: torch.Tensor | None = None,
        ref_joint_vel: torch.Tensor | None = None,
        ref_anchor_pos: torch.Tensor | None = None,
        cmd_metrics: dict[str, Any] | None = None,
        extras_log: dict[str, Any] | None = None,
    ) -> None:
        st = state.detach().to(self.device).float()
        act = action.detach().to(self.device).float()
        prev_act = prev_action.detach().to(self.device).float()
        rew = reward.detach().to(self.device).float().reshape(-1)
        term = terminated.detach().to(self.device).bool().reshape(-1)
        trunc = truncated.detach().to(self.device).bool().reshape(-1)
        ph = phase_id.detach().to(self.device).long().reshape(-1)
        ts = time_step.detach().to(self.device).float().reshape(-1)
        E = st.shape[0]
        cm = cmd_metrics or {}

        # 1. Tracking errors (prefer exact IsaacLab MotionCommand metrics when present, fallback to coupled state)
        obj_pos_err_t: torch.Tensor | None = None
        if "error_obj_pos" in cm and isinstance(cm["error_obj_pos"], torch.Tensor):
            obj_pos_err_t = cm["error_obj_pos"].detach().to(self.device).float().reshape(-1)
        elif ref_obj_pos is not None:
            obj_pos_err_t = torch.norm(st[:, 71:74] - ref_obj_pos.detach().to(self.device).float(), dim=-1)
        if obj_pos_err_t is not None:
            self._accum("Tracking/obj_pos_err_m", float(obj_pos_err_t.mean().item()))

        if "error_obj_rot" in cm and isinstance(cm["error_obj_rot"], torch.Tensor):
            obj_rot_deg = cm["error_obj_rot"].detach().to(self.device).float().reshape(-1) * (180.0 / math.pi)
            self._accum("Tracking/obj_rot_err_deg", float(obj_rot_deg.mean().item()))
        elif ref_obj_quat is not None:
            obj_rot_deg = _quat_geodesic_deg(st[:, 74:78], ref_obj_quat.detach().to(self.device).float())
            self._accum("Tracking/obj_rot_err_deg", float(obj_rot_deg.mean().item()))

        for src_k, dst_k, scale in (
            ("error_obj_lin_vel", "Tracking/obj_lin_vel_err_m_s", 1.0),
            ("error_obj_ang_vel", "Tracking/obj_ang_vel_err_rad_s", 1.0),
            ("error_anchor_pos", "Tracking/anchor_pos_err_m", 1.0),
            ("error_anchor_rot", "Tracking/anchor_rot_err_deg", 180.0 / math.pi),
            ("error_body_pos", "Tracking/body_pos_err_m", 1.0),
            ("error_body_rot", "Tracking/body_rot_err_deg", 180.0 / math.pi),
            ("error_joint_pos", "Tracking/joint_pos_err_rad", 1.0),
            ("error_joint_vel", "Tracking/joint_vel_err_rad_s", 1.0),
        ):
            if src_k in cm:
                val = self._to_float_mean(cm[src_k])
                if val is not None:
                    self._accum(dst_k, val * scale)

        anchor_pos_err_t: torch.Tensor | None = None
        if "error_anchor_pos" in cm and isinstance(cm["error_anchor_pos"], torch.Tensor):
            anchor_pos_err_t = cm["error_anchor_pos"].detach().to(self.device).float().reshape(-1)
        elif ref_anchor_pos is not None:
            anchor_pos_err_t = torch.norm(st[:, 0:3] - ref_anchor_pos.detach().to(self.device).float(), dim=-1)
            self._accum("Tracking/anchor_pos_err_m", float(anchor_pos_err_t.mean().item()))

        joint_pos_err_t: torch.Tensor | None = None
        if "error_joint_pos" in cm and isinstance(cm["error_joint_pos"], torch.Tensor):
            joint_pos_err_t = cm["error_joint_pos"].detach().to(self.device).float().reshape(-1)
        elif ref_joint_pos is not None:
            joint_pos_err_t = torch.norm(st[:, 7:36] - ref_joint_pos.detach().to(self.device).float(), dim=-1)
            self._accum("Tracking/joint_pos_err_rad", float(joint_pos_err_t.mean().item()))

        if "error_joint_vel" not in cm and ref_joint_vel is not None:
            jv_err = torch.norm(st[:, 42:71] - ref_joint_vel.detach().to(self.device).float(), dim=-1)
            self._accum("Tracking/joint_vel_err_rad_s", float(jv_err.mean().item()))

        # 2. Box physical stability & robot posture
        box_tilt_deg = _quat_tilt_deg(st[:, 74:78])
        box_clearance_m = (st[:, 73] - self.half_box_z).clamp(min=0.0)
        pelvis_h_m = st[:, 2]
        self._accum("Tracking/box_tilt_deg", float(box_tilt_deg.mean().item()))
        self._accum("Tracking/box_clearance_m", float(box_clearance_m.mean().item()))
        self._accum("Tracking/pelvis_height_m", float(pelvis_h_m.mean().item()))

        # 3. Dense task quality & progress ratios
        if clip_length is not None:
            cl = clip_length.detach().to(self.device).float().reshape(-1).clamp(min=1.0)
            progress = ((ts + 1.0) / cl).clamp(0.0, 1.0)
            self._accum("Task/progress_ratio", float(progress.mean().item()))
            self.ep_max_progress = torch.maximum(self.ep_max_progress, progress)

        if obj_pos_err_t is not None:
            strict_ok = (obj_pos_err_t < 0.08) & (box_tilt_deg < 10.0)
            if anchor_pos_err_t is not None:
                strict_ok = strict_ok & (anchor_pos_err_t < 0.10)
            elif joint_pos_err_t is not None:
                strict_ok = strict_ok & (joint_pos_err_t < 0.50)
            self._accum("Task/strict_tracking_rate", float(strict_ok.float().mean().item()))

        lift_carry_mask = (ph == 2) | (ph == 3)
        if bool(lift_carry_mask.any().item()):
            lc_ok = (box_clearance_m[lift_carry_mask] > 0.10) & (box_tilt_deg[lift_carry_mask] < 10.0)
            self._accum("Task/lift_carry_quality_rate", float(lc_ok.float().mean().item()), int(lift_carry_mask.sum().item()))

        # 4. Physical contact metrics across 5 contact pairs (lf_g, rf_g, lp_box, rp_box, box_g)
        if forces is not None:
            f_t = forces.detach().to(self.device).float()
            # Accept either [E, 4, 5, 3] (200 Hz) or [E, 5, 3]
            f_pair = f_t.mean(dim=1) if f_t.ndim == 4 else f_t
            if f_pair.shape[-2] >= 5:
                norms = torch.norm(f_pair, dim=-1)  # [E, 5]
                lf_n, rf_n, lp_n, rp_n, bg_n = norms[:, 0], norms[:, 1], norms[:, 2], norms[:, 3], norms[:, 4]
                self._accum("Contact/left_palm_force_n", float(lp_n.mean().item()))
                self._accum("Contact/right_palm_force_n", float(rp_n.mean().item()))
                self._accum("Contact/palm_force_asymmetry_n", float((lp_n - rp_n).abs().mean().item()))
                self._accum("Contact/foot_force_total_n", float((lf_n + rf_n).mean().item()))
                self._accum("Contact/box_ground_force_n", float(bg_n.mean().item()))

                both_palms = (lp_n > 1.0) & (rp_n > 1.0)
                any_palm = (lp_n > 1.0) | (rp_n > 1.0)
                self._accum("Contact/any_palm_contact_rate", float(any_palm.float().mean().item()))
                grasp_phases = (ph >= 1) & (ph <= 4)
                if bool(grasp_phases.any().item()):
                    self._accum(
                        "Contact/bilateral_grasp_rate",
                        float(both_palms[grasp_phases].float().mean().item()),
                        int(grasp_phases.sum().item()),
                    )
                else:
                    self._accum("Contact/bilateral_grasp_rate", float(both_palms.float().mean().item()))

        # 5. Policy action smoothness & step reward
        self._accum("Episode/step_reward_mean", float(rew.mean().item()))
        self._accum("Policy/action_abs_mean", float(act.abs().mean().item()))
        self._accum("Policy/action_rate_l2", float(torch.norm(act - prev_act, dim=-1).mean().item()))

        # 6. Episode return / length / completion & success rate
        self.ep_return = self.ep_return + rew
        self.ep_len = self.ep_len + 1.0
        if obj_pos_err_t is not None:
            self.ep_obj_err_sum = self.ep_obj_err_sum + obj_pos_err_t

        done = term | trunc
        n_done = int(done.sum().item())
        if n_done > 0:
            is_success = trunc & (~term)
            succ_d = is_success[done].float()
            ret_d = self.ep_return[done]
            len_d = self.ep_len[done]
            obj_d = self.ep_obj_err_sum[done] / len_d.clamp(min=1.0)
            prog_d = self.ep_max_progress[done]

            n_succ = int(succ_d.sum().item())
            self.total_episodes += n_done
            self.total_successes += n_succ
            self._iter_ep_total += n_done
            self._iter_ep_success += n_succ

            # Single batched GPU->CPU transfer of at most window_episodes entries (eliminates 4096-env sync stall)
            keep = min(n_done, self.recent_success.maxlen or n_done)
            packed = torch.stack(
                [succ_d[-keep:], ret_d[-keep:], len_d[-keep:], obj_d[-keep:], prog_d[-keep:]],
                dim=-1,
            ).cpu().tolist()
            for sv, rv, lv, ov, pv in packed:
                self.recent_success.append(sv)
                self.recent_returns.append(rv)
                self.recent_lengths.append(lv)
                self.recent_ep_obj_err.append(ov)
                self.recent_max_progress.append(pv)

            self.ep_return[done] = 0.0
            self.ep_len[done] = 0.0
            self.ep_obj_err_sum[done] = 0.0
            self.ep_max_progress[done] = 0.0

        # 7. Pass through IsaacLab extras["log"] reward & termination breakdowns cleanly
        if extras_log:
            for k, v in extras_log.items():
                fv = self._to_float_mean(v)
                if fv is None:
                    continue
                if k.startswith("Episode_Reward/"):
                    self._accum("Reward/" + k.split("/", 1)[1], fv)
                elif k.startswith("Episode_Termination/"):
                    self._accum("Termination/" + k.split("/", 1)[1], fv)

    def summarize(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, s in self._iter_sums.items():
            c = self._iter_counts.get(k, 0)
            if c > 0:
                out[k] = s / c

        if self.recent_success:
            sr = sum(self.recent_success) / len(self.recent_success)
            out["Task/success_rate"] = float(sr)
            out["Task/failure_rate"] = float(1.0 - sr)
            out["Episode/mean_return"] = float(sum(self.recent_returns) / len(self.recent_returns))
            mean_len = float(sum(self.recent_lengths) / len(self.recent_lengths))
            out["Episode/mean_length_steps"] = mean_len
            out["Episode/mean_length_s"] = mean_len * self.ctrl_dt
            out["Task/episode_mean_obj_err_m"] = float(sum(self.recent_ep_obj_err) / len(self.recent_ep_obj_err))
            out["Task/episode_max_progress"] = float(sum(self.recent_max_progress) / len(self.recent_max_progress))
        else:
            out["Task/success_rate"] = 0.0
            out["Task/failure_rate"] = 0.0
            out["Episode/mean_return"] = float(self.ep_return.mean().item())
            mean_len = float(self.ep_len.mean().item())
            out["Episode/mean_length_steps"] = mean_len
            out["Episode/mean_length_s"] = mean_len * self.ctrl_dt
            out["Task/episode_max_progress"] = float(self.ep_max_progress.mean().item())

        if self._iter_ep_total > 0:
            out["Task/iter_success_rate"] = float(self._iter_ep_success / self._iter_ep_total)
        out["Task/episodes_completed_total"] = float(self.total_episodes)
        out["Episode/active_return_mean"] = float(self.ep_return.mean().item())
        return out


def rebuild_tensorboard_from_jsonl(jsonl_path: str | Path, tb_dir: str | Path, overwrite: bool = True) -> int:
    """Reconstruct TensorBoard event files from persistent ``training.jsonl``."""
    src = Path(jsonl_path)
    if not src.is_file():
        return 0
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception:
        return 0

    out_dir = Path(tb_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for old_ev in out_dir.glob("events.out.tfevents.*"):
            try:
                old_ev.unlink()
            except OSError:
                pass
    writer = SummaryWriter(log_dir=str(out_dir))
    count = 0
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            step = int(row.get("iteration", row.get("step", count)))
            for k, v in row.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    tag = format_tb_tag(k)
                    if tag is not None:
                        writer.add_scalar(tag, float(v), step)
            count += 1
    writer.flush()
    writer.close()
    return count


class DynaMimicTrainer:
    """Unified Stage 1 (Refiner) & Stage 2 (Tracker) DynaMimic trainer."""

    def __init__(
        self,
        cfg: DynaMimicStageConfig,
        box_spec: BoxSpec,
        log_dir: str | Path,
        world_model: DynaMimicWorldModel | None = None,
        teacher_ckpt: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.box_spec = box_spec
        self.device = torch.device(cfg.device)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.log_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.tb_dir = self.log_dir / "tb"
        self.tb_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "training.jsonl"
        self.state_path = self.log_dir / "stage_state.json"

        self.policy = DynaMimicActorCritic(
            actor_obs_dim=cfg.actor_obs_dim,
            critic_obs_dim=cfg.critic_obs_dim,
            num_actions=cfg.num_actions,
            hidden_dims=cfg.hidden_dims,
        ).to(self.device)
        self.target_critic = copy.deepcopy(self.policy.critic).to(self.device)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        self.world_model = (
            world_model.to(self.device)
            if world_model is not None
            else DynaMimicWorldModel(box_spec=box_spec).to(self.device)
        )
        self.obs_rebuilder = ObsRebuilder().to(self.device)
        self.sdk_to_sim_idx: torch.Tensor | None = None
        self.sim_to_sdk_idx: torch.Tensor | None = None

        self.wm_opt = torch.optim.AdamW(self.world_model.parameters(), lr=cfg.wm_lr, weight_decay=1e-4)
        self.actor_opt = torch.optim.Adam(
            list(self.policy.actor.parameters()) + [self.policy.std], lr=cfg.actor_lr
        )
        self.critic_opt = torch.optim.Adam(self.policy.critic.parameters(), lr=cfg.critic_lr)

        # Optional frozen Stage 1 teacher for Stage 2 Tracker KL distillation
        self.teacher_actor: nn.Module | None = None
        self.teacher_std: torch.Tensor | None = None
        if teacher_ckpt is not None:
            self._load_frozen_teacher(teacher_ckpt)

        self.iteration = 0
        self.total_env_steps = 0
        self.wall_clock_s = 0.0
        self.consecutive_passes = 0
        self.best_score = -1e9
        self._tb_writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self._tb_writer = SummaryWriter(log_dir=str(self.tb_dir))
        except Exception as exc:
            print(f"[DynaMimic] Warning: TensorBoard SummaryWriter unavailable ({exc}); logging to training.jsonl only.")
            self._tb_writer = None

    def _load_frozen_teacher(self, teacher_ckpt: str | Path) -> None:
        ckpt = torch.load(teacher_ckpt, map_location=self.device, weights_only=False)
        sd = ckpt["model_state_dict"]
        actor_keys = sorted(
            [k for k in sd if k.startswith("actor.") and k.endswith(".weight")],
            key=lambda x: int(x.split(".")[1]),
        )
        in_dim = int(sd[actor_keys[0]].shape[1])
        out_dim = int(sd[actor_keys[-1]].shape[0])
        hidden = tuple(int(sd[k].shape[0]) for k in actor_keys[:-1])
        actor = _build_elu_mlp(in_dim, hidden, out_dim).to(self.device)
        actor.load_state_dict({k.replace("actor.", ""): v.to(self.device) for k, v in sd.items() if k.startswith("actor.")})
        actor.eval()
        for p in actor.parameters():
            p.requires_grad_(False)
        std = sd["std"].detach().to(self.device)
        if std.shape != (out_dim,) or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Loaded teacher_ckpt has invalid std tensor")
        self.teacher_actor = actor
        self.teacher_std = std

    def set_joint_order_maps(
        self,
        sdk_to_sim_idx: torch.Tensor | list[int] | None,
        sim_to_sdk_idx: torch.Tensor | list[int] | None,
    ) -> None:
        """Align IsaacLab URDF BFS joint order with DynaMimic's canonical SDK-ordered physics model."""
        if sdk_to_sim_idx is None or sim_to_sdk_idx is None:
            self.sdk_to_sim_idx = None
            self.sim_to_sdk_idx = None
            self.obs_rebuilder.set_sdk_to_sim_idx(None)
        else:
            self.sdk_to_sim_idx = torch.as_tensor(sdk_to_sim_idx, dtype=torch.long, device=self.device)
            self.sim_to_sdk_idx = torch.as_tensor(sim_to_sdk_idx, dtype=torch.long, device=self.device)
            self.obs_rebuilder.set_sdk_to_sim_idx(self.sdk_to_sim_idx)

    def _action_to_sdk(self, action: torch.Tensor) -> torch.Tensor:
        if self.sim_to_sdk_idx is None:
            return action
        return action[..., self.sim_to_sdk_idx.to(device=action.device)]

    def update_world_model(
        self,
        buffer: TransitionBuffer,
        ctx: PhysicsContext | None = None,
    ) -> dict[str, float]:
        """Fit ``DynaMimicWorldModel`` on strictly contiguous non-push real windows."""
        win_len = self.cfg.wm_window_len(self.iteration)
        totals: dict[str, float] = {}
        n_ok = 0
        self.world_model.train()

        for _ in range(self.cfg.wm_updates):
            batch = buffer.sample_contiguous_windows(
                batch_size=self.cfg.wm_batch_size,
                window_len=win_len,
                exclude_push=True,
                device=self.device,
            )
            if batch is None:
                break
            B = batch["state"].shape[0]
            batch_ctx = ctx if ctx is not None else PhysicsContext.from_box_spec(B, self.box_spec, self.device)
            actions_sdk = self._action_to_sdk(batch["action"])
            self.world_model.update_normalizers(batch["state"][:, 0], actions_sdk[:, 0], batch_ctx)

            self.wm_opt.zero_grad(set_to_none=True)
            losses = self.world_model.compute_supervised_loss(
                init_state=batch["state"][:, 0],
                actions=actions_sdk,
                target_states=batch["next_state"],
                ctx=batch_ctx,
                target_forces=batch["forces"],
                force_valid_mask=batch["force_valid"],
            )
            losses["total"].backward()
            nn.utils.clip_grad_norm_(self.world_model.parameters(), self.cfg.grad_clip_norm)
            self.wm_opt.step()

            for k, v in losses.items():
                totals[f"wm_{k}"] = totals.get(f"wm_{k}", 0.0) + float(v.item())
            n_ok += 1

        if n_ok == 0:
            return {"wm_total": 0.0, "wm_window_len": float(win_len), "wm_updates_run": 0.0}
        out = {k: v / n_ok for k, v in totals.items()}
        out["wm_window_len"] = float(win_len)
        out["wm_updates_run"] = float(n_ok)
        return out

    def update_critic(self, buffer: TransitionBuffer) -> dict[str, float]:
        """Update critic using real transitions with strict time-limit truncation bootstrapping."""
        total_loss = 0.0
        n_ok = 0
        self.policy.critic.train()

        for _ in range(self.cfg.critic_updates):
            batch = buffer.sample_transitions(self.cfg.bptt_batch_size, device=self.device)
            if batch is None:
                break
            obs = batch["obs"]
            next_obs = batch["next_obs"]
            rew = batch["reward"]
            # CRITICAL (Design §6.3): bootstrap on time-limit truncation, NEVER on true termination!
            bootstrap_mask = (~batch["terminated"]).float()

            with torch.no_grad():
                v_next = self.target_critic(next_obs).squeeze(-1)
                td_target = rew + self.cfg.gamma * bootstrap_mask * v_next

            v_pred = self.policy.evaluate(obs)
            loss = F.mse_loss(v_pred, td_target)
            self.critic_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.cfg.grad_clip_norm)
            self.critic_opt.step()

            # Soft update target critic
            with torch.no_grad():
                tau = self.cfg.target_tau
                for pt, ps in zip(self.target_critic.parameters(), self.policy.critic.parameters()):
                    pt.data.mul_(1.0 - tau).add_(ps.data, alpha=tau)

            total_loss += float(loss.item())
            n_ok += 1

        return {"critic_loss": total_loss / max(1, n_ok)}

    def update_actor_bptt(
        self,
        init_state: torch.Tensor,
        phase_ids: torch.Tensor,
        ref_obj_pos_seq: torch.Tensor,
        ref_obj_quat_seq: torch.Tensor,
        ref_future_fn: Any,
        last_action: torch.Tensor,
        ctx: PhysicsContext | None = None,
        tracker_obs_builder: TrackerObsBuilder | None = None,
        tracker_history: TrackerHistoryState | None = None,
        command_seq: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Differentiable short-horizon BPTT through frozen ``DynaMimicWorldModel``."""
        B = init_state.shape[0]
        batch_ctx = ctx if ctx is not None else PhysicsContext.from_box_spec(B, self.box_spec, self.device)

        # Select horizon from dominant starting phase in batch (supports both [B] and [B, H] phase_ids)
        phase_start = phase_ids[:, 0] if phase_ids.ndim >= 2 else phase_ids
        dom_phase_idx = int(torch.mode(phase_start.reshape(-1)).values.item())
        dom_phase_name = PHASE_NAMES[max(0, min(len(PHASE_NAMES) - 1, dom_phase_idx))]
        H = int(self.cfg.horizon_by_phase.get(dom_phase_name, 8))
        h_cap = self.cfg.bptt_horizon_cap(self.iteration)
        if h_cap is not None and h_cap > 0:
            H = min(H, int(h_cap))
        H = min(H, int(ref_obj_pos_seq.shape[1]))
        if phase_ids.ndim >= 2:
            H = min(H, int(phase_ids.shape[1]))

        # Freeze world model & target critic during actor BPTT
        for p in self.world_model.parameters():
            p.requires_grad_(False)
        self.world_model.eval()
        self.policy.actor.train()

        state = init_state.detach()
        prev_action = last_action.detach()
        hist = tracker_history.detach() if tracker_history is not None else None

        discount = 1.0
        imagined_return = torch.zeros(B, device=self.device)
        kl_accum = torch.zeros((), device=self.device)
        ent_accum = torch.zeros((), device=self.device)
        kl_coef = self.cfg.current_kl_coef(self.iteration)

        for t in range(H):
            future_ref: RefinerFutureRef = ref_future_fn(t)
            priv_obs = self.obs_rebuilder.rebuild(state=state, future_ref=future_ref, last_action=prev_action)

            if self.cfg.stage == "tracker":
                assert tracker_obs_builder is not None and hist is not None and command_seq is not None
                actor_obs, hist = tracker_obs_builder.step_functional(
                    history=hist,
                    state=state,
                    command_36=command_seq[:, t],
                    last_action=prev_action,
                    enable_noise=False,
                )
            else:
                actor_obs = priv_obs

            action, mu, sigma = self.policy.act_reparameterized(actor_obs)
            ent_accum = ent_accum + (0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(sigma)).sum()

            if self.cfg.stage == "tracker" and self.teacher_actor is not None and self.teacher_std is not None and kl_coef > 0.0:
                with torch.no_grad():
                    mu_t = self.teacher_actor(priv_obs)
                kl_accum = kl_accum + gaussian_kl_teacher_to_student(mu_t, self.teacher_std, mu, sigma)

            action_sdk = self._action_to_sdk(action)
            wm_out = self.world_model.step_control(state, action_sdk, batch_ctx)
            next_state = wm_out["next_state"]
            ref_state_t = next_state.detach().clone()
            # Align joint & phase reference with next_state at t_0 + t + 1
            next_j_idx = 1 if future_ref.joint_pos.shape[1] > 1 else 0
            ref_state_t[:, 7:36] = future_ref.joint_pos[:, next_j_idx]
            ref_state_t[:, 71:74] = ref_obj_pos_seq[:, t]
            ref_state_t[:, 74:78] = ref_obj_quat_seq[:, t]
            phase_t = phase_ids[:, t] if phase_ids.ndim >= 2 else phase_ids
            rew_dict = compute_carrybox_phase_rewards(
                state=next_state,
                ref_state=ref_state_t,
                contact_forces=wm_out["substep_forces"][:, -1],
                phase_id=phase_t,
                box_spec=self.box_spec,
            )
            imagined_return = imagined_return + discount * rew_dict["total"]
            discount *= self.cfg.gamma
            state = next_state
            prev_action = action

        # Bootstrap terminal imagined state (t_0 + H) with frozen target critic
        try:
            final_future_ref: RefinerFutureRef = ref_future_fn(H)
        except IndexError:
            final_future_ref = ref_future_fn(H - 1)
        final_priv_obs = self.obs_rebuilder.rebuild(state=state, future_ref=final_future_ref, last_action=prev_action)
        v_term = self.target_critic(final_priv_obs).squeeze(-1)
        imagined_return = imagined_return + discount * v_term

        actor_obj_loss = -imagined_return.mean()
        entropy_bonus = self.cfg.entropy_coef * (ent_accum / max(1, H))
        kl_term = (kl_accum / max(1, H)) if H > 0 else torch.zeros((), device=self.device)
        total_loss = actor_obj_loss - entropy_bonus + kl_coef * kl_term

        self.actor_opt.zero_grad(set_to_none=True)
        total_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.policy.actor.parameters()) + [self.policy.std], self.cfg.grad_clip_norm
        )
        self.actor_opt.step()
        self.policy.clamp_std_()

        for p in self.world_model.parameters():
            p.requires_grad_(True)

        return {
            "actor_loss": float(actor_obj_loss.item()),
            "imagined_return": float(imagined_return.mean().item()),
            "kl_loss": float(kl_term.item()),
            "kl_coef": float(kl_coef),
            "bptt_horizon": float(H),
        }

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        row = {
            "iteration": int(self.iteration),
            "step": int(self.total_env_steps),
            "wall_clock_s": round(float(self.wall_clock_s), 3),
            "timestamp": time.time(),
            **metrics,
        }
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        if self._tb_writer is not None:
            for k, v in row.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    tag = format_tb_tag(k)
                    if tag is not None:
                        self._tb_writer.add_scalar(tag, float(v), int(self.iteration))
            self._tb_writer.flush()

    def save_checkpoint(self, tag: str | None = None) -> dict[str, Path]:
        """Save resumable DynaMimic checkpoint + play-compatible ``model_{iter}.pt`` + WM."""
        suffix = f"iter_{self.iteration:06d}" if tag is None else tag
        resumable_path = self.ckpt_dir / f"dynamimic_{self.cfg.stage}_{suffix}.pt"
        play_path = self.ckpt_dir / f"model_{self.iteration}.pt"
        wm_path = self.ckpt_dir / f"wm_dynamimic_{suffix}.pt"

        rsl_sd = self.policy.export_rsl_rl_state_dict()
        torch.save(
            {
                "format": "dynamimic_resumable_v1",
                "resume_mode": "fresh_environment_and_replay",
                "stage": self.cfg.stage,
                "iteration": int(self.iteration),
                "total_env_steps": int(self.total_env_steps),
                "wall_clock_s": float(self.wall_clock_s),
                "consecutive_passes": int(self.consecutive_passes),
                "best_score": float(self.best_score),
                "cfg": asdict(self.cfg),
                "box_spec": self.box_spec.to_dict(),
                "box_spec_sha256": self.box_spec.sha256(),
                "model_state_dict": rsl_sd,
                "target_critic_state_dict": {k: v.detach().cpu().clone() for k, v in self.target_critic.state_dict().items()},
                "actor_optimizer": self.actor_opt.state_dict(),
                "critic_optimizer": self.critic_opt.state_dict(),
                "wm_optimizer": self.wm_opt.state_dict(),
                "world_model_state_dict": {k: v.detach().cpu().clone() for k, v in self.world_model.state_dict().items()},
                "world_contract": self.world_model.build_world_contract(),
            },
            resumable_path,
        )

        # Directly compatible with scripts/sugar_rl/play.py and rsl_rl_bcppo.py
        torch.save(
            {
                "model_state_dict": rsl_sd,
                "iter": int(self.iteration),
                "infos": {
                    "stage": self.cfg.stage,
                    "box_spec_sha256": self.box_spec.sha256(),
                    "trainer": "DynaMimicTrainer",
                },
            },
            play_path,
        )

        self.world_model.save_checkpoint(wm_path, extra_contract={"stage": self.cfg.stage, "iteration": self.iteration})
        self.save_stage_state(last_checkpoint=str(resumable_path), last_play_checkpoint=str(play_path), last_wm=str(wm_path))
        return {"resumable": resumable_path, "play": play_path, "wm": wm_path}

    def export_stage_artifacts(self, export_dir: str | Path) -> dict[str, Any]:
        """Export frozen verified teacher (Stage 1) / play ckpt + WM with SHA-256."""
        out = Path(export_dir)
        out.mkdir(parents=True, exist_ok=True)
        rsl_sd = self.policy.export_rsl_rl_state_dict()

        wm_path = out / "wm_dynamimic.pt"
        self.world_model.save_checkpoint(wm_path, extra_contract={"stage": self.cfg.stage, "iteration": self.iteration})

        play_path = out / f"model_{self.iteration}.pt"
        torch.save(
            {
                "model_state_dict": rsl_sd,
                "iter": int(self.iteration),
                "infos": {"stage": self.cfg.stage, "box_spec_sha256": self.box_spec.sha256()},
            },
            play_path,
        )

        summary: dict[str, Any] = {
            "stage": self.cfg.stage,
            "iteration": int(self.iteration),
            "box_spec_sha256": self.box_spec.sha256(),
            "play_checkpoint": str(play_path),
            "play_sha256": sha256_file(play_path),
            "wm_checkpoint": str(wm_path),
            "wm_sha256": sha256_file(wm_path),
        }

        if self.cfg.stage == "refiner":
            teacher_path = out / "teacher_frozen.pt"
            torch.save(
                {
                    "model_state_dict": rsl_sd,
                    "iter": int(self.iteration),
                    "infos": {
                        "role": "teacher_frozen",
                        "box_spec_sha256": self.box_spec.sha256(),
                    },
                },
                teacher_path,
            )
            eq = verify_teacher_export_equivalence(teacher_path, self.policy)
            summary["teacher_frozen"] = str(teacher_path)
            summary["teacher_verification"] = eq

        return summary

    def load_checkpoint(self, ckpt_path: str | Path) -> dict[str, Any]:
        """Resume parameters, optimizers & cursors (with fresh env/replay per Design §6.5)."""
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt["model_state_dict"])
        if "target_critic_state_dict" in ckpt:
            self.target_critic.load_state_dict(ckpt["target_critic_state_dict"])
        else:
            self.target_critic.load_state_dict(self.policy.critic.state_dict())
        if "world_model_state_dict" in ckpt:
            self.world_model.load_state_dict(ckpt["world_model_state_dict"])
        if "actor_optimizer" in ckpt:
            self.actor_opt.load_state_dict(ckpt["actor_optimizer"])
        if "critic_optimizer" in ckpt:
            self.critic_opt.load_state_dict(ckpt["critic_optimizer"])
        if "wm_optimizer" in ckpt:
            self.wm_opt.load_state_dict(ckpt["wm_optimizer"])
        self.iteration = int(ckpt.get("iteration", ckpt.get("iter", 0)))
        self.total_env_steps = int(ckpt.get("total_env_steps", 0))
        self.wall_clock_s = float(ckpt.get("wall_clock_s", 0.0))
        self.consecutive_passes = int(ckpt.get("consecutive_passes", 0))
        self.best_score = float(ckpt.get("best_score", -1e9))
        return ckpt

    def save_stage_state(self, **extra: Any) -> Path:
        state = {
            "stage": self.cfg.stage,
            "iteration": int(self.iteration),
            "total_env_steps": int(self.total_env_steps),
            "wall_clock_s": float(self.wall_clock_s),
            "consecutive_passes": int(self.consecutive_passes),
            "best_score": float(self.best_score),
            "box_spec_sha256": self.box_spec.sha256(),
            "updated_at": time.time(),
            **extra,
        }
        self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        return self.state_path

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.flush()
            self._tb_writer.close()
            self._tb_writer = None
