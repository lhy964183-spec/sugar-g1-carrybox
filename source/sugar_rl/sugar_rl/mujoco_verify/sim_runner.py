"""Offline MuJoCo 3.x CarryBoxUnified simulator, 200 Hz contact logger & parity verifier.

STRICT ISOLATION: Zero ``isaaclab`` or ``omni`` imports anywhere in this file.

Implements Plan §7.2:
- Single calibrated PD torque rule (``0.02 s`` control step = ``4 x 0.005 s`` substeps)
  matching ``sugar_rl/assets/robots/unitree.py``
- 200 Hz world-frame contact extraction via ``mujoco.mj_contactForce`` into the 5
  CarryBox contact pairs + forbidden contacts -> exact ``evaluate_episode_qualification``
- Supports all 4 verification modes:
  1. ``reference`` (``kinematic`` or ``pd_track``)
  2. ``refiner`` (890-dim ``ObsRebuilder``)
  3. ``tracker`` (510-dim ``TrackerObsBuilder`` with exact 5-frame per-term history)
  4. ``generator`` (Generator + strictly paired Tracker closed-loop inference)
- Interactive viewer (``mujoco.viewer.launch_passive``) or headless MP4 recording
- Cross-engine observation/action parity verification (``atol = 1e-4`` FP32).
"""

from __future__ import annotations

import contextlib
import json
import math
import pickle
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sugar_rl.dynamimic.bundle import ResolvedModelInput
from sugar_rl.dynamimic.names import (
    BoxSpec,
    CTRL_DT,
    DEFAULT_ACTION_SCALE_LIST,
    DEFAULT_EFFORT_LIMIT_LIST,
    DEFAULT_JOINT_POS_LIST,
    DEFAULT_KD_LIST,
    DEFAULT_KP_LIST,
    FUTURE_FRAMES,
    GENERATOR_CMD_DIM,
    IL_DOWNSAMPLE_RATE,
    JOINT_SDK_NAMES,
    NUM_JOINTS,
    SIM_DT,
    SUBSTEPS_PER_CTRL,
    TRACKED_BODY_NAMES,
    get_isaaclab_bfs_joint_maps,
)
from sugar_rl.dynamimic.qualification import (
    QualificationThresholds,
    SubstepTrace,
    evaluate_episode_qualification,
)
from sugar_rl.mujoco_verify.ref_viewer import (
    _extract_ee_trajectories,
    _slice_future_pts,
    append_video_style_overlays,
)
from sugar_rl.mujoco_verify.scene_builder import build_carrybox_mjcf_xml


@dataclass
class MuJoCoVerifyConfig:
    """Configuration for a single MuJoCo verification run."""

    stage: str = "reference"            # reference | refiner | tracker | generator
    ref_mode: str = "pd_track"          # pd_track | kinematic
    headless: bool = True
    record_mp4: str | None = None
    report_json: str | None = None
    parity_check: bool = False
    parity_atol: float = 1e-4
    max_steps: int = 400
    fps: int = 50
    width: int = 1280
    height: int = 720
    realtime: bool = False
    speed: float = 1.0
    quality: str = "balanced"           # fast | balanced | high
    clip_name: str | None = None
    joint_order: str = "auto"           # auto | isaaclab | sdk
    gen_call_interval: int = 10         # 50 Hz steps between generator replans (10 = 5 Hz)
    gen_ddim_steps: int = 8             # DDIM steps during inference (<= 0 keeps checkpoint default)
    gen_blend_steps: int = 4            # Linear cross-fade steps across chunk transitions (0 disables)
    gen_async: bool | None = None       # None = auto-enable only in realtime interactive viewer
    gen_device: str = "auto"            # auto | cpu | cuda
    box_push_events: list[tuple[int, int, tuple[float, float, float]]] | None = None
    box_push_key_force: float = 14.0    # Interactive arrow-key pulse force (N)
    box_push_key_duration: float = 0.25 # Interactive arrow-key pulse duration (s)
    box_push_mode: str = "slide"        # "slide" (anti-tip planar ground push) | "raw" (unconstrained COM force)
    target_pos: tuple[float, float, float] | None = None
    target_offset: tuple[float, float, float] | None = None
    target_yaw_deg: float | None = None
    target_yaw_offset_deg: float | None = None
    target_change_events: list[dict[str, Any]] | None = None
    target_key_step_m: float = 0.20
    target_key_yaw_deg: float = 15.0
    start_paused: bool = False
    gen_multi_goal_assist: bool = True  # Dead-zone wake-up, pre-grasp target alignment & sub-goal clamping for multi-goal Generator eval
    export_rollout_dir: str | None = None  # Export 50 Hz rollout trajectory as a data_* clip for Tracker --ref-dir
    sim2real_onboard: bool = False         # Closed-loop onboard Sim2Real stack (25Hz depth + FSM + ONNXRuntime + PolicyRuntime + SafetyGuard)
    onboard_export_dir: str = "sim2real/exports/v6.0_onboard"
    onboard_camera: str = "gemini335"      # "gemini335" (calibrated 35-deg 640x480) | "d435i" (legacy 47.6-deg 424x240)
    sensor_view: bool | None = None        # None = auto-enable live head-sensor HUD overlay / MP4 PiP in --sim2real-onboard


def compare_cross_engine_parity(
    mj_obs: Any,
    mj_actions: Any,
    isaac_dump_path: str | Path,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Compare MuJoCo observations & policy actions against an IsaacLab FP32 parity dump."""
    import numpy as np

    dump = np.load(isaac_dump_path, allow_pickle=True)
    ref_obs = np.asarray(dump["obs"], dtype=np.float32)
    ref_act = np.asarray(dump["actions"], dtype=np.float32)
    a_obs = np.asarray(mj_obs, dtype=np.float32)
    a_act = np.asarray(mj_actions, dtype=np.float32)

    n = min(len(ref_obs), len(a_obs))
    obs_err = float(np.max(np.abs(a_obs[:n] - ref_obs[:n]))) if n > 0 else 0.0
    act_err = float(np.max(np.abs(a_act[:n] - ref_act[:n]))) if n > 0 else 0.0
    return {
        "passed": obs_err <= atol and act_err <= atol,
        "atol": float(atol),
        "compared_steps": int(n),
        "obs_max_abs_err": obs_err,
        "action_max_abs_err": act_err,
        "isaac_dump": str(isaac_dump_path),
    }


def _load_first_reference_clip(ref_dir: Path, clip_name: str | None = None) -> dict[str, Any]:
    import numpy as np

    clip_dir = ref_dir if (ref_dir / "robot_50hz.npz").is_file() else None
    if clip_dir is None:
        if clip_name:
            for base_d in (ref_dir, ref_dir / "train", ref_dir / "val", ref_dir / "test"):
                cand = base_d / clip_name
                if (cand / "robot_50hz.npz").is_file():
                    clip_dir = cand
                    break
            if clip_dir is None:
                raise FileNotFoundError(f"Requested clip '{clip_name}' not found under {ref_dir}")
        else:
            cands = sorted(p for p in ref_dir.glob("data_*") if (p / "robot_50hz.npz").is_file())
            if not cands:
                for sub_d in (ref_dir / "train", ref_dir / "val", ref_dir / "test"):
                    if sub_d.is_dir():
                        cands = sorted(p for p in sub_d.glob("data_*") if (p / "robot_50hz.npz").is_file())
                        if cands:
                            break
            if not cands:
                raise FileNotFoundError(f"No robot_50hz.npz found in {ref_dir}")
            clip_dir = cands[0]

    with np.load(clip_dir / "robot_50hz.npz", allow_pickle=True) as f:
        robot = {k: f[k] for k in f.files}
    with (clip_dir / "obj_motion_global_50hz.pkl").open("rb") as f:
        obj = pickle.load(f)
    contact = np.load(clip_dir / "contact_labels_50hz.npy")

    fixed_target_pos = None
    fixed_target_quat = None
    pm_path = clip_dir / "phase_meta_50hz.npz"
    if pm_path.is_file():
        with np.load(pm_path, allow_pickle=True) as pm:
            if "fixed_target_pos" in pm:
                fixed_target_pos = np.asarray(pm["fixed_target_pos"], dtype=np.float32)
            if "fixed_target_quat" in pm:
                fixed_target_quat = np.asarray(pm["fixed_target_quat"], dtype=np.float32)

    return {
        "clip_dir": clip_dir,
        "robot": robot,
        "obj": obj,
        "contact": contact,
        "fixed_target_pos": fixed_target_pos,
        "fixed_target_quat": fixed_target_quat,
    }


def _rotmat_to_quat_wxyz_np(R: Any) -> Any:
    import numpy as np

    m = np.asarray(R, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float32)
    return q / max(float(np.linalg.norm(q)), 1e-8)


def _yaw_deg_to_quat_wxyz(deg: float) -> Any:
    import numpy as np

    half = 0.5 * math.radians(float(deg))
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float32)


def _quat_mul_wxyz(q1: Any, q2: Any) -> Any:
    import numpy as np

    w1, x1, y1, z1 = (float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3]))
    w2, x2, y2, z2 = (float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3]))
    q = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )
    return q / max(float(np.linalg.norm(q)), 1e-8)


def _quat_to_yaw_deg_wxyz(q: Any) -> float:
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _load_rsl_rl_policy(ckpt_path: Path, expected_obs_dim: int):
    import torch
    from sugar_rl.dynamimic.training import DynaMimicActorCritic

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "policy_state_dict" in ckpt:
        try:
            from sugar_rl.supermimic.trainer import load_supermimic_policy_from_payload
        except ImportError as exc:
            raise RuntimeError(
                f"Checkpoint {ckpt_path} is a SuperMimic/PartyMimic policy, which is only supported on the "
                "'carrybox-v6-partymimic' branch."
            ) from exc

        pol = load_supermimic_policy_from_payload(ckpt, device="cpu", source_label=str(ckpt_path))
        in_dim = int(pol.obs_dim)
        if in_dim != expected_obs_dim:
            raise ValueError(f"Checkpoint {ckpt_path} SuperMimic obs_dim={in_dim} != expected {expected_obs_dim}")

        class _SuperMimicMuJoCoAdapter:
            def __init__(self, mod):
                self.mod = mod

            def act_mean(self, obs_t):
                return self.mod.act_inference(obs_t)

        return _SuperMimicMuJoCoAdapter(pol)

    sd = ckpt["model_state_dict"]
    actor_keys = sorted([k for k in sd if k.startswith("actor.") and k.endswith(".weight")], key=lambda x: int(x.split(".")[1]))
    in_dim = int(sd[actor_keys[0]].shape[1])
    if in_dim != expected_obs_dim:
        raise ValueError(f"Checkpoint {ckpt_path} actor input_dim={in_dim} != expected {expected_obs_dim}")
    out_dim = int(sd[actor_keys[-1]].shape[0])
    hidden = tuple(int(sd[k].shape[0]) for k in actor_keys[:-1])
    policy = DynaMimicActorCritic(in_dim, in_dim, out_dim, hidden)
    policy.load_state_dict({k: v for k, v in sd.items() if k.startswith("actor.") or k == "std"}, strict=False)
    policy.eval()
    return policy


def _extract_substep_contacts(model: Any, data: Any, body_ids: dict[str, int]) -> tuple[list[list[float]], float, float]:
    """Compute world-frame contact forces by body ID for all 5 CarryBox pairs + forbidden contacts."""
    import mujoco
    import numpy as np

    sums = [np.zeros(3, dtype=np.float64) for _ in range(5)]
    forbidden_box = 0.0
    forbidden_gnd = 0.0
    c_force = np.zeros(6, dtype=np.float64)

    b_world = 0
    b_box = body_ids["carry_box"]
    b_lfoot = body_ids["left_ankle_roll_link"]
    b_rfoot = body_ids["right_ankle_roll_link"]
    b_lpalm = body_ids["left_rubber_hand"]
    b_rpalm = body_ids["right_rubber_hand"]
    allowed_box = {b_world, b_lpalm, b_rpalm}
    allowed_gnd = {b_box, b_lfoot, b_rfoot}

    for i in range(int(data.ncon)):
        con = data.contact[i]
        mujoco.mj_contactForce(model, data, i, c_force)
        frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
        f_world = frame.T @ c_force[:3]
        b1 = int(model.geom_bodyid[int(con.geom1)])
        b2 = int(model.geom_bodyid[int(con.geom2)])
        pair = {b1, b2}

        if pair == {b_lfoot, b_world}:
            sums[0] += f_world if b2 == b_lfoot else -f_world
        elif pair == {b_rfoot, b_world}:
            sums[1] += f_world if b2 == b_rfoot else -f_world
        elif pair == {b_lpalm, b_box}:
            sums[2] += f_world if b2 == b_box else -f_world
        elif pair == {b_rpalm, b_box}:
            sums[3] += f_world if b2 == b_box else -f_world
        elif pair == {b_box, b_world}:
            sums[4] += f_world if b2 == b_box else -f_world
        elif b_box in pair:
            other = b2 if b1 == b_box else b1
            if other not in allowed_box:
                forbidden_box = max(forbidden_box, float(np.linalg.norm(f_world)))
        elif b_world in pair:
            other = b2 if b1 == b_world else b1
            if other not in allowed_gnd:
                forbidden_gnd = max(forbidden_gnd, float(np.linalg.norm(f_world)))

    return [[float(v[0]), float(v[1]), float(v[2])] for v in sums], float(forbidden_box), float(forbidden_gnd)


def _condition_generator_obs(obs_dict_cpu: dict[str, Any]) -> dict[str, Any]:
    """Condition Generator observations at test time for multi-goal / post-placement re-carry.

    Without modifying model weights, handles three OOD / absorbing-state failure modes:
    1. Off-axis / distant pre-grasp target -> temporary aligned virtual target beyond box;
    2. Post-placement idle dead-zone (0.46~0.85m, v≈0, ct=0) -> gentle approach nudge;
    3. Distant target (>1.85m carrying, >2.65m ground) -> in-distribution sub-goal clamping.
    """
    import torch

    ob = obs_dict_cpu["obj_pos_b"].clone()
    oq = obs_dict_cpu["obj_ori_b"].clone()
    tp = obs_dict_cpu["target_obj_pos_b"].clone()
    tq = obs_dict_cpu["target_obj_ori_b"].clone()
    lc_last = obs_dict_cpu["last_command"][0, -1]

    op = ob[0, -1]
    t0 = tp[0, -1]
    box_to_tgt_xy = float(torch.linalg.norm(t0[:2] - op[:2]).item())
    rob_to_box_xy = float(torch.linalg.norm(op[:2]).item())
    box_on_ground = float(op[2].item()) < -0.32
    torso_upright = float(op[2].item()) < -0.48
    last_v_xy = float(torch.linalg.norm(lc_last[29:31]).item())
    last_wz = abs(float(lc_last[34].item()))
    last_ct = float(lc_last[35].item())
    eff_rob_to_box_xy = rob_to_box_xy

    if box_on_ground and box_to_tgt_xy > 0.35 and last_ct < 0.5 and rob_to_box_xy <= 1.05:
        tgt_ang = abs(math.atan2(float(t0[1].item()), float(t0[0].item())))
        tgt_dist = float(torch.linalg.norm(t0[:2]).item())
        if tgt_ang > math.radians(25.0) or tgt_dist > 1.60:
            dir_xy = op[:2] / max(rob_to_box_xy, 1e-4)
            virt_xy = op[:2] + 1.00 * dir_xy
            tp[:, :, 0] = virt_xy[0]
            tp[:, :, 1] = virt_xy[1]
            tp[:, :, 2] = op[2]
            tq[:] = oq

    if (
        box_on_ground
        and box_to_tgt_xy > 0.35
        and last_ct < 0.5
        and torso_upright
        and last_v_xy < 0.06
        and last_wz < 0.08
        and 0.46 <= rob_to_box_xy <= 0.85
    ):
        dir_xy = op[:2] / max(rob_to_box_xy, 1e-4)
        ob[:, :, 0] = 1.10 * dir_xy[0]
        ob[:, :, 1] = 1.10 * dir_xy[1]
        tp[:, :, 0] = 2.10 * dir_xy[0]
        tp[:, :, 1] = 2.10 * dir_xy[1]
        tp[:, :, 2] = op[2]
        tq[:] = oq
        eff_rob_to_box_xy = 1.10

    t_xy = tp[:, :, :2]
    t_norm = torch.linalg.norm(t_xy, dim=-1, keepdim=True)
    if not box_on_ground:
        max_r = 1.85
        if float(t_norm[0, -1].item()) > max_r:
            tp[:, :, :2] = t_xy * (max_r / torch.clamp(t_norm, min=1e-6))
            tq[:] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=tq.dtype, device=tq.device).view(1, 1, 4).expand_as(tq)
    else:
        max_r = min(2.65, max(1.85, eff_rob_to_box_xy + 0.70))
        if float(t_norm[0, -1].item()) > max_r:
            tp[:, :, :2] = t_xy * (max_r / torch.clamp(t_norm, min=1e-6))

    return {
        "obj_pos_b": ob,
        "obj_ori_b": oq,
        "joint_pos": obs_dict_cpu["joint_pos"],
        "project_gravity": obs_dict_cpu["project_gravity"],
        "target_obj_pos_b": tp,
        "target_obj_ori_b": tq,
        "last_command": obs_dict_cpu["last_command"],
    }


def _box_contact_summary(model: Any, data: Any, box_bid: int) -> tuple[Any, bool]:
    """Return ``(ground_force_on_box_w, robot_touching)`` for anti-tip ground-slide guard."""
    import mujoco
    import numpy as np

    f_gnd = np.zeros(3, dtype=np.float64)
    robot_touching = False
    if box_bid < 0:
        return f_gnd, robot_touching
    c_force = np.zeros(6, dtype=np.float64)
    for i in range(int(data.ncon)):
        con = data.contact[i]
        b1 = int(model.geom_bodyid[int(con.geom1)])
        b2 = int(model.geom_bodyid[int(con.geom2)])
        if b1 != box_bid and b2 != box_bid:
            continue
        other = b2 if b1 == box_bid else b1
        if other == 0:
            mujoco.mj_contactForce(model, data, i, c_force)
            frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
            f_world = frame.T @ c_force[:3]
            f_gnd += f_world if b2 == box_bid else -f_world
        else:
            robot_touching = True
    return f_gnd, robot_touching


def run_mujoco_verification(
    resolved: ResolvedModelInput,
    cfg: MuJoCoVerifyConfig,
) -> dict[str, Any]:
    """Execute one offline MuJoCo verification stage and compute 5-stage physical qualification."""
    import mujoco
    import numpy as np

    needs_torch = (cfg.stage in ("refiner", "tracker", "generator")) and (not cfg.sim2real_onboard)
    torch = None
    obs_rebuilder = None
    tracker_builder = None
    sdk_to_sim_idx: list[int] | None = None
    sim_to_sdk_idx: list[int] | None = None
    if cfg.sim2real_onboard and cfg.stage != "generator":
        raise ValueError(f"--sim2real-onboard requires --stage generator, got {cfg.stage}")
    if needs_torch:
        import torch as _torch
        from sugar_rl.dynamimic.obs_rebuild import ObsRebuilder, RefinerFutureRef
        from sugar_rl.dynamimic.tracker_obs import TrackerNoiseCfg, TrackerObsBuilder

        torch = _torch
        if cfg.joint_order == "isaaclab":
            use_isaaclab_bfs = True
        elif cfg.joint_order == "sdk":
            use_isaaclab_bfs = False
        else:
            ckpt_probe = resolved.refiner_ckpt if cfg.stage == "refiner" else resolved.tracker_ckpt
            explicit_jo = ""
            if ckpt_probe is not None and ckpt_probe.is_file():
                _ck = torch.load(ckpt_probe, map_location="cpu", weights_only=False)
                if isinstance(_ck, dict):
                    explicit_jo = str(_ck.get("joint_order", "")).lower()
            use_isaaclab_bfs = explicit_jo != "sdk"
        if use_isaaclab_bfs:
            sdk_to_sim_idx, sim_to_sdk_idx = get_isaaclab_bfs_joint_maps(resolved.urdf_path)
        obs_rebuilder = ObsRebuilder(sdk_to_sim_idx=sdk_to_sim_idx)
        tracker_builder = TrackerObsBuilder(
            num_envs=1, noise_cfg=TrackerNoiseCfg.clean(), sdk_to_sim_idx=sdk_to_sim_idx
        )

    box_spec = BoxSpec.load(resolved.box_spec_path) if resolved.box_spec_path else BoxSpec.default_carrybox()
    ref_clip = _load_first_reference_clip(resolved.reference_dir, clip_name=cfg.clip_name) if resolved.reference_dir else None

    b_start = (1.5, 0.0, box_spec.half_extents[2])
    t_goal = (2.8, 0.0, box_spec.half_extents[2])
    r_start = (0.0, 0.0, 0.78)
    if ref_clip is not None:
        b_start = tuple(float(x) for x in ref_clip["obj"]["obj_trans"][0])
        r_start = tuple(float(x) for x in ref_clip["robot"]["body_pos_w"][0, 0])
        if ref_clip["fixed_target_pos"] is not None:
            t_goal = tuple(float(x) for x in ref_clip["fixed_target_pos"])
        else:
            t_goal = tuple(float(x) for x in ref_clip["obj"]["obj_trans"][-1])

    default_tq = (
        np.asarray(ref_clip["fixed_target_quat"], dtype=np.float32)
        if (ref_clip is not None and ref_clip["fixed_target_quat"] is not None)
        else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    cur_target_pos = np.array(t_goal, dtype=np.float64)
    cur_target_quat = default_tq.astype(np.float32).copy()
    initial_target_overridden = any(
        v is not None for v in (cfg.target_pos, cfg.target_offset, cfg.target_yaw_deg, cfg.target_yaw_offset_deg)
    )
    if cfg.target_pos is not None:
        tp = np.asarray(cfg.target_pos, dtype=np.float64)
        cur_target_pos[0] = float(tp[0])
        cur_target_pos[1] = float(tp[1])
        if len(tp) >= 3 and not math.isnan(float(tp[2])):
            cur_target_pos[2] = float(tp[2])
    if cfg.target_offset is not None:
        to = np.asarray(cfg.target_offset, dtype=np.float64)
        cur_target_pos[0] += float(to[0])
        cur_target_pos[1] += float(to[1])
        if len(to) >= 3 and not math.isnan(float(to[2])):
            cur_target_pos[2] += float(to[2])
    if cfg.target_yaw_deg is not None:
        cur_target_quat = _yaw_deg_to_quat_wxyz(float(cfg.target_yaw_deg))
    if cfg.target_yaw_offset_deg is not None:
        cur_target_quat = _quat_mul_wxyz(_yaw_deg_to_quat_wxyz(float(cfg.target_yaw_offset_deg)), cur_target_quat)
    t_goal = (float(cur_target_pos[0]), float(cur_target_pos[1]), float(cur_target_pos[2]))
    init_target_pos = cur_target_pos.copy()
    init_target_quat = cur_target_quat.copy()

    xml = build_carrybox_mjcf_xml(
        box_spec,
        urdf_path=resolved.urdf_path,
        box_start_pos=b_start,
        target_pos=t_goal,
        target_quat=tuple(float(x) for x in cur_target_quat),
        robot_start_pos=r_start,
        render_quality=cfg.quality,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Resolve qpos/qvel indices for robot root, 29 SDK joints, and box freejoint
    box_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "carry_box_free")
    rob_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    if rob_jnt_id < 0:
        rob_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "robot_root_free")
    box_qpos_adr = int(model.jnt_qposadr[box_jnt_id])
    box_qvel_adr = int(model.jnt_dofadr[box_jnt_id])
    rob_qpos_adr = int(model.jnt_qposadr[rob_jnt_id])
    rob_qvel_adr = int(model.jnt_dofadr[rob_jnt_id])

    joint_qpos_adrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in JOINT_SDK_NAMES]
    joint_qvel_adrs = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in JOINT_SDK_NAMES]
    tracked_body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in TRACKED_BODY_NAMES]
    lpalm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_rubber_hand")
    rpalm_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_rubber_hand")
    contact_body_ids = {
        b: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
        for b in ("carry_box", "left_ankle_roll_link", "right_ankle_roll_link", "left_rubber_hand", "right_rubber_hand")
    }
    target_ring_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_ring_body")
    target_mocap_id = int(model.body_mocapid[target_ring_bid]) if target_ring_bid >= 0 else -1
    target_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target_site")

    # Initialize state from reference frame 0 when available
    default_q = np.asarray(DEFAULT_JOINT_POS_LIST, dtype=np.float64)
    action_scale = np.asarray(DEFAULT_ACTION_SCALE_LIST, dtype=np.float64)
    kp = np.asarray(DEFAULT_KP_LIST, dtype=np.float64)
    kd = np.asarray(DEFAULT_KD_LIST, dtype=np.float64)
    eff_lim = np.asarray(DEFAULT_EFFORT_LIMIT_LIST, dtype=np.float64)

    viewer_ctx = None

    def _reset_sim_state() -> None:
        lock_ctx = viewer_ctx.lock() if viewer_ctx is not None else contextlib.nullcontext()
        with lock_ctx:
            mujoco.mj_resetData(model, data)
            if ref_clip is not None:
                data.qpos[rob_qpos_adr : rob_qpos_adr + 3] = ref_clip["robot"]["body_pos_w"][0, 0]
                data.qpos[rob_qpos_adr + 3 : rob_qpos_adr + 7] = ref_clip["robot"]["body_quat_w"][0, 0]
                for j, adr in enumerate(joint_qpos_adrs):
                    data.qpos[adr] = float(ref_clip["robot"]["joint_pos"][0, j])
                data.qpos[box_qpos_adr : box_qpos_adr + 3] = ref_clip["obj"]["obj_trans"][0]
                data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7] = _rotmat_to_quat_wxyz_np(ref_clip["obj"]["obj_rot"][0])
            else:
                for j, adr in enumerate(joint_qpos_adrs):
                    data.qpos[adr] = default_q[j]
            cur_target_pos[:] = init_target_pos
            cur_target_quat[:] = init_target_quat
            if target_mocap_id >= 0:
                data.mocap_pos[target_mocap_id] = [float(cur_target_pos[0]), float(cur_target_pos[1]), 0.0]
                data.mocap_quat[target_mocap_id] = cur_target_quat.astype(np.float64)
            if target_site_id >= 0:
                model.site_pos[target_site_id] = cur_target_pos.astype(np.float64)
                model.site_quat[target_site_id] = cur_target_quat.astype(np.float64)
            mujoco.mj_forward(model, data)

    _reset_sim_state()

    # Load stage policy / generator (or onboard ONNX stack)
    policy = None
    generator_wrapper = None
    gen_obs_buf: dict[str, Any] | None = None
    gen_cmd_chunk: Any = None
    gen_exec_hist: Any = None
    gen_call_interval = max(1, int(cfg.gen_call_interval))
    gen_blend_steps = max(0, int(cfg.gen_blend_steps))
    gen_chunk_step = 0
    prev_gen_chunk: Any = None
    prev_gen_chunk_offset = 0
    gen_blend_age = gen_blend_steps
    gen_dev = "cpu"
    gen_executor: ThreadPoolExecutor | None = None
    gen_future: Any = None
    gen_launch_step = -1
    gen_last_plan_step = 0
    gen_calls = 0
    gen_infer_times_ms: list[float] = []
    step_wall_times_ms: list[float] = []

    onboard_ctx: dict[str, Any] | None = None
    if cfg.sim2real_onboard:
        import sys

        repo_root = Path(__file__).resolve().parents[4]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        from collections import deque
        from scripts.sim2real.deploy_g1_onboard import build_inference_backends, synchronize_target_quat_c4
        from scripts.sim2real.depth_box_perception import DepthBoxEstimator, DepthIntrinsics
        from scripts.sim2real.kinematics_np import (
            G1_29DOF_SDK_JOINT_NAMES,
            G1NumpyKinematics,
            URDF_MID360_POS_TORSO,
            build_camera_optical_to_torso,
            build_joint_permutation,
            quat_to_rotmat_np,
            rotmat_to_quat_np,
            sugar_rot6d_from_quat_np,
        )
        from scripts.sim2real.policy_runtime import AsyncPlanner, PolicyRuntime, RuntimeConfig, RuntimeObservation
        from scripts.sim2real.pose_fusion_fsm import BoxPoseFusionFSM
        from scripts.sim2real.safety_guard import SafetyConfig, SafetyGuard
        from sugar_rl.mujoco_verify.sensor_hud import (
            LiveSensorWindow,
            overlay_sensor_pip_rgb,
            prepare_viewer_overlay_rgb,
            render_onboard_sensor_hud,
        )

        exp_dir = Path(cfg.onboard_export_dir)
        if not exp_dir.is_absolute():
            exp_dir = repo_root / exp_dir
        exp_dir = exp_dir.resolve()
        req_files = (
            "tracker_meta.json",
            "tracker_510d.onnx",
            "generator_obs_encoder.onnx",
            "generator_denoiser_step.onnx",
            "generator_norm_cfg.npz",
        )
        missing_files = [fn for fn in req_files if not (exp_dir / fn).is_file()]
        if missing_files:
            raise FileNotFoundError(f"Missing onboard export files in {exp_dir}: {missing_files}")

        meta, tracker_fn, gen_fn, supports_stand = build_inference_backends(
            exp_dir, None, None, enable_generator=True
        )
        norm_meta = np.load(str(exp_dir / "generator_norm_cfg.npz"), allow_pickle=False)
        pol_names = list(meta["joint_names"])
        pol_to_sdk = build_joint_permutation(pol_names, G1_29DOF_SDK_JOINT_NAMES)
        sdk_to_pol = build_joint_permutation(G1_29DOF_SDK_JOINT_NAMES, pol_names)
        torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        kin_np = G1NumpyKinematics()
        cam_kind_raw = str(getattr(cfg, "onboard_camera", "gemini335")).strip().lower()
        if cam_kind_raw in ("gemini335", "orbbec", "orbbec_gemini335"):
            cam_kind = "gemini335"
            cam_mj_name = "gemini335_color"
            cam_w, cam_h = 640, 480
            cam_fovy = 55.10142694502846
            cam_stride = 3
            cam_label = "Gemini 335"
        elif cam_kind_raw in ("d435i", "d435", "realsense"):
            cam_kind = "d435i"
            cam_mj_name = "d435_depth"
            cam_w, cam_h = 424, 240
            cam_fovy = 58.0
            cam_stride = 2
            cam_label = "D435i"
        else:
            raise ValueError(f"Unsupported onboard_camera '{cfg.onboard_camera}'; expected 'gemini335' or 'd435i'")
        T_torso_from_opt = build_camera_optical_to_torso(cam_kind)
        intr = DepthIntrinsics.from_fovy(width=cam_w, height=cam_h, fovy_deg=cam_fovy)
        box_dims_xyz = tuple(2.0 * float(h) for h in box_spec.half_extents)
        depth_est = DepthBoxEstimator(
            box_dims_xyz=box_dims_xyz,
            T_torso_from_opt=T_torso_from_opt,
            stride=cam_stride,
        )
        fusion_fsm = BoxPoseFusionFSM(
            box_rest_z_m=float(box_spec.half_extents[2]),
            camera_intr=intr,
            T_torso_from_opt=T_torso_from_opt,
        )
        rt_cfg = RuntimeConfig(
            task_name="CarryBox",
            control_dt=float(CTRL_DT),
            generator_call_interval=max(1, int(cfg.gen_call_interval)),
            downsample_rate=int(norm_meta["downsample_rate"]),
            n_obs_steps=int(norm_meta["n_obs_steps"]),
            n_action_steps=int(norm_meta["n_action_steps"]),
            supports_stand_start=bool(supports_stand),
            crossfade_steps=max(0, int(cfg.gen_blend_steps)),
            rest_obj_z=float(box_spec.half_extents[2]),
        )
        policy_rt = PolicyRuntime(
            rt_cfg,
            policy_joint_names=pol_names,
            default_joint_pos_pol=np.asarray(meta["default_joint_pos"], dtype=np.float64),
            action_scale_pol=np.asarray(meta["action_scale"], dtype=np.float64),
            tracker_infer_fn=tracker_fn,
            generator_infer_fn=gen_fn,
        )
        safety_guard = SafetyGuard(
            SafetyConfig(startup_ramp_sec=0.0),
            default_q_sdk=np.asarray(meta["default_joint_pos"], dtype=np.float64)[pol_to_sdk],
            kp_sdk=np.asarray(meta["kp"], dtype=np.float64)[pol_to_sdk],
            kd_sdk=np.asarray(meta["kd"], dtype=np.float64)[pol_to_sdk],
            soft_lower_sdk=np.asarray(meta["soft_lower"], dtype=np.float64)[pol_to_sdk],
            soft_upper_sdk=np.asarray(meta["soft_upper"], dtype=np.float64)[pol_to_sdk],
        )
        depth_renderer = mujoco.Renderer(model, height=cam_h, width=cam_w)
        depth_renderer.enable_depth_rendering()
        depth_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        depth_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        depth_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        depth_scene_opt = mujoco.MjvOption()
        depth_scene_opt.geomgroup[2] = 0
        depth_scene_opt.sitegroup[:] = 0

        onboard_use_async = (
            bool(cfg.gen_async)
            if cfg.gen_async is not None
            else bool(not cfg.headless and (not cfg.no_realtime if hasattr(cfg, "no_realtime") else cfg.realtime))
        )
        onboard_gen_pool: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1) if onboard_use_async else None
        onboard_planner: Any = (
            AsyncPlanner(onboard_gen_pool, gen_fn, max_delay_steps=20, dt=float(CTRL_DT))
            if onboard_gen_pool is not None
            else None
        )
        show_sensor_hud = bool(cfg.sensor_view) if cfg.sensor_view is not None else True
        hud_window_name = "G1 Onboard Quad-Sensor View"

        # Precompute Livox Mid-360 ray bundle in torso frame (72 azimuth x 4 downward rings = 288 rays)
        _az_arr = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False, dtype=np.float64)
        _el_arr = np.deg2rad(np.array([-7.0, -15.0, -24.0, -34.0], dtype=np.float64))
        _lidar_dirs_list = []
        for _el in _el_arr:
            _ce, _se = math.cos(float(_el)), math.sin(float(_el))
            for _az in _az_arr:
                _lidar_dirs_list.append([_ce * math.cos(float(_az)), _ce * math.sin(float(_az)), _se])
        _lidar_dirs_torso = np.asarray(_lidar_dirs_list, dtype=np.float64)
        _lidar_nray = int(_lidar_dirs_torso.shape[0])
        _lidar_geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        _lidar_geomid_buf = np.full(_lidar_nray, -1, dtype=np.int32)
        _lidar_dist_buf = np.full(_lidar_nray, -1.0, dtype=np.float64)

        _lidar_box_bid = contact_body_ids.get("carry_box", -1)

        def _scan_mid360_lidar(T_wt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            R_wt = T_wt[:3, :3]
            p_wt = T_wt[:3, 3]
            origin_w = np.ascontiguousarray(p_wt + R_wt @ URDF_MID360_POS_TORSO, dtype=np.float64)
            dirs_w = np.ascontiguousarray(_lidar_dirs_torso @ R_wt.T, dtype=np.float64)
            _lidar_geomid_buf.fill(-1)
            _lidar_dist_buf.fill(-1.0)
            mujoco.mj_multiRay(
                model,
                data,
                origin_w,
                dirs_w.reshape(-1),
                _lidar_geomgroup,
                1,
                -1,
                _lidar_geomid_buf,
                _lidar_dist_buf,
                _lidar_nray,
                3.5,
            )
            valid = (_lidar_geomid_buf >= 0) & (_lidar_dist_buf >= 0.65) & (_lidar_dist_buf < 3.5)
            if not np.any(valid):
                return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=bool)
            pts_w = origin_w.reshape(1, 3) + dirs_w[valid] * _lidar_dist_buf[valid, None]
            hit_gids = _lidar_geomid_buf[valid]
            is_box = (
                (model.geom_bodyid[hit_gids] == _lidar_box_bid)
                if _lidar_box_bid >= 0
                else np.zeros((pts_w.shape[0],), dtype=bool)
            )
            return pts_w, is_box

        def _get_rgb_renderer() -> Any:
            assert onboard_ctx is not None
            r = onboard_ctx.get("rgb_renderer")
            if r is None:
                r = mujoco.Renderer(model, height=cam_h, width=cam_w)
                r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
                onboard_ctx["rgb_renderer"] = r
            return r

        def _read_T_W_torso() -> np.ndarray:
            T = np.eye(4, dtype=np.float64)
            if torso_bid >= 0:
                T[:3, :3] = np.asarray(data.xmat[torso_bid], dtype=np.float64).reshape(3, 3)
                T[:3, 3] = np.asarray(data.xpos[torso_bid], dtype=np.float64)
            return T

        def _sense_raw_state() -> dict[str, np.ndarray]:
            q_sdk_now = np.array([data.qpos[a] for a in joint_qpos_adrs], dtype=np.float64)
            qd_sdk_now = np.array([data.qvel[a] for a in joint_qvel_adrs], dtype=np.float64)
            rq_wxyz = np.asarray(data.qpos[rob_qpos_adr + 3 : rob_qpos_adr + 7], dtype=np.float64).copy()
            R_pel = quat_to_rotmat_np(rq_wxyz)
            w_world_tmp = np.zeros(3, dtype=np.float64)
            mujoco.mju_rotVecQuat(w_world_tmp, data.qvel[rob_qvel_adr + 3 : rob_qvel_adr + 6], rq_wxyz)
            base_ang_vel = R_pel.T @ w_world_tmp
            proj_grav = R_pel.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            return {
                "q_sdk": q_sdk_now,
                "qd_sdk": qd_sdk_now,
                "pelvis_quat_wxyz": rq_wxyz,
                "base_ang_vel": base_ang_vel,
                "proj_grav": proj_grav,
            }

        def _build_rt_obs(s_raw_in: dict[str, np.ndarray], kin_in: Any, fused_in: Any, T_wt: np.ndarray, tgt_w_q: np.ndarray) -> RuntimeObservation:
            R_wt = T_wt[:3, :3]
            p_wt = T_wt[:3, 3]
            target_pos_b = R_wt.T @ (np.asarray(cur_target_pos, dtype=np.float64) - p_wt)
            target_quat_b = rotmat_to_quat_np(R_wt.T @ quat_to_rotmat_np(tgt_w_q))
            est_box_w = R_wt @ fused_in.gen_obj_pos_b + p_wt
            goal_dist_xy = float(np.linalg.norm(est_box_w[:2] - np.asarray(cur_target_pos[:2], dtype=np.float64)))
            return RuntimeObservation(
                base_ang_vel=s_raw_in["base_ang_vel"],
                project_gravity=s_raw_in["proj_grav"],
                q_pol=s_raw_in["q_sdk"][sdk_to_pol],
                qd_pol=s_raw_in["qd_sdk"][sdk_to_pol],
                tracker_obj_pos_b=fused_in.tracker_obj_pos_b,
                tracker_obj_ori_6d=fused_in.tracker_obj_ori_6d,
                gen_obj_pos_b=fused_in.gen_obj_pos_b,
                gen_obj_quat_b=fused_in.gen_obj_quat_b,
                target_obj_pos_b=target_pos_b,
                target_obj_quat_b=target_quat_b,
                pelvis_z_m=float(kin_in.pelvis_height_above_floor_m),
                max_ankle_z_m=float(kin_in.max_ankle_height_m),
                obj_z_m=float(fused_in.est_obj_z_above_floor_m),
                obj_speed_mps=float(fused_in.est_obj_speed_mps),
                goal_dist_xy_m=goal_dist_xy,
            )

        onboard_ctx = {
            "export_dir": str(exp_dir),
            "cam_kind": cam_kind,
            "cam_mj_name": cam_mj_name,
            "cam_label": cam_label,
            "meta": meta,
            "kin_np": kin_np,
            "intr": intr,
            "depth_est": depth_est,
            "fusion_fsm": fusion_fsm,
            "policy_rt": policy_rt,
            "safety_guard": safety_guard,
            "depth_renderer": depth_renderer,
            "rgb_renderer": None,
            "get_rgb_renderer": _get_rgb_renderer,
            "scan_mid360_lidar": _scan_mid360_lidar,
            "depth_scene_opt": depth_scene_opt,
            "box_dims_xyz": box_dims_xyz,
            "use_async": bool(onboard_use_async),
            "gen_pool": onboard_gen_pool,
            "planner": onboard_planner,
            "gen_fn": gen_fn,
            "show_sensor_hud": bool(show_sensor_hud),
            "hud_window_name": hud_window_name,
            "hud_window_open": False,
            "render_hud_fn": render_onboard_sensor_hud,
            "overlay_pip_fn": overlay_sensor_pip_rgb,
            "prepare_viewer_overlay_fn": prepare_viewer_overlay_rgb,
            "hud_embedded": False,
            "hud_text_set": False,
            "hud_overlay_err_logged": False,
            "last_overlay_vp": None,
            "live_sensor_win_cls": LiveSensorWindow,
            "sensor_win": None,
            "last_depth_m": None,
            "last_rgb_frame": None,
            "last_lidar_pts_w": None,
            "last_lidar_is_box": None,
            "lio_trail_xy": deque(maxlen=120),
            "last_hud_bgr": None,
            "last_safety_mode": "ACTIVE",
            "last_safety_fault": "",
            "last_contact_intent": 0.0,
            "sync_target_fn": synchronize_target_quat_c4,
            "quat_to_rotmat_np": quat_to_rotmat_np,
            "rotmat_to_quat_np": rotmat_to_quat_np,
            "sugar_rot6d_from_quat_np": sugar_rot6d_from_quat_np,
            "read_T_W_torso": _read_T_W_torso,
            "sense_raw_state": _sense_raw_state,
            "build_rt_obs": _build_rt_obs,
            "fsm_state_counts": {},
            "safety_mode_counts": {},
            "depth_render_frames": 0,
            "depth_valid_detections": 0,
            "init_vision_valid": False,
            "async_planner_cls": AsyncPlanner,
            "recarry_wakeups": 0,
            "latched_box_w": None,
            "recarry_streak": 0,
        }

        def _wake_onboard_recarry(
            reason: str,
            wake_pos_b: np.ndarray,
            wake_quat_b: np.ndarray,
            vis_det_opt: Any | None,
            *,
            s_cur: dict[str, np.ndarray],
            kin_cur: Any,
            T_wt_cur: np.ndarray,
            step_now: int,
        ) -> None:
            assert onboard_ctx is not None
            old_pl = onboard_ctx.get("planner")
            if old_pl is not None and old_pl.pending is not None:
                try:
                    old_pl.pending[2].result(timeout=1.0)
                except Exception:
                    pass
            if onboard_ctx.get("gen_pool") is not None:
                onboard_ctx["planner"] = onboard_ctx["async_planner_cls"](
                    onboard_ctx["gen_pool"],
                    onboard_ctx["gen_fn"],
                    max_delay_steps=20,
                    dt=float(CTRL_DT),
                )
            onboard_ctx["fusion_fsm"].reset(
                init_pos_b=np.asarray(wake_pos_b, dtype=np.float64),
                init_quat_b=np.asarray(wake_quat_b, dtype=np.float64),
                ref_forward_quat_b=onboard_ctx["rotmat_to_quat_np"](kin_cur.R_g_torso.T),
            )
            has_valid_det = (vis_det_opt is not None) and bool(vis_det_opt.valid)
            fused_wake = onboard_ctx["fusion_fsm"].update(
                vision_det=vis_det_opt if has_valid_det else None,
                has_new_vision_frame=has_valid_det,
                kin=kin_cur,
                contact_intent=0.0,
                T_W_torso=T_wt_cur,
                settled=False,
            )
            canon_q_w = onboard_ctx["sync_target_fn"](cur_target_quat, T_wt_cur, fused_wake.tracker_obj_quat_b)
            wake_obs = onboard_ctx["build_rt_obs"](s_cur, kin_cur, fused_wake, T_wt_cur, canon_q_w)
            onboard_ctx["policy_rt"].activate_autonomous_from_stand(wake_obs)
            onboard_ctx["canon_target_quat_w"] = canon_q_w
            onboard_ctx["fused"] = fused_wake
            onboard_ctx["obs"] = wake_obs
            onboard_ctx["latched_box_w"] = None
            onboard_ctx["recarry_streak"] = 0
            onboard_ctx["recarry_wakeups"] += 1
            print(
                f"[OnboardReCarry] Step {step_now}: woke from latched stand ({reason}) -> "
                f"resuming autonomous carry (wakeup #{onboard_ctx['recarry_wakeups']})."
            )

        onboard_ctx["wake_recarry"] = _wake_onboard_recarry

        def _init_onboard_episode() -> None:
            assert onboard_ctx is not None
            old_pl = onboard_ctx.get("planner")
            if old_pl is not None and old_pl.pending is not None:
                try:
                    old_pl.pending[2].result(timeout=1.0)
                except Exception:
                    pass
            if onboard_ctx.get("gen_pool") is not None:
                onboard_ctx["planner"] = onboard_ctx["async_planner_cls"](
                    onboard_ctx["gen_pool"],
                    onboard_ctx["gen_fn"],
                    max_delay_steps=20,
                    dt=float(CTRL_DT),
                )
            s0 = onboard_ctx["sense_raw_state"]()
            kin0 = onboard_ctx["kin_np"].compute_state(
                s0["q_sdk"],
                pelvis_quat_wxyz=s0["pelvis_quat_wxyz"],
                project_gravity_pelvis=s0["proj_grav"],
            )
            T_wt0 = onboard_ctx["read_T_W_torso"]()
            onboard_ctx["depth_renderer"].update_scene(
                data, camera=onboard_ctx["cam_mj_name"], scene_option=onboard_ctx["depth_scene_opt"]
            )
            depth0 = onboard_ctx["depth_renderer"].render().astype(np.float64)
            onboard_ctx["last_depth_m"] = depth0
            det0 = onboard_ctx["depth_est"].detect(depth0, onboard_ctx["intr"], kin0)
            onboard_ctx["depth_render_frames"] += 1
            if det0.valid:
                onboard_ctx["depth_valid_detections"] += 1
                onboard_ctx["init_vision_valid"] = True
                init_pos_b = det0.obj_pos_b.copy()
                init_quat_b = det0.obj_quat_b.copy()
            else:
                onboard_ctx["init_vision_valid"] = False
                R_wt0 = T_wt0[:3, :3]
                p_wt0 = T_wt0[:3, 3]
                b_pos_w0 = np.asarray(data.qpos[box_qpos_adr : box_qpos_adr + 3], dtype=np.float64)
                b_quat_w0 = np.asarray(data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7], dtype=np.float64)
                init_pos_b = R_wt0.T @ (b_pos_w0 - p_wt0)
                init_quat_b = onboard_ctx["rotmat_to_quat_np"](R_wt0.T @ onboard_ctx["quat_to_rotmat_np"](b_quat_w0))
            onboard_ctx["fusion_fsm"].reset(
                init_pos_b=init_pos_b,
                init_quat_b=init_quat_b,
                ref_forward_quat_b=onboard_ctx["rotmat_to_quat_np"](kin0.R_g_torso.T),
            )
            fused0 = onboard_ctx["fusion_fsm"].update(
                vision_det=det0 if det0.valid else None,
                has_new_vision_frame=bool(det0.valid),
                kin=kin0,
                contact_intent=0.0,
                T_W_torso=T_wt0,
                settled=False,
            )
            canon_tgt_q_w = onboard_ctx["sync_target_fn"](cur_target_quat, T_wt0, fused0.tracker_obj_quat_b)
            obs0 = onboard_ctx["build_rt_obs"](s0, kin0, fused0, T_wt0, canon_tgt_q_w)
            onboard_ctx["policy_rt"].reset(obs0)
            onboard_ctx["safety_guard"].reset(s0["q_sdk"], 0.0)
            onboard_ctx["T_W_torso"] = T_wt0
            onboard_ctx["last_vis_det"] = det0 if det0.valid else None
            onboard_ctx["kin"] = kin0
            onboard_ctx["s_raw"] = s0
            onboard_ctx["fused"] = fused0
            onboard_ctx["canon_target_quat_w"] = canon_tgt_q_w
            onboard_ctx["obs"] = obs0
            onboard_ctx["last_hud_bgr"] = None
            onboard_ctx["last_rgb_frame"] = None
            onboard_ctx["lio_trail_xy"].clear()
            onboard_ctx["lio_trail_xy"].append((float(T_wt0[0, 3]), float(T_wt0[1, 3])))
            _lpts0, _lbox0 = onboard_ctx["scan_mid360_lidar"](T_wt0)
            onboard_ctx["last_lidar_pts_w"] = _lpts0
            onboard_ctx["last_lidar_is_box"] = _lbox0
            onboard_ctx["last_safety_mode"] = "ACTIVE"
            onboard_ctx["last_safety_fault"] = ""
            onboard_ctx["last_contact_intent"] = 0.0
            onboard_ctx["latched_box_w"] = None
            onboard_ctx["recarry_streak"] = 0
            onboard_ctx["recarry_wakeups"] = 0
            onboard_ctx["fsm_state_counts"].clear()
            onboard_ctx["safety_mode_counts"].clear()
            onboard_ctx["fsm_state_counts"][fused0.state] = 1

        onboard_ctx["reset_episode"] = _init_onboard_episode
        _init_onboard_episode()
    elif cfg.stage == "refiner":
        if resolved.refiner_ckpt is None:
            raise ValueError("Refiner stage requested but no refiner_ckpt resolved.")
        policy = _load_rsl_rl_policy(resolved.refiner_ckpt, 890)
    elif cfg.stage == "tracker":
        if resolved.tracker_ckpt is None:
            raise ValueError("Tracker stage requested but no tracker_ckpt resolved.")
        policy = _load_rsl_rl_policy(resolved.tracker_ckpt, 510)
    elif cfg.stage == "generator":
        if resolved.generator_ckpt is None or resolved.tracker_ckpt is None:
            raise ValueError("Generator stage requires both generator_ckpt and paired tracker_ckpt.")
        policy = _load_rsl_rl_policy(resolved.tracker_ckpt, 510)
        try:
            from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper

            if cfg.gen_device == "auto":
                gen_dev = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                gen_dev = str(cfg.gen_device)
            generator_wrapper = GeneratorWrapper.load(str(resolved.generator_ckpt), device=gen_dev)
            if cfg.gen_ddim_steps > 0:
                generator_wrapper.policy.num_inference_steps = int(cfg.gen_ddim_steps)
            n_obs = int(generator_wrapper.n_obs_steps)
            n_act = int(generator_wrapper.n_action_steps)
            hist_len = (n_obs - 1) * IL_DOWNSAMPLE_RATE + 1
            max_act = (n_act - 1) * IL_DOWNSAMPLE_RATE + 1
            gen_call_interval = max(1, min(int(cfg.gen_call_interval), max_act))
            gen_blend_steps = max(0, min(int(cfg.gen_blend_steps), max(0, max_act - 1)))
            gen_blend_age = gen_blend_steps
            gen_obs_buf = {
                "obj_pos_b": torch.zeros(1, hist_len, 3),
                "obj_ori_b": torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).expand(1, hist_len, 4).clone(),
                "joint_pos": torch.zeros(1, hist_len, NUM_JOINTS),
                "project_gravity": torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(1, hist_len, 3).clone(),
                "target_obj_pos_b": torch.zeros(1, hist_len, 3),
                "target_obj_ori_b": torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).expand(1, hist_len, 4).clone(),
                "last_command": torch.zeros(1, hist_len, GENERATOR_CMD_DIM),
            }
            gen_exec_hist = torch.zeros(1, IL_DOWNSAMPLE_RATE, GENERATOR_CMD_DIM)
        except Exception as exc:
            raise RuntimeError(f"Failed to load GeneratorWrapper from {resolved.generator_ckpt}: {exc}") from exc

    if ref_clip is not None:
        ref_len = int(ref_clip["robot"]["joint_pos"].shape[0])
        if cfg.max_steps <= 0:
            n_steps = ref_len
        elif cfg.stage == "generator":
            n_steps = int(cfg.max_steps)
        else:
            n_steps = min(cfg.max_steps, ref_len)
    else:
        n_steps = max(1, cfg.max_steps)

    box_bid = contact_body_ids.get("carry_box", -1)
    box_hz = float(box_spec.half_extents[2])
    box_i_xy = max(1e-4, 0.5 * (float(box_spec.inertia_diag[0]) + float(box_spec.inertia_diag[1])))
    slide_kp_tilt = 1000.0 * box_i_xy
    slide_kd_tilt = 40.0 * box_i_xy
    box_push_mode_state = {"mode": "raw" if str(cfg.box_push_mode).lower() == "raw" else "slide"}
    slide_guard_steps = 0
    max_box_tilt_during_push_deg = 0.0
    box_tilt_after_last_push_deg: float | None = None
    scheduled_pushes: list[tuple[int, int, tuple[float, float, float]]] = (
        list(cfg.box_push_events) if cfg.box_push_events else []
    )
    active_key_push: dict[str, Any] = {
        "remaining": 0,
        "force": np.zeros(3, dtype=np.float64),
        "key_force_n": float(cfg.box_push_key_force),
        "pending_log": False,
        "pending_dur": 0,
    }
    push_log: list[dict[str, Any]] = []
    push_end_step_max = -1
    box_pos_before_first_push: Any = None
    box_pos_after_last_push: Any = None
    scheduled_target_changes: list[dict[str, Any]] = (
        list(cfg.target_change_events) if cfg.target_change_events else []
    )
    pending_key_target_deltas: list[tuple[float, float, float, float]] = []
    target_change_log: list[dict[str, Any]] = []

    _rot_buf = np.zeros(3, dtype=np.float64)

    def _pack_state_84() -> np.ndarray:
        s = np.zeros(84, dtype=np.float32)
        s[0:3] = data.qpos[rob_qpos_adr : rob_qpos_adr + 3]
        rq_wxyz = data.qpos[rob_qpos_adr + 3 : rob_qpos_adr + 7]
        s[3:7] = rq_wxyz
        s[7:36] = [data.qpos[a] for a in joint_qpos_adrs]
        s[36:39] = data.qvel[rob_qvel_adr : rob_qvel_adr + 3]
        # MuJoCo freejoint qvel[3:6] is in LOCAL body frame; rotate to WORLD frame to match ObsRebuilder/IsaacLab
        mujoco.mju_rotVecQuat(_rot_buf, data.qvel[rob_qvel_adr + 3 : rob_qvel_adr + 6], rq_wxyz)
        s[39:42] = _rot_buf
        s[42:71] = [data.qvel[a] for a in joint_qvel_adrs]
        s[71:74] = data.qpos[box_qpos_adr : box_qpos_adr + 3]
        bq_wxyz = data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7]
        s[74:78] = bq_wxyz
        s[78:81] = data.qvel[box_qvel_adr : box_qvel_adr + 3]
        mujoco.mju_rotVecQuat(_rot_buf, data.qvel[box_qvel_adr + 3 : box_qvel_adr + 6], bq_wxyz)
        s[81:84] = _rot_buf
        return s

    renderer = mujoco.Renderer(model, height=cfg.height, width=cfg.width) if cfg.record_mp4 else None
    frames = []
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lpalm_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_palm_geom")
    rpalm_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_palm_geom")
    playback_ctrl: dict[str, bool] = {
        "paused": bool(cfg.start_paused and not cfg.headless and not cfg.record_mp4),
        "single_step": False,
        "need_reset": False,
        "target_editing": False,
        "commit_target_replan": False,
    }
    if not cfg.headless:
        try:
            import mujoco.viewer

            key_dur_steps = max(1, int(round(float(cfg.box_push_key_duration) / CTRL_DT)))

            def _on_key(keycode: int) -> None:
                if keycode == 32:  # Space -> pause / resume (also confirms target edit if active)
                    if playback_ctrl["paused"]:
                        playback_ctrl["paused"] = False
                        playback_ctrl["single_step"] = False
                        if playback_ctrl["target_editing"]:
                            playback_ctrl["target_editing"] = False
                            playback_ctrl["commit_target_replan"] = True
                            print("[TargetCtrl] Target confirmed -> resuming robot movement.")
                        else:
                            print("[Playback] RESUMED")
                    else:
                        playback_ctrl["paused"] = True
                        playback_ctrl["single_step"] = False
                        print("[Playback] PAUSED")
                    return
                if keycode in (257, 335):  # Enter / Numpad Enter -> confirm target & resume
                    if playback_ctrl["paused"] or playback_ctrl["target_editing"]:
                        playback_ctrl["paused"] = False
                        playback_ctrl["single_step"] = False
                        if playback_ctrl["target_editing"]:
                            playback_ctrl["target_editing"] = False
                            playback_ctrl["commit_target_replan"] = True
                            print("[TargetCtrl] Target confirmed -> resuming robot movement.")
                        else:
                            print("[Playback] RESUMED")
                    return
                if keycode in (82, 259):  # 'R' or Backspace -> restart episode
                    playback_ctrl["need_reset"] = True
                    playback_ctrl["paused"] = False
                    playback_ctrl["single_step"] = False
                    playback_ctrl["target_editing"] = False
                    playback_ctrl["commit_target_replan"] = False
                    print("[Playback] Restart requested...")
                    return
                if keycode == 46:  # '.' -> step 1 frame while paused
                    if playback_ctrl["paused"]:
                        if playback_ctrl["target_editing"]:
                            playback_ctrl["target_editing"] = False
                            playback_ctrl["commit_target_replan"] = True
                        playback_ctrl["single_step"] = True
                    return

                f_mag = float(active_key_push["key_force_n"])
                vec: tuple[float, float, float] | None = None
                if keycode == 265:      # Up -> +X
                    vec = (f_mag, 0.0, 0.0)
                elif keycode == 264:    # Down -> -X
                    vec = (-f_mag, 0.0, 0.0)
                elif keycode == 263:    # Left -> +Y
                    vec = (0.0, f_mag, 0.0)
                elif keycode == 262:    # Right -> -Y
                    vec = (0.0, -f_mag, 0.0)
                elif keycode in (61, 334):  # '=' or KP '+'
                    active_key_push["key_force_n"] = min(40.0, f_mag + 2.0)
                    print(f"[BoxPush] Key push force -> {active_key_push['key_force_n']:.1f} N")
                    return
                elif keycode in (45, 333):  # '-' or KP '-'
                    active_key_push["key_force_n"] = max(2.0, f_mag - 2.0)
                    print(f"[BoxPush] Key push force -> {active_key_push['key_force_n']:.1f} N")
                    return
                elif keycode == 66:  # 'B' -> toggle slide vs raw push mode
                    box_push_mode_state["mode"] = "raw" if box_push_mode_state["mode"] == "slide" else "slide"
                    print(f"[BoxPush] Mode switched -> {box_push_mode_state['mode']}")
                    return
                elif keycode in (73, 328):  # 'I' or Numpad 8 -> target +X
                    pending_key_target_deltas.append((float(cfg.target_key_step_m), 0.0, 0.0, 0.0))
                    playback_ctrl["paused"] = True
                    playback_ctrl["single_step"] = False
                    playback_ctrl["target_editing"] = True
                    return
                elif keycode in (75, 322):  # 'K' or Numpad 2 -> target -X
                    pending_key_target_deltas.append((-float(cfg.target_key_step_m), 0.0, 0.0, 0.0))
                    playback_ctrl["paused"] = True
                    playback_ctrl["single_step"] = False
                    playback_ctrl["target_editing"] = True
                    return
                elif keycode in (74, 324):  # 'J' or Numpad 4 -> target +Y
                    pending_key_target_deltas.append((0.0, float(cfg.target_key_step_m), 0.0, 0.0))
                    playback_ctrl["paused"] = True
                    playback_ctrl["single_step"] = False
                    playback_ctrl["target_editing"] = True
                    return
                elif keycode in (76, 326):  # 'L' or Numpad 6 -> target -Y
                    pending_key_target_deltas.append((0.0, -float(cfg.target_key_step_m), 0.0, 0.0))
                    playback_ctrl["paused"] = True
                    playback_ctrl["single_step"] = False
                    playback_ctrl["target_editing"] = True
                    return
                elif keycode in (85, 327):  # 'U' or Numpad 7 -> target yaw +deg
                    pending_key_target_deltas.append((0.0, 0.0, 0.0, float(cfg.target_key_yaw_deg)))
                    playback_ctrl["paused"] = True
                    playback_ctrl["single_step"] = False
                    playback_ctrl["target_editing"] = True
                    return
                elif keycode in (79, 329):  # 'O' or Numpad 9 -> target yaw -deg
                    pending_key_target_deltas.append((0.0, 0.0, 0.0, -float(cfg.target_key_yaw_deg)))
                    playback_ctrl["paused"] = True
                    playback_ctrl["single_step"] = False
                    playback_ctrl["target_editing"] = True
                    return

                if vec is not None:
                    active_key_push["force"] = np.asarray(vec, dtype=np.float64)
                    active_key_push["remaining"] = key_dur_steps
                    active_key_push["pending_log"] = True
                    active_key_push["pending_dur"] = key_dur_steps
                    print(
                        f"[BoxPush] Key push applied: F=({vec[0]:+.1f}, {vec[1]:+.1f}, {vec[2]:+.1f}) N "
                        f"for {key_dur_steps * CTRL_DT:.2f}s"
                    )

            viewer_ctx = mujoco.viewer.launch_passive(
                model, data, key_callback=_on_key, show_left_ui=False, show_right_ui=False
            )
            if cfg.stage == "generator" and not cfg.record_mp4 and cfg.max_steps <= 0:
                n_steps = 10**9
            cont_tag = " | Continuous multi-goal playback (no step limit)" if n_steps >= 10**9 else ""
            print(
                f"[Playback] Controls: Space = pause/resume | Enter = confirm target & resume | '.' = step 1 frame | "
                f"R / Backspace = restart | Tab / Shift+Tab = toggle side panels{cont_tag}"
            )
            print(
                f"[BoxPush] Interactive controls: Arrow keys push box (+X/-X/+Y/-Y, "
                f"{active_key_push['key_force_n']:.1f}N x {key_dur_steps * CTRL_DT:.2f}s, mode={box_push_mode_state['mode']}) | "
                f"'=' / '-' adjust +/-2N | 'B' toggle slide/raw | Ctrl+RightDrag on box for free mouse force"
            )
            print(
                f"[TargetCtrl] Interactive target: I/K/J/L (8/2/4/6) move +/-{cfg.target_key_step_m:.2f}m | "
                f"U/O (7/9) rotate +/-{cfg.target_key_yaw_deg:.0f}deg (auto-holds robot pose until Enter/Space)"
            )
            if playback_ctrl["paused"]:
                print("[Playback] Started PAUSED at step 0. Adjust target or press Enter/Space to start.")
            if pelvis_bid >= 0:
                viewer_ctx.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer_ctx.cam.trackbodyid = pelvis_bid
            viewer_ctx.cam.distance = 2.75
            viewer_ctx.cam.azimuth = 128.0
            viewer_ctx.cam.elevation = -42.0
            if onboard_ctx is not None and onboard_ctx["show_sensor_hud"]:
                if hasattr(viewer_ctx, "set_images"):
                    onboard_ctx["hud_embedded"] = True
                    onboard_ctx["hud_window_open"] = True
                    if hasattr(viewer_ctx, "set_texts"):
                        try:
                            viewer_ctx.set_texts((
                                mujoco.mjtFontScale.mjFONTSCALE_100,
                                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                "G1 Onboard Quad-Sensor | Tab / Shift+Tab: Side UI",
                                "",
                            ))
                            onboard_ctx["hud_text_set"] = True
                        except Exception as exc:
                            print(f"[SensorHUD] Warning: set_texts failed ({type(exc).__name__}: {exc}).")
                    print("[SensorHUD] Embedded 2x2 quad-sensor overlay in MuJoCo viewport (Tab / Shift+Tab toggles side panels).")
                else:
                    sw = onboard_ctx["live_sensor_win_cls"](title=onboard_ctx["hud_window_name"])
                    if sw.opened:
                        onboard_ctx["sensor_win"] = sw
                        onboard_ctx["hud_window_open"] = True
                        print("[SensorHUD] Live sensor window opened (tkinter).")
                    else:
                        print(f"[SensorHUD] Warning: could not open live sensor window ({sw.error}).")
                        sw.close()
        except Exception:
            viewer_ctx = None

    use_gen_async = (viewer_ctx is not None and cfg.realtime) if cfg.gen_async is None else bool(cfg.gen_async)
    if cfg.stage == "generator" and use_gen_async:
        gen_executor = ThreadPoolExecutor(max_workers=1)

    def _predict_gen_chunk(obs_dict_cpu: dict[str, Any]) -> tuple[Any, float]:
        t0 = time.perf_counter()
        obs_in = _condition_generator_obs(obs_dict_cpu) if cfg.gen_multi_goal_assist else obs_dict_cpu
        obs_dev = {k: v.to(gen_dev) for k, v in obs_in.items()}
        chunk = generator_wrapper.predict(GeneratorObs(**obs_dev))
        if gen_dev != "cpu" and str(gen_dev).startswith("cuda"):
            torch.cuda.synchronize()
        return chunk.detach().cpu(), (time.perf_counter() - t0) * 1000.0

    ref_ee_trajs = None
    if ref_clip is not None:
        bp_ref = np.asarray(ref_clip["robot"]["body_pos_w"], dtype=np.float64)
        bq_ref = np.asarray(ref_clip["robot"]["body_quat_w"], dtype=np.float64)
        ref_ee_trajs = (
            *_extract_ee_trajectories(bp_ref, bq_ref),
            np.asarray(ref_clip["obj"]["obj_trans"], dtype=np.float64),
        )
    live_hist: dict[str, list[Any]] = {"lh": [], "rh": [], "lf": [], "rf": [], "box": []}

    trace_states: list[list[float]] = []
    trace_pairs: list[list[list[float]]] = []
    trace_lpalm_p: list[list[float]] = []
    trace_lpalm_q: list[list[float]] = []
    trace_rpalm_p: list[list[float]] = []
    trace_rpalm_q: list[list[float]] = []
    trace_lfoot_p: list[list[float]] = []
    trace_rfoot_p: list[list[float]] = []
    trace_forbid_box: list[float] = []
    trace_forbid_gnd: list[float] = []
    trace_valid: list[list[bool]] = []
    logged_obs = []
    logged_acts = []
    rollout_export_rows: list[dict[str, Any]] = []
    _vel6_buf = np.zeros(6, dtype=np.float64)
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)

    lfoot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    def _record_substep() -> None:
        pairs_f, forb_b, forb_g = _extract_substep_contacts(model, data, contact_body_ids)
        trace_states.append(_pack_state_84().tolist())
        trace_pairs.append(pairs_f)
        trace_lpalm_p.append([float(x) for x in data.xpos[lpalm_bid]])
        trace_lpalm_q.append([float(x) for x in data.xquat[lpalm_bid]])
        trace_rpalm_p.append([float(x) for x in data.xpos[rpalm_bid]])
        trace_rpalm_q.append([float(x) for x in data.xquat[rpalm_bid]])
        trace_lfoot_p.append([float(x) for x in data.xpos[lfoot_bid]])
        trace_rfoot_p.append([float(x) for x in data.xpos[rfoot_bid]])
        trace_forbid_box.append(forb_b)
        trace_forbid_gnd.append(forb_g)
        trace_valid.append([True, True, True, True, True, True, True])

    # Precompute reference clip tensors once to avoid per-step Python/NumPy/quat overhead
    pre_ref: dict[str, Any] | None = None
    if torch is not None and ref_clip is not None:
        T_ref_all = int(ref_clip["robot"]["joint_pos"].shape[0])
        obj_quats_all = np.asarray(
            [_rotmat_to_quat_wxyz_np(ref_clip["obj"]["obj_rot"][i]) for i in range(T_ref_all)],
            dtype=np.float32,
        )
        pre_ref = {
            "T": T_ref_all,
            "joint_pos": torch.as_tensor(np.ascontiguousarray(ref_clip["robot"]["joint_pos"], dtype=np.float32)),
            "joint_vel": torch.as_tensor(np.ascontiguousarray(ref_clip["robot"]["joint_vel"], dtype=np.float32)),
            "anchor_pos_w": torch.as_tensor(np.ascontiguousarray(ref_clip["robot"]["body_pos_w"][:, 7], dtype=np.float32)),
            "anchor_quat_w": torch.as_tensor(np.ascontiguousarray(ref_clip["robot"]["body_quat_w"][:, 7], dtype=np.float32)),
            "obj_pos_w": torch.as_tensor(np.ascontiguousarray(ref_clip["obj"]["obj_trans"], dtype=np.float32)),
            "obj_quat_w": torch.as_tensor(obj_quats_all),
            "obj_lin_vel_w": torch.as_tensor(np.ascontiguousarray(ref_clip["obj"]["obj_lin_vel"], dtype=np.float32)),
            "obj_ang_vel_w": torch.as_tensor(np.ascontiguousarray(ref_clip["obj"]["obj_ang_vel"], dtype=np.float32)),
        }

    # Single-env CPU MLP inference is faster and avoids fighting MuJoCo's render thread when capped to 1 thread
    prev_torch_threads: int | None = None
    if torch is not None:
        try:
            prev_torch_threads = int(torch.get_num_threads())
            torch.set_num_threads(1)
        except Exception:
            prev_torch_threads = None

    # Enable 1 ms Windows timer resolution during realtime playback so sleep never quantizes to 15.6 ms ticks
    winmm_active = False
    if viewer_ctx is not None and cfg.realtime:
        try:
            import ctypes
            if hasattr(ctypes, "windll") and hasattr(ctypes.windll, "winmm"):
                ctypes.windll.winmm.timeBeginPeriod(1)
                winmm_active = True
        except Exception:
            winmm_active = False

    def _apply_target_changes(step_i: int, allow_scheduled: bool = True) -> bool:
        nonlocal cur_target_quat, gen_chunk_step, gen_last_plan_step
        changed = False
        src = "scheduled"
        if allow_scheduled:
            for ev in scheduled_target_changes:
                if int(ev.get("step", -1)) == step_i:
                    ev_pos = ev.get("pos")
                    ev_off = ev.get("offset")
                    ev_yaw = ev.get("yaw_deg")
                    ev_yoff = ev.get("yaw_offset_deg")
                    if ev_pos is not None:
                        cur_target_pos[0] = float(ev_pos[0])
                        cur_target_pos[1] = float(ev_pos[1])
                        if len(ev_pos) >= 3 and not math.isnan(float(ev_pos[2])):
                            cur_target_pos[2] = float(ev_pos[2])
                    if ev_off is not None:
                        cur_target_pos[0] += float(ev_off[0])
                        cur_target_pos[1] += float(ev_off[1])
                        if len(ev_off) >= 3 and not math.isnan(float(ev_off[2])):
                            cur_target_pos[2] += float(ev_off[2])
                    if ev_yaw is not None:
                        cur_target_quat = _yaw_deg_to_quat_wxyz(float(ev_yaw))
                    if ev_yoff is not None:
                        cur_target_quat = _quat_mul_wxyz(_yaw_deg_to_quat_wxyz(float(ev_yoff)), cur_target_quat)
                    changed = True
        while pending_key_target_deltas:
            dx, dy, dz, dyaw = pending_key_target_deltas.pop(0)
            cur_target_pos[0] += float(dx)
            cur_target_pos[1] += float(dy)
            cur_target_pos[2] += float(dz)
            if abs(float(dyaw)) > 1e-6:
                cur_target_quat = _quat_mul_wxyz(_yaw_deg_to_quat_wxyz(float(dyaw)), cur_target_quat)
            changed = True
            src = "keyboard"

        if not changed:
            return False

        lock_ctx = viewer_ctx.lock() if viewer_ctx is not None else contextlib.nullcontext()
        with lock_ctx:
            if target_mocap_id >= 0:
                data.mocap_pos[target_mocap_id] = [float(cur_target_pos[0]), float(cur_target_pos[1]), 0.0]
                data.mocap_quat[target_mocap_id] = cur_target_quat.astype(np.float64)
            if target_site_id >= 0:
                model.site_pos[target_site_id] = cur_target_pos.astype(np.float64)
                model.site_quat[target_site_id] = cur_target_quat.astype(np.float64)
            mujoco.mj_forward(model, data)
        yaw_now = round(_quat_to_yaw_deg_wxyz(cur_target_quat), 2)
        if src == "keyboard":
            print(
                f"[TargetCtrl] Editing target (robot holding pose, step={step_i}): "
                f"pos=({cur_target_pos[0]:.3f}, {cur_target_pos[1]:.3f}, {cur_target_pos[2]:.3f}) "
                f"yaw={yaw_now:.1f}deg | Press Enter or Space when done"
            )
            if playback_ctrl["target_editing"]:
                return True
        target_change_log.append({
            "step": int(step_i),
            "source": src,
            "pos": [round(float(v), 4) for v in cur_target_pos],
            "yaw_deg": yaw_now,
        })
        if cfg.stage == "generator" and step_i > 0:
            if use_gen_async and gen_executor is not None:
                gen_last_plan_step = step_i - gen_call_interval
            else:
                gen_chunk_step = gen_call_interval
        return True

    def _push_embedded_hud(hud_bgr: Any) -> None:
        if viewer_ctx is None or onboard_ctx is None or not onboard_ctx.get("hud_embedded"):
            return
        if (not onboard_ctx.get("hud_text_set")) and hasattr(viewer_ctx, "set_texts"):
            try:
                viewer_ctx.set_texts((
                    mujoco.mjtFontScale.mjFONTSCALE_100,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "G1 Onboard Quad-Sensor | Tab / Shift+Tab: Side UI",
                    "",
                ))
                onboard_ctx["hud_text_set"] = True
            except Exception:
                pass
        vp = viewer_ctx.viewport
        if vp is None:
            return
        vp_tuple = (int(vp.left), int(vp.bottom), int(vp.width), int(vp.height))
        ov = onboard_ctx["prepare_viewer_overlay_fn"](hud_bgr, *vp_tuple)
        if ov is None:
            return
        ov_left, ov_bottom, ov_w, ov_h, ov_rgb = ov
        try:
            viewer_ctx.set_images((mujoco.MjrRect(ov_left, ov_bottom, ov_w, ov_h), ov_rgb))
            onboard_ctx["last_overlay_vp"] = vp_tuple
        except Exception as exc:
            if not onboard_ctx.get("hud_overlay_err_logged"):
                onboard_ctx["hud_overlay_err_logged"] = True
                print(f"[SensorHUD] Warning: set_images failed ({type(exc).__name__}: {exc}).")

    def _render_initial_embedded_hud() -> None:
        if viewer_ctx is None or onboard_ctx is None or not onboard_ctx.get("hud_embedded"):
            return
        if onboard_ctx.get("last_hud_bgr") is not None:
            return
        try:
            if onboard_ctx.get("last_rgb_frame") is None:
                _rgb_r0 = onboard_ctx["get_rgb_renderer"]()
                _rgb_r0.update_scene(data, camera=onboard_ctx["cam_mj_name"], scene_option=onboard_ctx["depth_scene_opt"])
                onboard_ctx["last_rgb_frame"] = _rgb_r0.render().copy()
            _hud0 = onboard_ctx["render_hud_fn"](
                depth_m=onboard_ctx["last_depth_m"],
                intr=onboard_ctx["intr"],
                T_torso_from_opt=onboard_ctx["depth_est"].T_torso_opt,
                box_dims_xyz=onboard_ctx["box_dims_xyz"],
                vis_det=onboard_ctx["last_vis_det"],
                fused=onboard_ctx["fused"],
                kin=onboard_ctx["kin"],
                proj_grav_pelvis=onboard_ctx["s_raw"]["proj_grav"],
                T_W_torso=onboard_ctx["T_W_torso"],
                target_pos_w=cur_target_pos,
                contact_intent=onboard_ctx["last_contact_intent"],
                safety_mode=onboard_ctx["last_safety_mode"],
                safety_fault_reason=onboard_ctx["last_safety_fault"],
                step_idx=step_idx,
                last_step_ms=0.0,
                p95_step_ms=0.0,
                gen_infer_ms=0.0,
                async_planner=bool(onboard_ctx["use_async"]),
                has_lifted=bool(onboard_ctx["policy_rt"].has_lifted_box),
                task_latched=bool(onboard_ctx["policy_rt"].is_latched),
                rgb_frame=onboard_ctx["last_rgb_frame"],
                lidar_pts_w=onboard_ctx["last_lidar_pts_w"],
                lidar_is_box=onboard_ctx["last_lidar_is_box"],
                lio_trail_xy=list(onboard_ctx["lio_trail_xy"]),
                base_ang_vel=onboard_ctx["s_raw"]["base_ang_vel"],
                recarry_wakeups=int(onboard_ctx["recarry_wakeups"]),
                camera_label=onboard_ctx["cam_label"],
            )
            onboard_ctx["last_hud_bgr"] = _hud0
            _push_embedded_hud(_hud0)
        except Exception as exc:
            if not onboard_ctx.get("hud_overlay_err_logged"):
                onboard_ctx["hud_overlay_err_logged"] = True
                print(f"[SensorHUD] Warning: initial HUD render failed ({type(exc).__name__}: {exc}).")

    step_period_s = CTRL_DT / max(float(cfg.speed), 0.05)
    next_tick = time.perf_counter()
    step_idx = 0
    ended_notified = False

    try:
        while True:
            if viewer_ctx is not None and not viewer_ctx.is_running():
                break

            if playback_ctrl["need_reset"]:
                if gen_future is not None:
                    try:
                        gen_future.result()
                    except Exception:
                        pass
                    gen_future = None
                _reset_sim_state()
                if onboard_ctx is not None:
                    onboard_ctx["reset_episode"]()
                step_idx = 0
                ended_notified = False
                playback_ctrl["need_reset"] = False
                playback_ctrl["paused"] = False
                playback_ctrl["single_step"] = False
                playback_ctrl["target_editing"] = False
                playback_ctrl["commit_target_replan"] = False
                last_action[:] = 0.0
                gen_cmd_chunk = None
                prev_gen_chunk = None
                prev_gen_chunk_offset = 0
                gen_chunk_step = 0
                gen_blend_age = gen_blend_steps
                gen_launch_step = -1
                gen_last_plan_step = 0
                gen_calls = 0
                active_key_push["remaining"] = 0
                active_key_push["pending_log"] = False
                pending_key_target_deltas.clear()
                for seq_lst in live_hist.values():
                    seq_lst.clear()
                for lst in (
                    trace_states,
                    trace_pairs,
                    trace_lpalm_p,
                    trace_lpalm_q,
                    trace_rpalm_p,
                    trace_rpalm_q,
                    trace_lfoot_p,
                    trace_rfoot_p,
                    trace_forbid_box,
                    trace_forbid_gnd,
                    trace_valid,
                    logged_obs,
                    logged_acts,
                    rollout_export_rows,
                    push_log,
                    target_change_log,
                    gen_infer_times_ms,
                    step_wall_times_ms,
                    frames,
                ):
                    lst.clear()
                push_end_step_max = -1
                slide_guard_steps = 0
                max_box_tilt_during_push_deg = 0.0
                box_tilt_after_last_push_deg = None
                box_pos_before_first_push = None
                box_pos_after_last_push = None
                next_tick = time.perf_counter()
                if viewer_ctx is not None:
                    viewer_ctx.sync()
                print("[Playback] Episode restarted from step 0.")
                continue

            if step_idx >= n_steps:
                if viewer_ctx is not None and not cfg.record_mp4:
                    _apply_target_changes(step_idx, allow_scheduled=False)
                    if playback_ctrl["commit_target_replan"]:
                        n_steps = max(n_steps, step_idx + 1500)
                        ended_notified = False
                        playback_ctrl["paused"] = False
                    else:
                        playback_ctrl["paused"] = True
                        if not ended_notified:
                            print(
                                f"[Playback] Episode finished ({n_steps} steps). "
                                "Adjust target or press R/Backspace to restart, or close window to exit."
                            )
                            ended_notified = True
                        viewer_ctx.sync()
                        time.sleep(0.02)
                        next_tick = time.perf_counter()
                        continue
                else:
                    break

            if viewer_ctx is not None and playback_ctrl["paused"] and not playback_ctrl["single_step"]:
                _apply_target_changes(step_idx, allow_scheduled=False)
                if onboard_ctx is not None and onboard_ctx.get("hud_embedded"):
                    if onboard_ctx.get("last_hud_bgr") is None:
                        _render_initial_embedded_hud()
                    else:
                        _vp_cur = viewer_ctx.viewport
                        if _vp_cur is not None:
                            _vp_cur_t = (int(_vp_cur.left), int(_vp_cur.bottom), int(_vp_cur.width), int(_vp_cur.height))
                            if _vp_cur_t != onboard_ctx.get("last_overlay_vp"):
                                _push_embedded_hud(onboard_ctx["last_hud_bgr"])
                viewer_ctx.sync()
                time.sleep(0.02)
                next_tick = time.perf_counter()
                continue

            single_step_active = bool(playback_ctrl["single_step"])
            if single_step_active:
                playback_ctrl["single_step"] = False

            force_sync_replan = False
            if playback_ctrl["commit_target_replan"]:
                playback_ctrl["commit_target_replan"] = False
                force_sync_replan = True
                if not cfg.record_mp4:
                    n_steps = max(n_steps, step_idx + 1500)
                    ended_notified = False
                target_change_log.append({
                    "step": int(step_idx),
                    "source": "keyboard",
                    "pos": [round(float(v), 4) for v in cur_target_pos],
                    "yaw_deg": round(_quat_to_yaw_deg_wxyz(cur_target_quat), 2),
                })
                if cfg.stage == "generator" and step_idx > 0 and gen_future is not None:
                    try:
                        gen_future.result()
                    except Exception:
                        pass
                    gen_future = None

            step_t0 = time.perf_counter()
            target_changed_now = _apply_target_changes(step_idx, allow_scheduled=True)
            s84 = _pack_state_84()
            if cfg.export_rollout_dir:
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_comVel(model, data)
                b_lin = np.zeros((len(tracked_body_ids), 3), dtype=np.float32)
                b_ang = np.zeros((len(tracked_body_ids), 3), dtype=np.float32)
                for _bi, _bid in enumerate(tracked_body_ids):
                    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, _bid, _vel6_buf, 0)
                    b_ang[_bi] = _vel6_buf[:3]
                    b_lin[_bi] = _vel6_buf[3:6]
                rollout_export_rows.append({
                    "joint_pos": s84[7:36].copy(),
                    "joint_vel": s84[42:71].copy(),
                    "body_pos_w": np.asarray(data.xpos[tracked_body_ids], dtype=np.float32).copy(),
                    "body_quat_w": np.asarray(data.xquat[tracked_body_ids], dtype=np.float32).copy(),
                    "body_lin_vel_w": b_lin,
                    "body_ang_vel_w": b_ang,
                    "obj_pos": s84[71:74].copy(),
                    "obj_rot": (
                        np.asarray(data.xmat[box_bid], dtype=np.float32).reshape(3, 3).copy()
                        if box_bid >= 0
                        else np.eye(3, dtype=np.float32)
                    ),
                    "obj_lin_vel": s84[78:81].copy(),
                    "obj_ang_vel": s84[81:84].copy(),
                    "contact": False,
                })
            body_pos_w = torch.as_tensor(np.asarray(data.xpos[tracked_body_ids], dtype=np.float32)).unsqueeze(0) if torch is not None else None
            body_quat_w = torch.as_tensor(np.asarray(data.xquat[tracked_body_ids], dtype=np.float32)).unsqueeze(0) if torch is not None else None

            onboard_safe_cmd = None
            onboard_raw_act_pol = None
            if onboard_ctx is not None:
                if target_changed_now or force_sync_replan:
                    onboard_ctx["canon_target_quat_w"] = onboard_ctx["sync_target_fn"](
                        cur_target_quat,
                        onboard_ctx["T_W_torso"],
                        onboard_ctx["fused"].tracker_obj_quat_b,
                    )
                    onboard_ctx["obs"] = onboard_ctx["build_rt_obs"](
                        onboard_ctx["s_raw"],
                        onboard_ctx["kin"],
                        onboard_ctx["fused"],
                        onboard_ctx["T_W_torso"],
                        onboard_ctx["canon_target_quat_w"],
                    )
                    if (
                        cfg.gen_multi_goal_assist
                        and onboard_ctx["policy_rt"].is_latched
                        and (not onboard_ctx["safety_guard"].fault_latched)
                        and onboard_ctx["obs"].goal_dist_xy_m > 0.35
                    ):
                        _lv = onboard_ctx.get("last_vis_det")
                        if _lv is not None and bool(_lv.valid):
                            _wp, _wq = _lv.obj_pos_b, _lv.obj_quat_b
                        else:
                            _wp = onboard_ctx["fused"].tracker_obj_pos_b
                            _wq = onboard_ctx["fused"].tracker_obj_quat_b
                        onboard_ctx["wake_recarry"](
                            f"target_changed goal_xy={onboard_ctx['obs'].goal_dist_xy_m:.2f}m",
                            _wp,
                            _wq,
                            _lv,
                            s_cur=onboard_ctx["s_raw"],
                            kin_cur=onboard_ctx["kin"],
                            T_wt_cur=onboard_ctx["T_W_torso"],
                            step_now=step_idx,
                        )
                cur_obs = onboard_ctx["obs"]
                _, q_tgt_sdk, raw_act_pol, _, _ = onboard_ctx["policy_rt"].step(cur_obs)
                safe_cmd = onboard_ctx["safety_guard"].filter_command(
                    now_sec=float(step_idx) * float(CTRL_DT),
                    last_lowstate_sec=float(step_idx) * float(CTRL_DT),
                    q_measured_sdk=onboard_ctx["s_raw"]["q_sdk"],
                    qd_measured_sdk=onboard_ctx["s_raw"]["qd_sdk"],
                    proj_grav_pelvis=onboard_ctx["s_raw"]["proj_grav"],
                    pelvis_height_fk_m=float(onboard_ctx["kin"].pelvis_height_above_floor_m),
                    q_policy_target_sdk=q_tgt_sdk,
                    allow_ground_checks=True,
                )
                onboard_ctx["safety_mode_counts"][safe_cmd.mode] = (
                    onboard_ctx["safety_mode_counts"].get(safe_cmd.mode, 0) + 1
                )
                onboard_ctx["last_safety_mode"] = str(safe_cmd.mode)
                onboard_ctx["last_safety_fault"] = str(safe_cmd.fault_reason)
                onboard_ctx["last_contact_intent"] = float(onboard_ctx["policy_rt"].current_cmd_36_bfs[35])
                onboard_safe_cmd = safe_cmd
                onboard_raw_act_pol = raw_act_pol
                action = np.asarray(raw_act_pol, dtype=np.float32)
                obs_vec = onboard_ctx["policy_rt"].assemble_tracker_obs_510(cur_obs)
            elif cfg.stage == "reference":
                if ref_clip is not None:
                    q_des = np.asarray(ref_clip["robot"]["joint_pos"][step_idx], dtype=np.float64)
                    action = ((q_des - default_q) / np.maximum(action_scale, 1e-6)).astype(np.float32)
                else:
                    action = np.zeros(NUM_JOINTS, dtype=np.float32)
                obs_vec = s84
            elif cfg.stage == "refiner":
                assert policy is not None
                if pre_ref is not None:
                    T_ref = pre_ref["T"]
                    f_idxs = [min(T_ref - 1, step_idx + k) for k in range(FUTURE_FRAMES)]
                    f_ref = RefinerFutureRef(
                        joint_pos=pre_ref["joint_pos"][f_idxs].unsqueeze(0),
                        joint_vel=pre_ref["joint_vel"][f_idxs].unsqueeze(0),
                        anchor_pos_w=pre_ref["anchor_pos_w"][f_idxs].unsqueeze(0),
                        anchor_quat_w=pre_ref["anchor_quat_w"][f_idxs].unsqueeze(0),
                        obj_pos_w=pre_ref["obj_pos_w"][f_idxs].unsqueeze(0),
                        obj_quat_w=pre_ref["obj_quat_w"][f_idxs].unsqueeze(0),
                        obj_lin_vel_w=pre_ref["obj_lin_vel_w"][f_idxs].unsqueeze(0),
                        obj_ang_vel_w=pre_ref["obj_ang_vel_w"][f_idxs].unsqueeze(0),
                    )
                else:
                    f_ref = RefinerFutureRef(
                        joint_pos=torch.zeros(1, FUTURE_FRAMES, NUM_JOINTS),
                        joint_vel=torch.zeros(1, FUTURE_FRAMES, NUM_JOINTS),
                        anchor_pos_w=body_pos_w[:, 7:8, :].expand(1, FUTURE_FRAMES, 3).clone(),
                        anchor_quat_w=body_quat_w[:, 7:8, :].expand(1, FUTURE_FRAMES, 4).clone(),
                        obj_pos_w=torch.tensor(s84[71:74]).view(1, 1, 3).expand(1, FUTURE_FRAMES, 3).clone(),
                        obj_quat_w=torch.tensor(s84[74:78]).view(1, 1, 4).expand(1, FUTURE_FRAMES, 4).clone(),
                        obj_lin_vel_w=torch.zeros(1, FUTURE_FRAMES, 3),
                        obj_ang_vel_w=torch.zeros(1, FUTURE_FRAMES, 3),
                    )
                obs_t = obs_rebuilder.rebuild(
                    torch.tensor(s84).unsqueeze(0), f_ref, torch.tensor(last_action).unsqueeze(0),
                    body_pos_w=body_pos_w, body_quat_w=body_quat_w,
                )
                with torch.no_grad():
                    action = policy.act_mean(obs_t)[0].numpy()
                obs_vec = obs_t[0].numpy()
            else:
                # Tracker or Generator+Tracker (510-dim TrackerObsBuilder)
                assert policy is not None
                st_t = torch.tensor(s84).unsqueeze(0)
                la_t = torch.tensor(last_action).unsqueeze(0)

                if cfg.stage == "generator" and generator_wrapper is not None and gen_obs_buf is not None:
                    from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs
                    from sugar_rl.dynamimic.dynamics import quat_apply_inv
                    from sugar_rl.dynamimic.obs_rebuild import subtract_frame_transforms

                    anc_p = body_pos_w[:, 7]
                    anc_q = body_quat_w[:, 7]
                    o_pb, o_qb = subtract_frame_transforms(anc_p, anc_q, st_t[:, 71:74], st_t[:, 74:78])
                    t_pos_t = torch.tensor(cur_target_pos, dtype=torch.float32).unsqueeze(0)
                    t_quat_t = torch.tensor(cur_target_quat, dtype=torch.float32).unsqueeze(0)
                    tg_pb, tg_qb = subtract_frame_transforms(anc_p, anc_q, t_pos_t, t_quat_t)
                    pg = quat_apply_inv(st_t[:, 3:7], torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32))
                    jp = st_t[:, 7:36][:, sdk_to_sim_idx] if sdk_to_sim_idx is not None else st_t[:, 7:36]

                    if step_idx == 0:
                        init_cmd = torch.zeros(1, GENERATOR_CMD_DIM)
                        init_cmd[:, 0:29] = jp
                        gen_exec_hist[:] = init_cmd.unsqueeze(1).expand(-1, IL_DOWNSAMPLE_RATE, -1)
                        cur_frame = {
                            "obj_pos_b": o_pb, "obj_ori_b": o_qb, "joint_pos": jp,
                            "project_gravity": pg, "target_obj_pos_b": tg_pb,
                            "target_obj_ori_b": tg_qb, "last_command": gen_exec_hist[:, 0],
                        }
                        for k, v in cur_frame.items():
                            gen_obs_buf[k][:] = v.unsqueeze(1).expand_as(gen_obs_buf[k])
                        gen_cmd_chunk, dt_ms = _predict_gen_chunk(gen_obs_buf)
                        gen_calls += 1
                        gen_infer_times_ms.append(dt_ms)
                        gen_chunk_step = 0
                        gen_last_plan_step = 0
                        gen_blend_age = gen_blend_steps
                    else:
                        cur_frame = {
                            "obj_pos_b": o_pb, "obj_ori_b": o_qb, "joint_pos": jp,
                            "project_gravity": pg, "target_obj_pos_b": tg_pb,
                            "target_obj_ori_b": tg_qb, "last_command": gen_exec_hist[:, 0],
                        }
                        for k, v in cur_frame.items():
                            gen_obs_buf[k][:, :-1] = gen_obs_buf[k][:, 1:].clone()
                            gen_obs_buf[k][:, -1] = v
                        if force_sync_replan:
                            prev_gen_chunk = gen_cmd_chunk
                            prev_gen_chunk_offset = gen_chunk_step
                            gen_cmd_chunk, dt_ms = _predict_gen_chunk(gen_obs_buf)
                            gen_calls += 1
                            gen_infer_times_ms.append(dt_ms)
                            gen_chunk_step = 0
                            gen_blend_age = 0
                            gen_last_plan_step = step_idx
                        elif use_gen_async and gen_executor is not None:
                            if gen_future is not None and (
                                gen_future.done() or gen_chunk_step >= gen_cmd_chunk.shape[1] - 1
                            ):
                                new_chunk, dt_ms = gen_future.result()
                                gen_future = None
                                gen_calls += 1
                                gen_infer_times_ms.append(dt_ms)
                                lag = max(0, step_idx - gen_launch_step)
                                if lag < new_chunk.shape[1]:
                                    prev_gen_chunk = gen_cmd_chunk
                                    prev_gen_chunk_offset = gen_chunk_step
                                    gen_cmd_chunk = new_chunk
                                    gen_chunk_step = lag
                                    gen_blend_age = 0
                                    gen_last_plan_step = gen_launch_step
                            if gen_future is None and (step_idx - gen_last_plan_step) >= gen_call_interval:
                                obs_snap = {k: v.clone() for k, v in gen_obs_buf.items()}
                                gen_launch_step = step_idx
                                gen_future = gen_executor.submit(_predict_gen_chunk, obs_snap)
                        elif gen_chunk_step >= gen_call_interval:
                            prev_gen_chunk = gen_cmd_chunk
                            prev_gen_chunk_offset = gen_chunk_step
                            gen_cmd_chunk, dt_ms = _predict_gen_chunk(gen_obs_buf)
                            gen_calls += 1
                            gen_infer_times_ms.append(dt_ms)
                            gen_chunk_step = 0
                            gen_blend_age = 0
                            gen_last_plan_step = step_idx

                    cmd_gen = gen_cmd_chunk[:, min(gen_chunk_step, gen_cmd_chunk.shape[1] - 1), :]
                    if gen_blend_steps > 0 and prev_gen_chunk is not None and gen_blend_age < gen_blend_steps:
                        p_idx = min(prev_gen_chunk_offset + gen_blend_age, prev_gen_chunk.shape[1] - 1)
                        alpha = (gen_blend_age + 1) / float(gen_blend_steps + 1)
                        cmd_gen = (1.0 - alpha) * prev_gen_chunk[:, p_idx, :] + alpha * cmd_gen
                        gen_blend_age += 1
                    gen_exec_hist[:, :-1] = gen_exec_hist[:, 1:].clone()
                    gen_exec_hist[:, -1] = cmd_gen
                    gen_chunk_step += 1
                    cmd_t = cmd_gen.clone()
                    if sim_to_sdk_idx is not None:
                        cmd_t[:, 0:29] = cmd_gen[:, 0:29][:, sim_to_sdk_idx]
                else:
                    cmd_36 = np.zeros(GENERATOR_CMD_DIM, dtype=np.float32)
                    if ref_clip is not None:
                        from sugar_rl.dynamimic.names import quat_apply_inv_py

                        i_ref = min(ref_clip["robot"]["joint_pos"].shape[0] - 1, step_idx)
                        cmd_36[0:29] = ref_clip["robot"]["joint_pos"][i_ref]
                        rq = tuple(float(x) for x in ref_clip["robot"]["body_quat_w"][i_ref, 0])
                        rlv = tuple(float(x) for x in ref_clip["robot"]["body_lin_vel_w"][i_ref, 0])
                        rav = tuple(float(x) for x in ref_clip["robot"]["body_ang_vel_w"][i_ref, 0])
                        cmd_36[29:32] = quat_apply_inv_py(rq, rlv)
                        cmd_36[32:35] = quat_apply_inv_py(rq, rav)
                        cmd_36[35] = float(ref_clip["contact"][i_ref])
                    cmd_t = torch.tensor(cmd_36).unsqueeze(0)

                if step_idx == 0:
                    obs_t = tracker_builder.reset_from_state(
                        st_t, cmd_t, la_t, anchor_pos_w=body_pos_w[:, 7], anchor_quat_w=body_quat_w[:, 7], enable_noise=False
                    )
                else:
                    obs_t = tracker_builder.step(
                        st_t, cmd_t, la_t, anchor_pos_w=body_pos_w[:, 7], anchor_quat_w=body_quat_w[:, 7], enable_noise=False
                    )
                with torch.no_grad():
                    action = policy.act_mean(obs_t)[0].numpy()
                obs_vec = obs_t[0].numpy()

            logged_obs.append(obs_vec)
            logged_acts.append(action.copy())
            last_action = action.astype(np.float32)

            active_box_force = np.zeros(3, dtype=np.float64)
            for s0, dur, fxyz in scheduled_pushes:
                if s0 <= step_idx < s0 + dur:
                    active_box_force += np.asarray(fxyz, dtype=np.float64)
                    if step_idx == s0:
                        push_log.append({
                            "step": int(step_idx),
                            "source": "scheduled",
                            "force_n": [float(v) for v in fxyz],
                            "duration_steps": int(dur),
                            "box_pos_before": [round(float(v), 4) for v in data.qpos[box_qpos_adr : box_qpos_adr + 3]],
                        })
                        push_end_step_max = max(push_end_step_max, int(s0 + dur))
            if int(active_key_push["remaining"]) > 0:
                f_k = np.asarray(active_key_push["force"], dtype=np.float64)
                active_box_force += f_k
                active_key_push["remaining"] = int(active_key_push["remaining"]) - 1
                if active_key_push.get("pending_log"):
                    active_key_push["pending_log"] = False
                    kd_steps = int(active_key_push.get("pending_dur", 1))
                    push_log.append({
                        "step": int(step_idx),
                        "source": "keyboard",
                        "force_n": [round(float(v), 3) for v in f_k],
                        "duration_steps": kd_steps,
                        "box_pos_before": [round(float(v), 4) for v in data.qpos[box_qpos_adr : box_qpos_adr + 3]],
                    })
                    push_end_step_max = max(push_end_step_max, int(step_idx + kd_steps))
            has_box_push = box_bid >= 0 and float(np.linalg.norm(active_box_force)) > 0.0
            if box_pos_before_first_push is None and has_box_push:
                box_pos_before_first_push = data.qpos[box_qpos_adr : box_qpos_adr + 3].copy()
            if has_box_push and abs(float(active_box_force[2])) <= 0.1:
                slide_guard_steps = 75

            # Step physics (kinematic playback vs 4 x 5 ms calibrated PD actuation)
            if cfg.stage == "reference" and cfg.ref_mode == "kinematic" and ref_clip is not None:
                data.qpos[rob_qpos_adr : rob_qpos_adr + 3] = ref_clip["robot"]["body_pos_w"][step_idx, 0]
                data.qpos[rob_qpos_adr + 3 : rob_qpos_adr + 7] = ref_clip["robot"]["body_quat_w"][step_idx, 0]
                for j, adr in enumerate(joint_qpos_adrs):
                    data.qpos[adr] = float(ref_clip["robot"]["joint_pos"][step_idx, j])
                data.qpos[box_qpos_adr : box_qpos_adr + 3] = ref_clip["obj"]["obj_trans"][step_idx]
                data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7] = _rotmat_to_quat_wxyz_np(ref_clip["obj"]["obj_rot"][step_idx])
                mujoco.mj_forward(model, data)
                for _ in range(SUBSTEPS_PER_CTRL):
                    _record_substep()
            else:
                if onboard_safe_cmd is not None:
                    q_target = onboard_safe_cmd.q_cmd_sdk
                    kp_step = onboard_safe_cmd.kp_cmd_sdk
                    kd_step = onboard_safe_cmd.kd_cmd_sdk
                else:
                    action_sdk = action[sim_to_sdk_idx] if (cfg.stage != "reference" and sim_to_sdk_idx is not None) else action
                    q_target = default_q + action_scale * action_sdk.astype(np.float64)
                    kp_step = kp
                    kd_step = kd
                step_lock = viewer_ctx.lock() if viewer_ctx is not None else contextlib.nullcontext()
                with step_lock:
                    for _ in range(SUBSTEPS_PER_CTRL):
                        q_cur = np.array([data.qpos[a] for a in joint_qpos_adrs], dtype=np.float64)
                        qd_cur = np.array([data.qvel[a] for a in joint_qvel_adrs], dtype=np.float64)
                        tau = np.clip(kp_step * (q_target - q_cur) - kd_step * qd_cur, -eff_lim, eff_lim)
                        data.ctrl[:NUM_JOINTS] = tau

                        mouse_xy = (
                            box_bid >= 0
                            and float(np.hypot(data.xfrc_applied[box_bid, 0], data.xfrc_applied[box_bid, 1])) > 0.1
                            and abs(float(data.xfrc_applied[box_bid, 2])) <= 0.5
                        )
                        want_slide_guard = (
                            box_bid >= 0
                            and box_push_mode_state["mode"] == "slide"
                            and (has_box_push or slide_guard_steps > 0 or mouse_xy)
                        )
                        apply_anti_tip = False
                        tau_anti_tip = None
                        if want_slide_guard:
                            f_gnd, robot_touching = _box_contact_summary(model, data, box_bid)
                            on_ground = float(data.qpos[box_qpos_adr + 2]) <= box_hz + 0.035
                            horiz_push = (
                                abs(float(active_box_force[2])) <= 0.1
                                and abs(float(data.xfrc_applied[box_bid, 2])) <= 0.5
                            )
                            if on_ground and (not robot_touching) and horiz_push:
                                apply_anti_tip = True
                                tau_ff = np.array([-box_hz * f_gnd[1], box_hz * f_gnd[0], 0.0], dtype=np.float64)
                                R_box = data.xmat[box_bid].reshape(3, 3)
                                e_tilt = np.cross(R_box[:, 2], np.array([0.0, 0.0, 1.0], dtype=np.float64))
                                w_world = R_box @ data.qvel[box_qvel_adr + 3 : box_qvel_adr + 6]
                                tau_pd = np.array(
                                    [
                                        slide_kp_tilt * e_tilt[0] - slide_kd_tilt * w_world[0],
                                        slide_kp_tilt * e_tilt[1] - slide_kd_tilt * w_world[1],
                                        0.0,
                                    ],
                                    dtype=np.float64,
                                )
                                tau_anti_tip = tau_ff + tau_pd

                        if has_box_push:
                            data.xfrc_applied[box_bid, :3] += active_box_force
                        if apply_anti_tip and tau_anti_tip is not None:
                            data.xfrc_applied[box_bid, 3:6] += tau_anti_tip
                        mujoco.mj_step(model, data)
                        if apply_anti_tip and tau_anti_tip is not None:
                            data.xfrc_applied[box_bid, 3:6] -= tau_anti_tip
                        if has_box_push:
                            data.xfrc_applied[box_bid, :3] -= active_box_force

                        if apply_anti_tip and float(data.qpos[box_qpos_adr + 2]) <= box_hz + 0.035:
                            R_post = data.xmat[box_bid].reshape(3, 3)
                            w_post = R_post @ data.qvel[box_qvel_adr + 3 : box_qvel_adr + 6]
                            w_post[0] = 0.0
                            w_post[1] = 0.0
                            data.qvel[box_qvel_adr + 3 : box_qvel_adr + 6] = R_post.T @ w_post
                            if float(data.qvel[box_qvel_adr + 2]) > 0.0:
                                data.qvel[box_qvel_adr + 2] = 0.0

                        if box_bid >= 0 and (has_box_push or slide_guard_steps > 0):
                            tilt_now = math.degrees(
                                math.acos(max(-1.0, min(1.0, float(data.xmat[box_bid].reshape(3, 3)[2, 2]))))
                            )
                            max_box_tilt_during_push_deg = max(max_box_tilt_during_push_deg, tilt_now)

                        _record_substep()

            if onboard_ctx is not None and onboard_raw_act_pol is not None:
                s_next = onboard_ctx["sense_raw_state"]()
                kin_next = onboard_ctx["kin_np"].compute_state(
                    s_next["q_sdk"],
                    pelvis_quat_wxyz=s_next["pelvis_quat_wxyz"],
                    project_gravity_pelvis=s_next["proj_grav"],
                )
                if (step_idx + 1) % 5 == 0:
                    _T_wt_now = onboard_ctx["read_T_W_torso"]()
                    onboard_ctx["T_W_torso"] = _T_wt_now
                    onboard_ctx["lio_trail_xy"].append((float(_T_wt_now[0, 3]), float(_T_wt_now[1, 3])))
                    if onboard_ctx["show_sensor_hud"] and (renderer is not None or viewer_ctx is not None):
                        _lpts, _lbox = onboard_ctx["scan_mid360_lidar"](_T_wt_now)
                        onboard_ctx["last_lidar_pts_w"] = _lpts
                        onboard_ctx["last_lidar_is_box"] = _lbox
                has_new_vis = False
                if (step_idx + 1) % 2 == 0:
                    onboard_ctx["depth_renderer"].update_scene(
                        data, camera=onboard_ctx["cam_mj_name"], scene_option=onboard_ctx["depth_scene_opt"]
                    )
                    depth_m = onboard_ctx["depth_renderer"].render().astype(np.float64)
                    onboard_ctx["last_depth_m"] = depth_m
                    vis_det = onboard_ctx["depth_est"].detect(
                        depth_m,
                        onboard_ctx["intr"],
                        kin_next,
                        prev_obj_pos_b=onboard_ctx["fused"].tracker_obj_pos_b,
                    )
                    if (
                        (not vis_det.valid)
                        and cfg.gen_multi_goal_assist
                        and onboard_ctx["policy_rt"].is_latched
                    ):
                        # Re-acquire across the full D435i workspace if box moved >0.42m after latch
                        vis_det = onboard_ctx["depth_est"].detect(
                            depth_m,
                            onboard_ctx["intr"],
                            kin_next,
                            prev_obj_pos_b=None,
                        )
                    onboard_ctx["depth_render_frames"] += 1
                    if vis_det.valid:
                        onboard_ctx["depth_valid_detections"] += 1
                        onboard_ctx["last_vis_det"] = vis_det
                    else:
                        onboard_ctx["last_vis_det"] = None
                    has_new_vis = True

                fused_next = onboard_ctx["fusion_fsm"].update(
                    vision_det=onboard_ctx["last_vis_det"] if has_new_vis else None,
                    has_new_vision_frame=has_new_vis,
                    kin=kin_next,
                    contact_intent=float(onboard_ctx["policy_rt"].current_cmd_36_bfs[35]),
                    T_W_torso=onboard_ctx["T_W_torso"],
                    settled=onboard_ctx["policy_rt"].is_latched,
                )
                onboard_ctx["fsm_state_counts"][fused_next.state] = (
                    onboard_ctx["fsm_state_counts"].get(fused_next.state, 0) + 1
                )
                obs_next = onboard_ctx["build_rt_obs"](
                    s_next,
                    kin_next,
                    fused_next,
                    onboard_ctx["T_W_torso"],
                    onboard_ctx["canon_target_quat_w"],
                )
                onboard_ctx["policy_rt"].advance_after_step(
                    obs_next, onboard_raw_act_pol, planner=onboard_ctx["planner"]
                )
                onboard_ctx["s_raw"] = s_next
                onboard_ctx["kin"] = kin_next
                onboard_ctx["fused"] = fused_next
                onboard_ctx["obs"] = obs_next

                if onboard_ctx["policy_rt"].is_latched and onboard_ctx["latched_box_w"] is None:
                    _T_lt = onboard_ctx["T_W_torso"]
                    onboard_ctx["latched_box_w"] = (
                        _T_lt[:3, :3] @ np.asarray(fused_next.gen_obj_pos_b, dtype=np.float64) + _T_lt[:3, 3]
                    )
                if (
                    cfg.gen_multi_goal_assist
                    and onboard_ctx["policy_rt"].is_latched
                    and (not onboard_ctx["safety_guard"].fault_latched)
                    and (not has_box_push)
                    and onboard_ctx["latched_box_w"] is not None
                    and has_new_vis
                ):
                    _lv = onboard_ctx["last_vis_det"]
                    if _lv is not None and bool(_lv.valid) and float(_lv.confidence) >= 0.45:
                        _T_wt = onboard_ctx["T_W_torso"]
                        _live_w = _T_wt[:3, :3] @ np.asarray(_lv.obj_pos_b, dtype=np.float64) + _T_wt[:3, 3]
                        _live_goal = float(np.linalg.norm(_live_w[:2] - np.asarray(cur_target_pos[:2], dtype=np.float64)))
                        _moved = float(np.linalg.norm(_live_w[:2] - onboard_ctx["latched_box_w"][:2]))
                        if _live_goal > 0.35 and _moved > 0.18:
                            onboard_ctx["recarry_streak"] += 1
                        else:
                            onboard_ctx["recarry_streak"] = 0
                        if onboard_ctx["recarry_streak"] >= 2:
                            onboard_ctx["wake_recarry"](
                                f"box_moved moved={_moved:.2f}m goal_xy={_live_goal:.2f}m",
                                _lv.obj_pos_b,
                                _lv.obj_quat_b,
                                _lv,
                                s_cur=s_next,
                                kin_cur=kin_next,
                                T_wt_cur=_T_wt,
                                step_now=step_idx + 1,
                            )
                            fused_next = onboard_ctx["fused"]
                    else:
                        onboard_ctx["recarry_streak"] = 0

                if onboard_ctx["show_sensor_hud"] and (renderer is not None or viewer_ctx is not None):
                    # Stagger RGB render (12.5Hz on step % 4 == 0) from depth render (25Hz on odd steps)
                    need_rgb = (step_idx == 0) or (step_idx % 4 == 0) or (onboard_ctx["last_rgb_frame"] is None)
                    if need_rgb:
                        _rgb_r = onboard_ctx["get_rgb_renderer"]()
                        _rgb_r.update_scene(data, camera=onboard_ctx["cam_mj_name"], scene_option=onboard_ctx["depth_scene_opt"])
                        onboard_ctx["last_rgb_frame"] = _rgb_r.render().copy()
                    # Stagger interactive HUD drawing on even steps (depth renders on odd steps)
                    need_hud_live = viewer_ctx is not None and (step_idx == 0 or (step_idx % 2 == 0))
                    need_hud_rec = renderer is not None and (has_new_vis or need_rgb or onboard_ctx["last_hud_bgr"] is None)
                    if need_hud_live or need_hud_rec:
                        _pl = onboard_ctx["planner"]
                        _gen_ms = float(np.mean(_pl.worker_ms[-5:])) if (_pl is not None and _pl.worker_ms) else 0.0
                        _last_ms = float(step_wall_times_ms[-1]) if step_wall_times_ms else 0.0
                        _p95_ms = float(np.percentile(step_wall_times_ms[-100:], 95)) if step_wall_times_ms else 0.0
                        _hud_bgr = onboard_ctx["render_hud_fn"](
                            depth_m=onboard_ctx["last_depth_m"],
                            intr=onboard_ctx["intr"],
                            T_torso_from_opt=onboard_ctx["depth_est"].T_torso_opt,
                            box_dims_xyz=onboard_ctx["box_dims_xyz"],
                            vis_det=onboard_ctx["last_vis_det"],
                            fused=fused_next,
                            kin=kin_next,
                            proj_grav_pelvis=s_next["proj_grav"],
                            T_W_torso=onboard_ctx["T_W_torso"],
                            target_pos_w=cur_target_pos,
                            contact_intent=onboard_ctx["last_contact_intent"],
                            safety_mode=onboard_ctx["last_safety_mode"],
                            safety_fault_reason=onboard_ctx["last_safety_fault"],
                            step_idx=step_idx + 1,
                            last_step_ms=_last_ms,
                            p95_step_ms=_p95_ms,
                            gen_infer_ms=_gen_ms,
                            async_planner=bool(onboard_ctx["use_async"]),
                            has_lifted=bool(onboard_ctx["policy_rt"].has_lifted_box),
                            task_latched=bool(onboard_ctx["policy_rt"].is_latched),
                            rgb_frame=onboard_ctx["last_rgb_frame"],
                            lidar_pts_w=onboard_ctx["last_lidar_pts_w"],
                            lidar_is_box=onboard_ctx["last_lidar_is_box"],
                            lio_trail_xy=list(onboard_ctx["lio_trail_xy"]),
                            base_ang_vel=s_next["base_ang_vel"],
                            recarry_wakeups=int(onboard_ctx["recarry_wakeups"]),
                            camera_label=onboard_ctx["cam_label"],
                        )
                        onboard_ctx["last_hud_bgr"] = _hud_bgr
                        if need_hud_live:
                            if onboard_ctx.get("hud_embedded"):
                                _push_embedded_hud(_hud_bgr)
                            elif onboard_ctx.get("sensor_win") is not None:
                                onboard_ctx["sensor_win"].update(_hud_bgr)

            if cfg.export_rollout_dir and rollout_export_rows and len(trace_pairs) >= SUBSTEPS_PER_CTRL:
                rollout_export_rows[-1]["contact"] = any(
                    float(np.linalg.norm(p[2])) > 0.1 and float(np.linalg.norm(p[3])) > 0.1
                    for p in trace_pairs[-SUBSTEPS_PER_CTRL:]
                )

            if slide_guard_steps > 0 and not has_box_push:
                slide_guard_steps -= 1
                if box_bid >= 0:
                    v_xy = math.hypot(float(data.qvel[box_qvel_adr]), float(data.qvel[box_qvel_adr + 1]))
                    tilt_deg = math.degrees(
                        math.acos(max(-1.0, min(1.0, float(data.xmat[box_bid].reshape(3, 3)[2, 2]))))
                    )
                    if v_xy < 0.02 and tilt_deg < 0.5:
                        slide_guard_steps = 0

            if push_end_step_max >= 0 and step_idx == min(n_steps - 1, push_end_step_max + 25):
                box_pos_after_last_push = data.qpos[box_qpos_adr : box_qpos_adr + 3].copy()
                if box_bid >= 0:
                    box_tilt_after_last_push_deg = math.degrees(
                        math.acos(max(-1.0, min(1.0, float(data.xmat[box_bid].reshape(3, 3)[2, 2]))))
                    )

            # Update live visual trail buffers & draw video-matched 3D colored trajectory ribbons
            if renderer is not None or viewer_ctx is not None:
                lp_cur = (data.geom_xpos[lpalm_gid] if lpalm_gid >= 0 else data.xpos[lpalm_bid]).copy()
                rp_cur = (data.geom_xpos[rpalm_gid] if rpalm_gid >= 0 else data.xpos[rpalm_bid]).copy()
                lf_cur = data.xpos[lfoot_bid].copy()
                rf_cur = data.xpos[rfoot_bid].copy()
                bx_cur = data.qpos[box_qpos_adr : box_qpos_adr + 3].copy()
                for key_h, val_h in (("lh", lp_cur), ("rh", rp_cur), ("lf", lf_cur), ("rf", rf_cur), ("box", bx_cur)):
                    live_hist[key_h].append(val_h)
                    if len(live_hist[key_h]) > 24:
                        live_hist[key_h].pop(0)

                if ref_ee_trajs is not None and cfg.stage != "generator":
                    lh_p = _slice_future_pts(ref_ee_trajs[0], step_idx, 22, 7)
                    rh_p = _slice_future_pts(ref_ee_trajs[1], step_idx, 22, 7)
                    lf_p = _slice_future_pts(ref_ee_trajs[2], step_idx, 24, 7)
                    rf_p = _slice_future_pts(ref_ee_trajs[3], step_idx, 24, 7)
                    bx_p = _slice_future_pts(ref_ee_trajs[4], step_idx, 24, 5)
                else:
                    def _sub(seq: list[Any], n_s: int = 7) -> Any:
                        arr = np.asarray(seq, dtype=np.float64)
                        if len(arr) <= n_s:
                            return arr
                        return arr[np.round(np.linspace(0, len(arr) - 1, n_s)).astype(int)]

                    lh_p, rh_p = _sub(live_hist["lh"]), _sub(live_hist["rh"])
                    lf_p, rf_p = _sub(live_hist["lf"]), _sub(live_hist["rf"])
                    bx_p = _sub(live_hist["box"], 5)

                rx_c, ry_c = float(data.qpos[rob_qpos_adr]), float(data.qpos[rob_qpos_adr + 1])
                vx_w, vy_w = rx_c - float(cur_target_pos[0]), ry_c - float(cur_target_pos[1])
                vn_w = math.hypot(vx_w, vy_w)
                wp_pos = np.array(
                    [
                        float(cur_target_pos[0]) + (0.48 * vx_w / vn_w if vn_w > 0.15 else -0.48),
                        float(cur_target_pos[1]) + (0.48 * vy_w / vn_w if vn_w > 0.15 else 0.0),
                        0.055,
                    ],
                    dtype=np.float64,
                )

                force_arrow_arg = (bx_cur, active_box_force) if float(np.linalg.norm(active_box_force)) > 0.1 else None
                if renderer is not None:
                    renderer.update_scene(data, camera="track_cam")
                    append_video_style_overlays(
                        renderer.scene,
                        left_hand_pts=lh_p,
                        right_hand_pts=rh_p,
                        left_foot_pts=lf_p,
                        right_foot_pts=rf_p,
                        box_pts=bx_p,
                        waypoint_pos=wp_pos,
                        box_force_arrow=force_arrow_arg,
                        reset_scene=False,
                    )
                    fr_out = renderer.render().copy()
                    if onboard_ctx is not None and onboard_ctx["show_sensor_hud"] and onboard_ctx["last_hud_bgr"] is not None:
                        onboard_ctx["overlay_pip_fn"](fr_out, onboard_ctx["last_hud_bgr"])
                    frames.append(fr_out)
                if viewer_ctx is not None:
                    with viewer_ctx.lock():
                        append_video_style_overlays(
                            viewer_ctx.user_scn,
                            left_hand_pts=lh_p,
                            right_hand_pts=rh_p,
                            left_foot_pts=lf_p,
                            right_foot_pts=rf_p,
                            box_pts=bx_p,
                            waypoint_pos=wp_pos,
                            box_force_arrow=force_arrow_arg,
                            reset_scene=True,
                        )
                    viewer_ctx.sync()
            step_wall_times_ms.append((time.perf_counter() - step_t0) * 1000.0)
            step_idx += 1
            if single_step_active:
                next_tick = time.perf_counter()
            elif viewer_ctx is not None and cfg.realtime:
                next_tick += step_period_s
                rem = next_tick - time.perf_counter()
                if rem > 0.0025:
                    time.sleep(rem - 0.0015)
                while time.perf_counter() < next_tick:
                    pass
                if rem < -0.1:
                    next_tick = time.perf_counter()
    finally:
        if gen_executor is not None:
            try:
                gen_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        if winmm_active:
            try:
                import ctypes
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
        if prev_torch_threads is not None and torch is not None:
            try:
                torch.set_num_threads(prev_torch_threads)
            except Exception:
                pass
        if onboard_ctx is not None:
            if onboard_ctx.get("gen_pool") is not None:
                try:
                    onboard_ctx["gen_pool"].shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
            if onboard_ctx.get("sensor_win") is not None:
                try:
                    onboard_ctx["sensor_win"].close()
                except Exception:
                    pass
                onboard_ctx["sensor_win"] = None
            if onboard_ctx.get("rgb_renderer") is not None:
                try:
                    onboard_ctx["rgb_renderer"].close()
                except Exception:
                    pass
                onboard_ctx["rgb_renderer"] = None
            onboard_ctx["depth_renderer"].close()
        if renderer is not None:
            renderer.close()
        if viewer_ctx is not None:
            if onboard_ctx is not None and onboard_ctx.get("hud_embedded"):
                if hasattr(viewer_ctx, "clear_images"):
                    try:
                        viewer_ctx.clear_images()
                    except Exception:
                        pass
                if hasattr(viewer_ctx, "clear_texts"):
                    try:
                        viewer_ctx.clear_texts()
                    except Exception:
                        pass
            viewer_ctx.close()

    if cfg.record_mp4 and frames:
        out_mp4 = Path(cfg.record_mp4)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        wrote_mp4 = False
        try:
            import av

            h_fr, w_fr = frames[0].shape[:2]
            with av.open(str(out_mp4), mode="w") as container:
                stream = container.add_stream("h264", rate=int(cfg.fps))
                stream.width = int(w_fr)
                stream.height = int(h_fr)
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": "20", "preset": "fast"}
                for fr in frames:
                    vframe = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")
                    for pkt in stream.encode(vframe):
                        container.mux(pkt)
                for pkt in stream.encode():
                    container.mux(pkt)
            wrote_mp4 = True
        except Exception:
            pass
        if not wrote_mp4:
            try:
                import imageio.v2 as imageio

                with imageio.get_writer(
                    str(out_mp4), format="FFMPEG", fps=cfg.fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1
                ) as writer:
                    for fr in frames:
                        writer.append_data(np.ascontiguousarray(fr))
                wrote_mp4 = True
            except Exception:
                import cv2

                h_fr, w_fr = frames[0].shape[:2]
                vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(cfg.fps), (w_fr, h_fr))
                for fr in frames:
                    vw.write(cv2.cvtColor(np.ascontiguousarray(fr), cv2.COLOR_RGB2BGR))
                vw.release()

    final_tp = (float(cur_target_pos[0]), float(cur_target_pos[1]), float(cur_target_pos[2]))
    final_tq = tuple(float(x) for x in cur_target_quat)
    trace = SubstepTrace(
        state=trace_states,
        pairs=trace_pairs,
        left_palm_pos_w=trace_lpalm_p,
        left_palm_quat_w=trace_lpalm_q,
        right_palm_pos_w=trace_rpalm_p,
        right_palm_quat_w=trace_rpalm_q,
        left_foot_pos_w=trace_lfoot_p,
        right_foot_pos_w=trace_rfoot_p,
        forbidden_nonpalm_box_n=trace_forbid_box,
        forbidden_nonfeet_ground_n=trace_forbid_gnd,
        fixed_target_pos_w=final_tp,
        fixed_target_quat_w=final_tq,
        mass_kg=box_spec.mass_kg,
        dt=SIM_DT,
        backend="mujoco",
        valid_flags=trace_valid,
    )
    qual = evaluate_episode_qualification(trace, box_spec, QualificationThresholds())

    parity_result = None
    if cfg.parity_check and resolved.parity_dir is not None:
        dump_cand = resolved.parity_dir / f"{cfg.stage}_parity.npz"
        if dump_cand.is_file():
            parity_result = compare_cross_engine_parity(logged_obs, logged_acts, dump_cand, atol=cfg.parity_atol)

    # Compute human-readable tracking summary alongside 5-stage physical qualification
    states_arr = np.asarray(trace_states, dtype=np.float64)
    ctrl_states = states_arr[SUBSTEPS_PER_CTRL - 1 :: SUBSTEPS_PER_CTRL] if len(states_arr) >= SUBSTEPS_PER_CTRL else states_arr
    pelvis_z_arr = ctrl_states[:, 2] if len(ctrl_states) else np.array([0.0])
    box_z_arr = ctrl_states[:, 73] if len(ctrl_states) else np.array([0.0])
    tracking_summary: dict[str, Any] = {
        "clip": ref_clip["clip_dir"].name if ref_clip is not None else None,
        "joint_order": "isaaclab_bfs" if sim_to_sdk_idx is not None else "sdk",
        "min_pelvis_z_m": round(float(np.min(pelvis_z_arr)), 4),
        "final_pelvis_z_m": round(float(pelvis_z_arr[-1]), 4),
        "max_box_z_m": round(float(np.max(box_z_arr)), 4),
        "box_lift_gain_m": round(float(np.max(box_z_arr) - float(b_start[2])), 4),
        "box_xy_disp_m": round(float(np.linalg.norm(ctrl_states[-1, 71:73] - np.asarray(b_start[:2]))), 4) if len(ctrl_states) else 0.0,
        "final_box_to_target_xy_m": round(float(np.linalg.norm(ctrl_states[-1, 71:73] - np.asarray(cur_target_pos[:2]))), 4) if len(ctrl_states) else 0.0,
    }
    if ref_clip is not None and len(ctrl_states) > 0:
        n_cmp = min(len(ctrl_states), int(ref_clip["robot"]["joint_pos"].shape[0]))
        j_err = np.linalg.norm(ctrl_states[:n_cmp, 7:36] - ref_clip["robot"]["joint_pos"][:n_cmp], axis=-1)
        p_err = np.linalg.norm(ctrl_states[:n_cmp, 0:3] - ref_clip["robot"]["body_pos_w"][:n_cmp, 0], axis=-1)
        o_err = np.linalg.norm(ctrl_states[:n_cmp, 71:74] - ref_clip["obj"]["obj_trans"][:n_cmp], axis=-1)
        tracking_summary.update({
            "mean_pelvis_pos_err_m": round(float(np.mean(p_err)), 4),
            "mean_joint_pos_err_rad": round(float(np.mean(j_err)), 4),
            "mean_obj_pos_err_m": round(float(np.mean(o_err)), 4),
            "steps_before_obj_err_030m": int(np.argmax(o_err > 0.30)) if np.any(o_err > 0.30) else int(n_cmp),
            "steps_before_fall_z045m": int(np.argmax(pelvis_z_arr < 0.45)) if np.any(pelvis_z_arr < 0.45) else int(len(pelvis_z_arr)),
        })

    steady_wall_ms = step_wall_times_ms[1:] if len(step_wall_times_ms) > 1 else step_wall_times_ms
    generator_stats = None
    if cfg.stage == "generator" and generator_wrapper is not None:
        generator_stats = {
            "call_interval": int(gen_call_interval),
            "ddim_steps": int(generator_wrapper.policy.num_inference_steps),
            "blend_steps": int(gen_blend_steps),
            "async_mode": bool(use_gen_async),
            "device": str(gen_dev),
            "num_calls": int(gen_calls),
            "mean_infer_ms": round(float(np.mean(gen_infer_times_ms)), 2) if gen_infer_times_ms else 0.0,
            "step0_wall_ms": round(float(step_wall_times_ms[0]), 2) if step_wall_times_ms else 0.0,
            "p95_step_wall_ms": round(float(np.percentile(steady_wall_ms, 95)), 2) if steady_wall_ms else 0.0,
            "max_step_wall_ms": round(float(np.max(steady_wall_ms)), 2) if steady_wall_ms else 0.0,
        }

    box_push_stats = None
    if push_log:
        settle_pos = (
            box_pos_after_last_push
            if box_pos_after_last_push is not None
            else (ctrl_states[-1, 71:74] if len(ctrl_states) else data.qpos[box_qpos_adr : box_qpos_adr + 3].copy())
        )
        before_pos = (
            box_pos_before_first_push
            if box_pos_before_first_push is not None
            else np.asarray(b_start, dtype=np.float64)
        )
        final_box_tilt_deg = (
            math.degrees(math.acos(max(-1.0, min(1.0, float(data.xmat[box_bid].reshape(3, 3)[2, 2])))))
            if box_bid >= 0
            else 0.0
        )
        box_push_stats = {
            "mode": box_push_mode_state["mode"],
            "num_pushes": len(push_log),
            "events": push_log,
            "box_pos_before_first_push": [round(float(v), 4) for v in before_pos],
            "box_pos_after_settle": [round(float(v), 4) for v in settle_pos],
            "push_xy_shift_m": round(float(np.linalg.norm(np.asarray(settle_pos[:2]) - np.asarray(before_pos[:2]))), 4),
            "max_tilt_deg_during_push": round(float(max_box_tilt_during_push_deg), 2),
            "tilt_deg_after_settle": (
                round(float(box_tilt_after_last_push_deg), 2)
                if box_tilt_after_last_push_deg is not None
                else round(float(final_box_tilt_deg), 2)
            ),
            "final_box_to_target_xy_m": tracking_summary["final_box_to_target_xy_m"],
        }

    target_stats = None
    if initial_target_overridden or target_change_log:
        target_stats = {
            "initial_target_pos": [round(float(v), 4) for v in init_target_pos],
            "initial_target_yaw_deg": round(_quat_to_yaw_deg_wxyz(init_target_quat), 2),
            "final_target_pos": [round(float(v), 4) for v in cur_target_pos],
            "final_target_yaw_deg": round(_quat_to_yaw_deg_wxyz(cur_target_quat), 2),
            "num_mid_episode_changes": len(target_change_log),
            "events": target_change_log,
            "final_box_to_target_xy_m": tracking_summary["final_box_to_target_xy_m"],
        }

    exported_rollout_dir: str | None = None
    if cfg.export_rollout_dir and rollout_export_rows:
        clip_out_name = ref_clip["clip_dir"].name if ref_clip is not None else (cfg.clip_name or "data_000")
        export_root = Path(cfg.export_rollout_dir).expanduser().resolve()
        out_clip_dir = export_root / clip_out_name
        out_clip_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_clip_dir / "robot_50hz.npz",
            joint_pos=np.stack([r["joint_pos"] for r in rollout_export_rows], axis=0),
            joint_vel=np.stack([r["joint_vel"] for r in rollout_export_rows], axis=0),
            body_pos_w=np.stack([r["body_pos_w"] for r in rollout_export_rows], axis=0),
            body_quat_w=np.stack([r["body_quat_w"] for r in rollout_export_rows], axis=0),
            body_lin_vel_w=np.stack([r["body_lin_vel_w"] for r in rollout_export_rows], axis=0),
            body_ang_vel_w=np.stack([r["body_ang_vel_w"] for r in rollout_export_rows], axis=0),
        )
        with (out_clip_dir / "obj_motion_global_50hz.pkl").open("wb") as f_obj:
            pickle.dump(
                {
                    "obj_trans": np.stack([r["obj_pos"] for r in rollout_export_rows], axis=0),
                    "obj_rot": np.stack([r["obj_rot"] for r in rollout_export_rows], axis=0),
                    "obj_lin_vel": np.stack([r["obj_lin_vel"] for r in rollout_export_rows], axis=0),
                    "obj_ang_vel": np.stack([r["obj_ang_vel"] for r in rollout_export_rows], axis=0),
                },
                f_obj,
            )
        np.save(
            out_clip_dir / "contact_labels_50hz.npy",
            np.asarray([r["contact"] for r in rollout_export_rows], dtype=bool),
        )
        src_pm = (ref_clip["clip_dir"] / "phase_meta_50hz.npz") if ref_clip is not None else None
        if src_pm is not None and src_pm.is_file():
            shutil.copy2(src_pm, out_clip_dir / "phase_meta_50hz.npz")
        else:
            np.savez(
                out_clip_dir / "phase_meta_50hz.npz",
                fixed_target_pos=cur_target_pos.astype(np.float32),
                fixed_target_quat=cur_target_quat.astype(np.float32),
            )
        if resolved.box_spec_path is not None and resolved.box_spec_path.is_file():
            shutil.copy2(resolved.box_spec_path, export_root / "box_spec.json")
        elif hasattr(box_spec, "to_dict"):
            (export_root / "box_spec.json").write_text(json.dumps(box_spec.to_dict(), indent=2), encoding="utf-8")
        exported_rollout_dir = str(out_clip_dir)

    sim2real_onboard_stats = None
    if onboard_ctx is not None:
        sg = onboard_ctx["safety_guard"]
        prt = onboard_ctx["policy_rt"]
        _pl_end = onboard_ctx.get("planner")
        sim2real_onboard_stats = {
            "export_dir": onboard_ctx["export_dir"],
            "camera": onboard_ctx["cam_kind"],
            "init_vision_valid": bool(onboard_ctx["init_vision_valid"]),
            "depth_render_frames": int(onboard_ctx["depth_render_frames"]),
            "depth_valid_detections": int(onboard_ctx["depth_valid_detections"]),
            "fsm_state_counts": dict(onboard_ctx["fsm_state_counts"]),
            "safety_mode_counts": dict(onboard_ctx["safety_mode_counts"]),
            "safety_fault_latched": bool(sg.fault_latched),
            "safety_fault_reason": str(sg.fault_reason),
            "has_lifted_box": bool(prt.has_lifted_box),
            "task_latched": bool(prt.is_latched),
            "recarry_wakeups": int(onboard_ctx["recarry_wakeups"]),
            "deadlock_escapes": int(prt.deadlock_escapes),
            "final_box_to_target_xy_m": tracking_summary["final_box_to_target_xy_m"],
            "async_planner": bool(onboard_ctx["use_async"]),
            "mean_gen_infer_ms": (
                round(float(np.mean(_pl_end.worker_ms)), 2) if (_pl_end is not None and _pl_end.worker_ms) else 0.0
            ),
            "p95_step_wall_ms": round(float(np.percentile(steady_wall_ms, 95)), 2) if steady_wall_ms else 0.0,
            "max_step_wall_ms": round(float(np.max(steady_wall_ms)), 2) if steady_wall_ms else 0.0,
        }

    report = {
        "schema_version": "mujoco_verify_report_v1",
        "stage": cfg.stage,
        "ref_mode": cfg.ref_mode if cfg.stage == "reference" else None,
        "model_path": str(resolved.input_path),
        "box_spec_sha256": box_spec.sha256(),
        "control_steps": len(logged_acts),
        "substeps_200hz": len(trace_states),
        "recorded_mp4": cfg.record_mp4 if frames else None,
        "exported_rollout_dir": exported_rollout_dir,
        "tracking": tracking_summary,
        "generator_stats": generator_stats,
        "sim2real_onboard_stats": sim2real_onboard_stats,
        "box_push_stats": box_push_stats,
        "target_stats": target_stats,
        "qualification": qual.to_dict(),
        "parity": parity_result,
    }
    if cfg.report_json:
        rp = Path(cfg.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report
