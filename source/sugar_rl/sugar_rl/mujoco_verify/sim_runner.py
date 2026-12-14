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

import json
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sugar_rl.carrybox.bundle import ResolvedModelInput
from sugar_rl.carrybox.names import (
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
from sugar_rl.carrybox.qualification import (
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
    sandbox: bool = False               # infinite interactive generalization sandbox (mouse/keyboard box pushes)
    box_pushes: tuple[tuple[float, float, float, float], ...] = ()  # (t_start_s, fx_n, fy_n, duration_s)
    replan_interval: int = 8            # Generator replan interval in 50 Hz control steps (20=0.40s, 10=0.20s, 8=0.16s, 5=0.10s)
    temporal_ensemble_alpha: float = 0.65  # Exponential blend weight for new chunk over overlap (0.0=disabled, 1.0=hard replace)
    seed: int | None = None             # Optional RNG seed for reproducible Generator diffusion sampling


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


def _build_fast_generator_predictor(generator_wrapper: Any, sample_obs: Any) -> Any:
    """Capture the full DDIM denoising loop inside a single FP32 CUDA Graph (~10x faster on Windows WDDM).

    Guarantees exact numerical parity (max_abs_diff == 0.000000) for DDIMScheduler (prediction_type='epsilon'),
    and falls back transparently to ``generator_wrapper.predict`` on CPU or other schedulers.
    """
    import torch

    dev = str(getattr(generator_wrapper, "device", "cpu"))
    if not (dev.startswith("cuda") and torch.cuda.is_available()):
        return None
    pol = getattr(generator_wrapper, "policy", None)
    sched = getattr(pol, "noise_scheduler", None)
    if pol is None or sched is None or sched.__class__.__name__ != "DDIMScheduler":
        return None
    if getattr(sched.config, "prediction_type", None) != "epsilon":
        return None

    try:
        num_inf = int(pol.num_inference_steps)
        sched.set_timesteps(num_inf, device=dev)
        alphas_cp = sched.alphas_cumprod.to(device=dev, dtype=torch.float32)
        set_a1 = bool(getattr(sched.config, "set_alpha_to_one", True))
        final_alpha = torch.tensor(1.0, device=dev, dtype=torch.float32) if set_a1 else alphas_cp[0]
        step_ratio = int(sched.config.num_train_timesteps) // num_inf
        clip_sample = bool(getattr(sched.config, "clip_sample", True))
        clip_range = float(getattr(sched.config, "clip_sample_range", 1.0))

        ts_list = [int(t.item()) for t in sched.timesteps]
        prev_list = [t - step_ratio for t in ts_list]
        t_tensors = [torch.tensor([t], device=dev, dtype=torch.long) for t in ts_list]
        sqrt_a_t = [alphas_cp[t].sqrt() for t in ts_list]
        sqrt_1ma_t = [(1.0 - alphas_cp[t]).sqrt() for t in ts_list]
        a_prev = [alphas_cp[pt] if pt >= 0 else final_alpha for pt in prev_list]
        sqrt_a_p = [a.sqrt() for a in a_prev]
        sqrt_1ma_p = [(1.0 - a).sqrt() for a in a_prev]

        def _ddim_loop(x0: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            x = x0
            for i in range(len(ts_list)):
                eps = pol.model(x, t_tensors[i], cond, training=False, gen_attn_map=False)[0]
                pred_x0 = (x - sqrt_1ma_t[i] * eps) / sqrt_a_t[i]
                if clip_sample:
                    pred_x0 = pred_x0.clamp(-clip_range, clip_range)
                x = sqrt_a_p[i] * pred_x0 + sqrt_1ma_p[i] * eps
            return x

        with torch.inference_mode():
            od = generator_wrapper._prepare_obs_dict(sample_obs)
            nobs = pol.normalizer.normalize(od)
            c_ex = pol.obs_encoder(nobs, training=False)
            x_ex = torch.randn(c_ex.shape[0], int(pol.action_horizon), int(pol.action_dim), device=dev, dtype=torch.float32)
            for _ in range(3):
                _ddim_loop(x_ex, c_ex)
            torch.cuda.synchronize()
            static_x = x_ex.clone()
            static_c = c_ex.clone()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                static_out = _ddim_loop(static_x, static_c)
            torch.cuda.synchronize()

        # Hold explicit references to every tensor captured inside the CUDA Graph so Python/PyTorch
        # never frees or reuses their GPU buffers while ``cg.replay()`` is active!
        _graph_keepalive = (
            alphas_cp,
            final_alpha,
            t_tensors,
            sqrt_a_t,
            sqrt_1ma_t,
            a_prev,
            sqrt_a_p,
            sqrt_1ma_p,
            static_x,
            static_c,
            static_out,
            cg,
        )

        def _fast_predict(obs_gpu: Any) -> torch.Tensor:
            _ = _graph_keepalive
            with torch.inference_mode():
                od_i = generator_wrapper._prepare_obs_dict(obs_gpu)
                nobs_i = pol.normalizer.normalize(od_i)
                static_c.copy_(pol.obs_encoder(nobs_i, training=False))
                static_x.normal_()
                cg.replay()
                return generator_wrapper._parse_action(pol.normalizer["action"].unnormalize(static_out))

        return _fast_predict
    except Exception:
        return None


def _load_rsl_rl_policy(ckpt_path: Path, expected_obs_dim: int):
    import torch
    from sugar_rl.carrybox.kinematics import RslRlActorCritic

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "policy_state_dict" in ckpt:
        from sugar_rl.supermimic.trainer import load_supermimic_policy_from_payload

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
    policy = RslRlActorCritic(in_dim, in_dim, out_dim, hidden)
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


def run_mujoco_verification(
    resolved: ResolvedModelInput,
    cfg: MuJoCoVerifyConfig,
) -> dict[str, Any]:
    """Execute one offline MuJoCo verification stage and compute 5-stage physical qualification."""
    import mujoco
    import numpy as np

    needs_torch = cfg.stage in ("refiner", "tracker", "generator")
    torch = None
    obs_rebuilder = None
    tracker_builder = None
    sdk_to_sim_idx: list[int] | None = None
    sim_to_sdk_idx: list[int] | None = None
    if needs_torch:
        import torch as _torch
        from sugar_rl.carrybox.obs_rebuild import ObsRebuilder, RefinerFutureRef
        from sugar_rl.carrybox.tracker_obs import TrackerNoiseCfg, TrackerObsBuilder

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

    xml = build_carrybox_mjcf_xml(
        box_spec,
        urdf_path=resolved.urdf_path,
        box_start_pos=b_start,
        target_pos=t_goal,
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

    # Initialize state from reference frame 0 when available
    default_q = np.asarray(DEFAULT_JOINT_POS_LIST, dtype=np.float64)
    action_scale = np.asarray(DEFAULT_ACTION_SCALE_LIST, dtype=np.float64)
    kp = np.asarray(DEFAULT_KP_LIST, dtype=np.float64)
    kd = np.asarray(DEFAULT_KD_LIST, dtype=np.float64)
    eff_lim = np.asarray(DEFAULT_EFFORT_LIMIT_LIST, dtype=np.float64)

    box_bid = contact_body_ids["carry_box"]
    target_ring_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_ring_body")
    target_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target_site")
    t_goal_cur = [float(t_goal[0]), float(t_goal[1]), float(t_goal[2])]

    def _reset_sim_state() -> None:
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
        data.qvel[:] = 0.0
        data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(model, data)

    _reset_sim_state()

    # Load stage policy / generator
    policy = None
    generator_wrapper = None
    fast_gen_predict = None
    gen_obs_buf: dict[str, Any] | None = None
    gen_cmd_chunk: Any = None
    gen_exec_hist: Any = None
    gen_call_interval = 20
    gen_chunk_step = 0

    if cfg.stage == "refiner":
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
        gen_device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            # Compatibility shim for diffusers >= 0.32 on PyTorch < 2.4 (missing torch.xpu/mps/etc.)
            import types as _types

            _empty_dev = _types.SimpleNamespace(
                empty_cache=lambda: None,
                is_available=lambda: False,
                device_count=lambda: 0,
                manual_seed=lambda *a, **k: None,
                manual_seed_all=lambda *a, **k: None,
            )
            for _dev_attr in ("xpu", "mps", "npu", "mlu", "musa", "hpu"):
                if not hasattr(torch, _dev_attr):
                    setattr(torch, _dev_attr, _empty_dev)

            from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper

            generator_wrapper = GeneratorWrapper.load(str(resolved.generator_ckpt), device=gen_device)
            n_obs = int(generator_wrapper.n_obs_steps)
            n_act = int(generator_wrapper.n_action_steps)
            hist_len = (n_obs - 1) * IL_DOWNSAMPLE_RATE + 1
            max_act = (n_act - 1) * IL_DOWNSAMPLE_RATE + 1
            req_iv = int(cfg.replan_interval) if int(cfg.replan_interval) > 0 else 8
            gen_call_interval = max(1, min(req_iv, max(1, max_act)))
            te_alpha = float(getattr(cfg, "temporal_ensemble_alpha", 0.0) or 0.0)
            print(
                f"[Generator] replan_interval={gen_call_interval} steps "
                f"({gen_call_interval * CTRL_DT:.2f}s / {1.0 / (gen_call_interval * CTRL_DT):.1f} Hz, "
                f"chunk_len={max_act} steps, te_alpha={te_alpha:.2f})",
                flush=True,
            )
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
        if cfg.stage == "generator":
            n_steps = (ref_len + 150) if cfg.max_steps <= 0 else int(cfg.max_steps)
        else:
            n_steps = ref_len if cfg.max_steps <= 0 else min(cfg.max_steps, ref_len)
    else:
        n_steps = 750 if cfg.max_steps <= 0 else max(1, int(cfg.max_steps))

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
    ui_state: dict[str, Any] = {
        "paused": False,
        "need_reset": False,
        "need_rand_target": False,
        "need_rand_box": False,
        "push_mag_n": 11.0,
        "push_vec": [0.0, 0.0],
        "push_steps_left": 0,
    }
    ui_rng = np.random.default_rng()

    def _on_key(keycode: int) -> None:
        if keycode == 32:  # Space
            ui_state["paused"] = not ui_state["paused"]
            print(f"[Sandbox] {'PAUSED' if ui_state['paused'] else 'RESUMED'}", flush=True)
        elif keycode in (82, 114):  # R
            ui_state["need_reset"] = True
        elif keycode in (84, 116):  # T: random green target circle
            ui_state["need_rand_target"] = True
        elif keycode in (66, 98):  # B: random box position
            ui_state["need_rand_box"] = True
        elif keycode in (80, 112):  # P: random horizontal push force on box
            ang = float(ui_rng.uniform(0.0, 2.0 * math.pi))
            mag = float(ui_state["push_mag_n"]) * float(ui_rng.uniform(0.85, 1.20))
            ui_state["push_vec"] = [mag * math.cos(ang), mag * math.sin(ang)]
            ui_state["push_steps_left"] = 13  # 0.26 s
            print(f"[Sandbox] Push box F=({ui_state['push_vec'][0]:+.1f}, {ui_state['push_vec'][1]:+.1f}) N (0.26s)", flush=True)
        elif keycode in (73, 105, 265):  # I / Up: +X
            mag = float(ui_state["push_mag_n"])
            ui_state["push_vec"] = [mag, 0.0]
            ui_state["push_steps_left"] = 13
            print(f"[Sandbox] Push box +X ({mag:.0f} N)", flush=True)
        elif keycode in (75, 107, 264):  # K / Down: -X
            mag = float(ui_state["push_mag_n"])
            ui_state["push_vec"] = [-mag, 0.0]
            ui_state["push_steps_left"] = 13
            print(f"[Sandbox] Push box -X ({mag:.0f} N)", flush=True)
        elif keycode in (74, 106, 263):  # J / Left: +Y
            mag = float(ui_state["push_mag_n"])
            ui_state["push_vec"] = [0.0, mag]
            ui_state["push_steps_left"] = 13
            print(f"[Sandbox] Push box +Y ({mag:.0f} N)", flush=True)
        elif keycode in (76, 108, 262):  # L / Right: -Y
            mag = float(ui_state["push_mag_n"])
            ui_state["push_vec"] = [0.0, -mag]
            ui_state["push_steps_left"] = 13
            print(f"[Sandbox] Push box -Y ({mag:.0f} N)", flush=True)
        elif keycode == 91:  # [
            ui_state["push_mag_n"] = max(6.0, float(ui_state["push_mag_n"]) - 2.0)
            print(f"[Sandbox] Push force -> {ui_state['push_mag_n']:.0f} N", flush=True)
        elif keycode == 93:  # ]
            ui_state["push_mag_n"] = min(40.0, float(ui_state["push_mag_n"]) + 2.0)
            print(f"[Sandbox] Push force -> {ui_state['push_mag_n']:.0f} N", flush=True)

    viewer_ctx = None
    if not cfg.headless:
        try:
            import mujoco.viewer

            viewer_ctx = mujoco.viewer.launch_passive(model, data, key_callback=_on_key)
            if pelvis_bid >= 0:
                viewer_ctx.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer_ctx.cam.trackbodyid = pelvis_bid
            viewer_ctx.cam.distance = 2.75
            viewer_ctx.cam.azimuth = 128.0
            viewer_ctx.cam.elevation = -42.0
            viewer_ctx.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = 1
            viewer_ctx.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTOBJ] = 1
            print(
                "[InteractiveControls] 鼠标双击箱子 + Ctrl+右键拖动 = 直接拉出红色力箭头推箱子 (Ctrl+左键=旋转)\n"
                "  键盘热键: I/K/J/L(或方向键)=推箱子 | P=随机推箱子 | B=随机重放箱子 | T=移动绿色目标圈 | [/]=调推力 | R=重置 | Space=暂停",
                flush=True,
            )
        except Exception:
            viewer_ctx = None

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

    step_period_s = CTRL_DT / max(float(cfg.speed), 0.05)
    next_tick = time.perf_counter()
    infinite_sandbox = bool(cfg.sandbox and viewer_ctx is not None)
    max_trace_steps = 2000 if infinite_sandbox else (n_steps + 10)
    prev_custom_push = False
    ep_step = 0
    gen_replan_count = 0
    gen_replan_time_s = 0.0
    loop_t0 = time.perf_counter()

    if cfg.seed is not None and torch is not None:
        torch.manual_seed(int(cfg.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(cfg.seed))

    try:
        while infinite_sandbox or ep_step < n_steps:
            if viewer_ctx is not None and not viewer_ctx.is_running():
                break

            if viewer_ctx is not None and ui_state["paused"] and not ui_state["need_reset"]:
                viewer_ctx.sync()
                time.sleep(0.015)
                next_tick = time.perf_counter()
                continue

            if ui_state["need_reset"]:
                ui_state["need_reset"] = False
                ui_state["push_steps_left"] = 0
                ui_state["push_vec"] = [0.0, 0.0]
                if viewer_ctx is not None:
                    with viewer_ctx.lock():
                        _reset_sim_state()
                else:
                    _reset_sim_state()
                last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
                for _kh in live_hist:
                    live_hist[_kh].clear()
                gen_cmd_chunk = None
                gen_chunk_step = 0
                ep_step = 0
                next_tick = time.perf_counter()
                print("[Sandbox] Episode reset to t=0.", flush=True)

            if ui_state["need_rand_target"]:
                ui_state["need_rand_target"] = False
                bx_now, by_now = float(data.qpos[box_qpos_adr]), float(data.qpos[box_qpos_adr + 1])
                ang_t = float(ui_rng.uniform(-0.85, 0.85))
                dist_t = float(ui_rng.uniform(1.15, 2.20))
                t_goal_cur = [bx_now + dist_t * math.cos(ang_t), by_now + dist_t * math.sin(ang_t), float(box_spec.half_extents[2])]
                if viewer_ctx is not None:
                    with viewer_ctx.lock():
                        if target_ring_bid >= 0:
                            model.body_pos[target_ring_bid] = [t_goal_cur[0], t_goal_cur[1], 0.0]
                        if target_sid >= 0:
                            model.site_pos[target_sid] = t_goal_cur
                        mujoco.mj_forward(model, data)
                print(f"[Sandbox] Moved green target -> ({t_goal_cur[0]:.2f}, {t_goal_cur[1]:.2f})", flush=True)

            if ui_state["need_rand_box"]:
                ui_state["need_rand_box"] = False
                rx_now, ry_now = float(data.qpos[rob_qpos_adr]), float(data.qpos[rob_qpos_adr + 1])
                rq_now = data.qpos[rob_qpos_adr + 3 : rob_qpos_adr + 7]
                ryaw = math.atan2(2.0 * (rq_now[0] * rq_now[3] + rq_now[1] * rq_now[2]), 1.0 - 2.0 * (rq_now[2] ** 2 + rq_now[3] ** 2))
                b_ang = ryaw + float(ui_rng.uniform(-0.65, 0.65))
                b_dist = float(ui_rng.uniform(1.05, 1.85))
                b_yaw = ryaw + float(ui_rng.uniform(-0.35, 0.35))
                if viewer_ctx is not None:
                    with viewer_ctx.lock():
                        data.qpos[box_qpos_adr : box_qpos_adr + 3] = [
                            rx_now + b_dist * math.cos(b_ang),
                            ry_now + b_dist * math.sin(b_ang),
                            float(box_spec.half_extents[2]),
                        ]
                        data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7] = [math.cos(0.5 * b_yaw), 0.0, 0.0, math.sin(0.5 * b_yaw)]
                        data.qvel[box_qvel_adr : box_qvel_adr + 6] = 0.0
                        mujoco.mj_forward(model, data)
                print(
                    f"[Sandbox] Respawned box -> ({float(data.qpos[box_qpos_adr]):.2f}, {float(data.qpos[box_qpos_adr + 1]):.2f})",
                    flush=True,
                )

            step_idx = ep_step
            ep_t_s = ep_step * CTRL_DT
            s84 = _pack_state_84()
            body_pos_w = torch.as_tensor(np.asarray(data.xpos[tracked_body_ids], dtype=np.float32)).unsqueeze(0) if torch is not None else None
            body_quat_w = torch.as_tensor(np.asarray(data.xquat[tracked_body_ids], dtype=np.float32)).unsqueeze(0) if torch is not None else None

            if cfg.stage == "reference":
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
                    from sugar_rl.carrybox.kinematics import quat_apply_inv
                    from sugar_rl.carrybox.obs_rebuild import subtract_frame_transforms

                    anc_p = body_pos_w[:, 7]
                    anc_q = body_quat_w[:, 7]
                    o_pb, o_qb = subtract_frame_transforms(anc_p, anc_q, st_t[:, 71:74], st_t[:, 74:78])
                    t_pos_t = torch.tensor(t_goal_cur, dtype=torch.float32).reshape(1, 3)
                    t_quat_t = (
                        torch.tensor(ref_clip["fixed_target_quat"], dtype=torch.float32).reshape(1, 4)
                        if (ref_clip is not None and ref_clip["fixed_target_quat"] is not None)
                        else torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
                    )
                    tg_pb, tg_qb = subtract_frame_transforms(anc_p, anc_q, t_pos_t, t_quat_t)
                    pg = quat_apply_inv(st_t[:, 3:7], torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32))
                    jp = st_t[:, 7:36][:, sdk_to_sim_idx] if sdk_to_sim_idx is not None else st_t[:, 7:36]
                    _gdev = getattr(generator_wrapper, "device", "cpu")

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
                        _gobs0 = GeneratorObs(**{k: v.to(_gdev) for k, v in gen_obs_buf.items()})
                        if fast_gen_predict is None:
                            fast_gen_predict = _build_fast_generator_predictor(generator_wrapper, _gobs0)
                            loop_t0 = time.perf_counter()
                        if cfg.seed is not None:
                            torch.manual_seed(int(cfg.seed))
                            if torch.cuda.is_available():
                                torch.cuda.manual_seed_all(int(cfg.seed))
                        _pred_fn = fast_gen_predict if fast_gen_predict is not None else generator_wrapper.predict
                        _t_gp = time.perf_counter()
                        gen_cmd_chunk = _pred_fn(_gobs0).detach().cpu()
                        gen_replan_time_s += time.perf_counter() - _t_gp
                        gen_replan_count += 1
                        gen_chunk_step = 0
                    else:
                        cur_frame = {
                            "obj_pos_b": o_pb, "obj_ori_b": o_qb, "joint_pos": jp,
                            "project_gravity": pg, "target_obj_pos_b": tg_pb,
                            "target_obj_ori_b": tg_qb, "last_command": gen_exec_hist[:, 0],
                        }
                        for k, v in cur_frame.items():
                            gen_obs_buf[k][:, :-1] = gen_obs_buf[k][:, 1:].clone()
                            gen_obs_buf[k][:, -1] = v
                        if gen_chunk_step >= gen_call_interval:
                            _gobs = GeneratorObs(**{k: v.to(_gdev) for k, v in gen_obs_buf.items()})
                            _pred_fn = fast_gen_predict if fast_gen_predict is not None else generator_wrapper.predict
                            _t_gp = time.perf_counter()
                            new_chunk = _pred_fn(_gobs).detach().cpu()
                            if gen_cmd_chunk is not None and 0.0 < te_alpha < 1.0:
                                overlap = min(int(new_chunk.shape[1]), max(0, int(gen_cmd_chunk.shape[1]) - gen_call_interval))
                                if overlap > 0:
                                    old_tail = gen_cmd_chunk[:, gen_call_interval : gen_call_interval + overlap, :]
                                    blended = new_chunk.clone()
                                    blended[:, :overlap, :35] = te_alpha * new_chunk[:, :overlap, :35] + (1.0 - te_alpha) * old_tail[:, :, :35]
                                    new_chunk = blended
                            gen_cmd_chunk = new_chunk
                            gen_replan_time_s += time.perf_counter() - _t_gp
                            gen_replan_count += 1
                            gen_chunk_step = 0

                    cmd_gen = gen_cmd_chunk[:, min(gen_chunk_step, gen_cmd_chunk.shape[1] - 1), :]
                    gen_exec_hist[:, :-1] = gen_exec_hist[:, 1:].clone()
                    gen_exec_hist[:, -1] = cmd_gen
                    gen_chunk_step += 1
                    cmd_t = cmd_gen.clone()
                    if sim_to_sdk_idx is not None:
                        cmd_t[:, 0:29] = cmd_gen[:, 0:29][:, sim_to_sdk_idx]
                else:
                    cmd_36 = np.zeros(GENERATOR_CMD_DIM, dtype=np.float32)
                    if ref_clip is not None:
                        from sugar_rl.carrybox.names import quat_apply_inv_py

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

            if ep_step < max_trace_steps:
                logged_obs.append(obs_vec)
                logged_acts.append(action.copy())
            last_action = action.astype(np.float32)

            # Compute active external box perturbation force (keyboard hotkey + scripted --box-push)
            push_fx, push_fy = 0.0, 0.0
            if ui_state["push_steps_left"] > 0:
                push_fx += float(ui_state["push_vec"][0])
                push_fy += float(ui_state["push_vec"][1])
                ui_state["push_steps_left"] -= 1
            for p_t0, p_fx, p_fy, p_dur in cfg.box_pushes:
                if p_t0 <= ep_t_s < (p_t0 + p_dur):
                    push_fx += float(p_fx)
                    push_fy += float(p_fy)
            custom_push_active = (abs(push_fx) + abs(push_fy)) > 1e-4

            # Step physics (kinematic playback vs 4 x 5 ms calibrated PD actuation)
            if cfg.stage == "reference" and cfg.ref_mode == "kinematic" and ref_clip is not None:
                i_kin = min(step_idx, int(ref_clip["robot"]["joint_pos"].shape[0]) - 1)
                data.qpos[rob_qpos_adr : rob_qpos_adr + 3] = ref_clip["robot"]["body_pos_w"][i_kin, 0]
                data.qpos[rob_qpos_adr + 3 : rob_qpos_adr + 7] = ref_clip["robot"]["body_quat_w"][i_kin, 0]
                for j, adr in enumerate(joint_qpos_adrs):
                    data.qpos[adr] = float(ref_clip["robot"]["joint_pos"][i_kin, j])
                data.qpos[box_qpos_adr : box_qpos_adr + 3] = ref_clip["obj"]["obj_trans"][i_kin]
                data.qpos[box_qpos_adr + 3 : box_qpos_adr + 7] = _rotmat_to_quat_wxyz_np(ref_clip["obj"]["obj_rot"][i_kin])
                mujoco.mj_forward(model, data)
                if ep_step < max_trace_steps:
                    for _ in range(SUBSTEPS_PER_CTRL):
                        _record_substep()
            else:
                action_sdk = action[sim_to_sdk_idx] if (cfg.stage != "reference" and sim_to_sdk_idx is not None) else action
                q_target = default_q + action_scale * action_sdk.astype(np.float64)

                def _step_substeps() -> None:
                    nonlocal prev_custom_push
                    for _ in range(SUBSTEPS_PER_CTRL):
                        if viewer_ctx is not None and viewer_ctx.perturb.active:
                            data.xfrc_applied[:] = 0.0
                            mujoco.mjv_applyPerturbForce(model, data, viewer_ctx.perturb)
                        elif custom_push_active or prev_custom_push:
                            data.xfrc_applied[box_bid, :] = 0.0
                        if custom_push_active:
                            data.xfrc_applied[box_bid, 0] += push_fx
                            data.xfrc_applied[box_bid, 1] += push_fy
                        q_cur = np.array([data.qpos[a] for a in joint_qpos_adrs], dtype=np.float64)
                        qd_cur = np.array([data.qvel[a] for a in joint_qvel_adrs], dtype=np.float64)
                        tau = np.clip(kp * (q_target - q_cur) - kd * qd_cur, -eff_lim, eff_lim)
                        data.ctrl[:NUM_JOINTS] = tau
                        mujoco.mj_step(model, data)
                        if ep_step < max_trace_steps:
                            _record_substep()
                    prev_custom_push = custom_push_active

                if viewer_ctx is not None:
                    with viewer_ctx.lock():
                        _step_substeps()
                else:
                    _step_substeps()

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

                if ref_ee_trajs is not None and cfg.stage != "generator" and not cfg.sandbox:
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
                vx_w, vy_w = rx_c - float(t_goal_cur[0]), ry_c - float(t_goal_cur[1])
                vn_w = math.hypot(vx_w, vy_w)
                wp_pos = np.array(
                    [
                        float(t_goal_cur[0]) + (0.48 * vx_w / vn_w if vn_w > 0.15 else -0.48),
                        float(t_goal_cur[1]) + (0.48 * vy_w / vn_w if vn_w > 0.15 else 0.0),
                        0.055,
                    ],
                    dtype=np.float64,
                )
                force_arrow_pts = None
                if custom_push_active:
                    f_mag = math.hypot(push_fx, push_fy)
                    arr_len = min(0.65, max(0.24, f_mag / 38.0))
                    f0 = np.array([bx_cur[0], bx_cur[1], bx_cur[2] + float(box_spec.half_extents[2]) + 0.02], dtype=np.float64)
                    f1 = f0 + np.array([arr_len * push_fx / f_mag, arr_len * push_fy / f_mag, 0.0], dtype=np.float64)
                    force_arrow_pts = (f0, f1)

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
                        force_arrow=force_arrow_pts,
                        reset_scene=False,
                    )
                    frames.append(renderer.render().copy())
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
                            force_arrow=force_arrow_pts,
                            reset_scene=True,
                        )
                    viewer_ctx.sync()
                    if cfg.realtime:
                        next_tick += step_period_s
                        rem = next_tick - time.perf_counter()
                        if rem > 0.0025:
                            time.sleep(rem - 0.0015)
                        while time.perf_counter() < next_tick:
                            pass
                        if rem < -0.03:
                            next_tick = time.perf_counter()
            ep_step += 1
    finally:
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
        if renderer is not None:
            renderer.close()
        if viewer_ctx is not None:
            viewer_ctx.close()
    loop_elapsed_s = max(time.perf_counter() - loop_t0, 1e-6)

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

    fixed_tq = (
        tuple(float(x) for x in ref_clip["fixed_target_quat"])
        if (ref_clip is not None and ref_clip["fixed_target_quat"] is not None)
        else (1.0, 0.0, 0.0, 0.0)
    )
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
        fixed_target_pos_w=tuple(float(x) for x in t_goal_cur),
        fixed_target_quat_w=fixed_tq,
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
    if len(ctrl_states):
        final_box_xy_err = float(np.linalg.norm(ctrl_states[-1, 71:73] - np.asarray(t_goal_cur[:2], dtype=np.float64)))
        final_box_z = float(ctrl_states[-1, 73])
        bq_end = ctrl_states[-1, 74:78]
        r22_end = max(-1.0, min(1.0, float(1.0 - 2.0 * (bq_end[1] * bq_end[1] + bq_end[2] * bq_end[2]))))
        final_box_tilt_deg = float(math.degrees(math.acos(r22_end)))
        min_box_xy_err = float(np.min(np.linalg.norm(ctrl_states[:, 71:73] - np.asarray(t_goal_cur[:2], dtype=np.float64), axis=-1)))
    else:
        final_box_xy_err = 0.0
        final_box_z = 0.0
        final_box_tilt_deg = 0.0
        min_box_xy_err = 0.0
    tracking_summary: dict[str, Any] = {
        "clip": ref_clip["clip_dir"].name if ref_clip is not None else None,
        "joint_order": "isaaclab_bfs" if sim_to_sdk_idx is not None else "sdk",
        "min_pelvis_z_m": round(float(np.min(pelvis_z_arr)), 4),
        "final_pelvis_z_m": round(float(pelvis_z_arr[-1]), 4),
        "max_box_z_m": round(float(np.max(box_z_arr)), 4),
        "final_box_z_m": round(final_box_z, 4),
        "box_lift_gain_m": round(float(np.max(box_z_arr) - float(b_start[2])), 4),
        "box_xy_disp_m": round(float(np.linalg.norm(ctrl_states[-1, 71:73] - np.asarray(b_start[:2]))), 4) if len(ctrl_states) else 0.0,
        "final_obj_xy_err_m": round(final_box_xy_err, 4),
        "min_obj_xy_err_m": round(min_box_xy_err, 4),
        "final_box_tilt_deg": round(final_box_tilt_deg, 2),
        "wall_fps": round(float(ep_step) / loop_elapsed_s, 1),
    }
    if cfg.stage == "generator":
        tracking_summary.update({
            "replan_interval": int(gen_call_interval),
            "gen_replan_count": int(gen_replan_count),
            "gen_replan_avg_ms": round(1000.0 * gen_replan_time_s / max(gen_replan_count, 1), 2),
        })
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

    report = {
        "schema_version": "mujoco_verify_report_v1",
        "stage": cfg.stage,
        "ref_mode": cfg.ref_mode if cfg.stage == "reference" else None,
        "model_path": str(resolved.input_path),
        "box_spec_sha256": box_spec.sha256(),
        "control_steps": len(logged_acts),
        "substeps_200hz": len(trace_states),
        "recorded_mp4": cfg.record_mp4 if frames else None,
        "tracking": tracking_summary,
        "qualification": qual.to_dict(),
        "parity": parity_result,
    }
    if cfg.report_json:
        rp = Path(cfg.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report
