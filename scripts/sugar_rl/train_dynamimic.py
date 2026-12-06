#!/usr/bin/env python3
"""Train Stage 1 (Refiner) or Stage 2 (Tracker) via DynaMimic coupled world model.

Implements Sections 6 & 7 of ``dynamimic_g1_carrybox_optimization_design.md`` and
Section 5 of ``dynamimic_g1_carrybox_colab_mujoco_full_plan.md``.

Supports:
- Live IsaacLab PhysX collection (``Sugar-G129dof-CarryBoxUnified-Refiner`` / ``-Tracker``)
- Offline world-model self-contained smoke mode (``--offline-sim``)
- ``--wm-updates``, ``--horizon-by-phase``, ``--wm-init``, ``--independent-wm``,
  ``--teacher-ckpt``, ``--resume``, ``--diagnostic``, ``--seed``
- Persistent ``training.jsonl``, live TensorBoard ``tb/``, ``stage_state.json``, and
  RSL-RL / ``play.py`` compatible checkpoint exports.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from sugar_rl.dynamimic.dynamics import DynaMimicWorldModel, PhysicsContext
from sugar_rl.dynamimic.names import (
    BoxSpec,
    COUPLED_STATE_DIM,
    FUTURE_FRAMES,
    GENERATOR_CMD_DIM,
    NUM_JOINTS,
    REFINER_OBS_DIM,
    TRACKER_OBS_DIM,
)
from sugar_rl.dynamimic.obs_rebuild import RefinerFutureRef
from sugar_rl.dynamimic.qualification import compute_carrybox_phase_rewards
from sugar_rl.dynamimic.runtime import (
    ActuatorContext,
    ReferenceTrajectoryBank,
    SubstepContactCollector,
    TransitionBuffer,
    extract_coupled_state_from_env,
    get_env_joint_maps,
)
from sugar_rl.dynamimic.tracker_obs import TrackerNoiseCfg, TrackerObsBuilder
from sugar_rl.dynamimic.training import (
    DynaMimicStageConfig,
    DynaMimicTrainer,
    RolloutMetricsTracker,
    parse_horizon_by_phase,
)


def _build_dummy_future_ref(batch_size: int, device: torch.device, box_spec: BoxSpec) -> RefinerFutureRef:
    z0 = box_spec.half_extents[2]
    return RefinerFutureRef(
        joint_pos=torch.zeros(batch_size, FUTURE_FRAMES, NUM_JOINTS, device=device),
        joint_vel=torch.zeros(batch_size, FUTURE_FRAMES, NUM_JOINTS, device=device),
        anchor_pos_w=torch.tensor([0.0, 0.0, 0.80], device=device).view(1, 1, 3).expand(batch_size, FUTURE_FRAMES, 3).clone(),
        anchor_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).view(1, 1, 4).expand(batch_size, FUTURE_FRAMES, 4).clone(),
        obj_pos_w=torch.tensor([0.45, 0.0, z0], device=device).view(1, 1, 3).expand(batch_size, FUTURE_FRAMES, 3).clone(),
        obj_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).view(1, 1, 4).expand(batch_size, FUTURE_FRAMES, 4).clone(),
        obj_lin_vel_w=torch.zeros(batch_size, FUTURE_FRAMES, 3, device=device),
        obj_ang_vel_w=torch.zeros(batch_size, FUTURE_FRAMES, 3, device=device),
    )


def _make_initial_states(num_envs: int, box_spec: BoxSpec, device: torch.device) -> torch.Tensor:
    s = torch.zeros(num_envs, COUPLED_STATE_DIM, device=device)
    s[:, 2] = 0.75
    s[:, 3] = 1.0
    s[:, 71] = 0.45
    s[:, 73] = box_spec.half_extents[2]
    s[:, 74] = 1.0
    return s


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DynaMimic Refiner (Stage 1) or Tracker (Stage 2).")
    parser.add_argument("--stage", choices=["refiner", "tracker"], required=True)
    parser.add_argument("--task", type=str, default=None, help="IsaacLab Gym task ID.")
    parser.add_argument("--motion-dir", type=str, default=None, help="Training motion folder.")
    parser.add_argument("--box-spec", type=str, default=None, help="Path to box_spec.json.")
    parser.add_argument("--log-dir", type=str, required=True, help="Run output directory.")
    parser.add_argument("--num_envs", "--num-envs", dest="num_envs", type=int, default=8)
    parser.add_argument("--budget", type=int, default=1000, help="Total training iterations / budget.")
    parser.add_argument("--interval", type=int, default=100, help="Checkpoint & validation interval.")
    parser.add_argument("--steps-per-iter", type=int, default=24, help="Real control steps collected per iter.")
    parser.add_argument("--wm-updates", type=int, default=8)
    parser.add_argument("--wm-batch-size", type=int, default=-1, help="WM batch size (-1 = auto by num_envs & device).")
    parser.add_argument("--bptt-batch-size", type=int, default=-1, help="BPTT/Critic batch size (-1 = auto by num_envs & device).")
    parser.add_argument(
        "--wm-warmup-iters",
        type=int,
        default=-1,
        help="Iterations to fit WM + Critic before starting Actor BPTT (-1 = auto: 0 with --wm-init else min(30, budget//10)).",
    )
    parser.add_argument("--horizon-by-phase", type=str, default=None)
    parser.add_argument("--wm-init", type=str, default=None, help="Optional pretrained wm_dynamimic.pt path.")
    parser.add_argument("--independent-wm", action="store_true", help="Train Stage 2 WM from scratch instead of inheriting.")
    parser.add_argument("--teacher-ckpt", type=str, default=None, help="Stage 1 teacher_frozen.pt for Stage 2 KL distill.")
    parser.add_argument("--resume", type=str, default=None, help="Resumable DynaMimic checkpoint path.")
    parser.add_argument("--diagnostic", action="store_true", help="Log extra WM/actor diagnostic scalars.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--offline-sim", action="store_true", help="Run self-contained PyTorch WM collection without IsaacLab.")
    return parser.parse_args()


def _create_isaaclab_env(args: argparse.Namespace):
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("ACCEPT_EULA", "Y")
    os.environ.setdefault("PRIVACY_CONSENT", "Y")
    if not os.environ.get("VK_DRIVER_FILES") or not os.environ.get("VK_ICD_FILENAMES"):
        for icd in ("/etc/vulkan/icd.d/nvidia_icd.json", "/usr/share/vulkan/icd.d/nvidia_icd.json"):
            if os.path.isfile(icd):
                os.environ.setdefault("VK_DRIVER_FILES", icd)
                os.environ.setdefault("VK_ICD_FILENAMES", icd)
                break

    print(f"[DynaMimic:{args.stage}] [1/4] Launching Isaac Sim AppLauncher (headless={args.headless})...", flush=True)
    from isaaclab.app import AppLauncher

    # Disable strict RTX driver-version rejection (fixes ERROR_INCOMPATIBLE_DRIVER on Colab CUDA 13.0 / 580+ drivers)
    launcher = AppLauncher(
        headless=True if args.headless else False,
        enable_cameras=False,
        kit_args="--/rtx/verifyDriverVersion/enabled=false",
    )
    app = launcher.app

    print(f"[DynaMimic:{args.stage}] [2/4] Building IsaacLab env & importing G1 URDF (num_envs={args.num_envs})...", flush=True)
    import gymnasium as gym
    import isaaclab.sim as sim_utils
    import sugar_rl.tasks  # noqa: F401  registers Sugar-G129dof-CarryBoxUnified-*

    task_id = args.task or (
        "Sugar-G129dof-CarryBoxUnified-Refiner" if args.stage == "refiner" else "Sugar-G129dof-CarryBoxUnified-Tracker"
    )
    env_cfg = gym.spec(task_id).kwargs["env_cfg_entry_point"]
    mod_name, cls_name = env_cfg.split(":")
    import importlib

    cfg_cls = getattr(importlib.import_module(mod_name), cls_name)
    cfg = cfg_cls()
    cfg.scene.num_envs = int(args.num_envs)
    # In headless training (no cameras), strip remote NVIDIA Nucleus MDL ground shaders & sensor debug_vis markers
    # to avoid slow S3/Nucleus fetches and rtx.neuraylib / libGLU.so.1 stalls on headless cloud/Colab containers.
    if args.headless:
        if hasattr(cfg.scene, "terrain") and getattr(cfg.scene.terrain, "visual_material", None) is not None:
            cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.35, 0.38, 0.42),
                roughness=0.7,
            )
        for attr_name in vars(cfg.scene):
            sub_cfg = getattr(cfg.scene, attr_name, None)
            if sub_cfg is not None and hasattr(sub_cfg, "debug_vis") and getattr(sub_cfg, "debug_vis", False):
                sub_cfg.debug_vis = False
    # Scale PhysX rigid patch buffer to num_envs so T4 (16GB) / L4 (24GB) avoid unnecessary VRAM pre-allocation
    if hasattr(cfg, "sim") and hasattr(cfg.sim, "physx") and hasattr(cfg.sim.physx, "gpu_max_rigid_patch_count"):
        cfg.sim.physx.gpu_max_rigid_patch_count = max(2**15, min(10 * 2**15, int(args.num_envs) * 128))
    if args.motion_dir:
        cfg.commands.motion.motion_folder = args.motion_dir
    env = gym.make(task_id, cfg=cfg)
    print(f"[DynaMimic:{args.stage}] [3/4] IsaacLab env created ({task_id}); calling env.reset()...", flush=True)
    return app, env


def main() -> None:
    args = _parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    box_spec = BoxSpec.load(args.box_spec) if args.box_spec else BoxSpec.default_carrybox()
    horizon_map = parse_horizon_by_phase(args.horizon_by_phase)

    wm: DynaMimicWorldModel | None = None
    has_pretrained_wm = bool(args.wm_init and not args.independent_wm)
    if has_pretrained_wm:
        wm, _ = DynaMimicWorldModel.load_checkpoint(args.wm_init, device=device)
        print(f"[DynaMimic] Loaded pretrained WM from {args.wm_init}")

    if args.wm_warmup_iters >= 0:
        wm_warmup_iters = int(args.wm_warmup_iters)
    else:
        wm_warmup_iters = 0 if has_pretrained_wm else min(30, max(0, int(args.budget) // 10))

    use_gpu = device.type == "cuda"
    wm_batch_size = (
        int(args.wm_batch_size)
        if args.wm_batch_size > 0
        else (256 if (use_gpu and args.num_envs >= 256) else (128 if (use_gpu and args.num_envs >= 64) else 64))
    )
    bptt_batch_size = (
        int(args.bptt_batch_size)
        if args.bptt_batch_size > 0
        else (128 if (use_gpu and args.num_envs >= 256) else 64)
    )

    actor_obs_dim = REFINER_OBS_DIM if args.stage == "refiner" else TRACKER_OBS_DIM
    cfg = DynaMimicStageConfig(
        stage=args.stage,
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=REFINER_OBS_DIM,
        wm_updates=args.wm_updates,
        wm_batch_size=wm_batch_size,
        bptt_batch_size=bptt_batch_size,
        wm_warmup_iters=wm_warmup_iters,
        horizon_by_phase=horizon_map,
        seed=args.seed,
        device=str(device),
    )

    trainer = DynaMimicTrainer(
        cfg=cfg,
        box_spec=box_spec,
        log_dir=args.log_dir,
        world_model=wm,
        teacher_ckpt=args.teacher_ckpt if args.stage == "tracker" else None,
    )
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"[DynaMimic] Resumed from {args.resume} at iteration={trainer.iteration}")

    app = None
    env = None
    contact_collector = None
    ref_bank: ReferenceTrajectoryBank | None = None
    sdk_to_sim_idx: torch.Tensor | None = None
    sim_to_sdk_idx: torch.Tensor | None = None
    if not args.offline_sim:
        app, env = _create_isaaclab_env(args)
        sdk_to_sim_idx, sim_to_sdk_idx = get_env_joint_maps(env.unwrapped, device=device)
        trainer.set_joint_order_maps(sdk_to_sim_idx, sim_to_sdk_idx)
        if sdk_to_sim_idx is not None:
            print("[DynaMimic] Configured IsaacLab (BFS) <-> Unitree SDK 29-DoF joint order permutation.", flush=True)
        act_ctx = ActuatorContext.from_isaaclab_env(env.unwrapped, device=device)
        trainer.obs_rebuilder.default_joint_pos.copy_(act_ctx.default_joint_pos.to(device))
        contact_collector = SubstepContactCollector(env.unwrapped)
        contact_collector.attach_to_env()
        try:
            cmd_term0 = env.unwrapped.command_manager.get_term("motion")
            ref_bank = ReferenceTrajectoryBank.from_isaaclab_command(cmd_term0, device=device)
            print(f"[DynaMimic] Loaded live ReferenceTrajectoryBank ({ref_bank.num_motions} clips, max_T={ref_bank.max_time_steps}) + 200 Hz substep hook.")
        except Exception as exc:
            print(f"[DynaMimic] Warning: Could not build live ReferenceTrajectoryBank ({exc}); falling back to static ref.")
    elif args.motion_dir:
        ref_bank = ReferenceTrajectoryBank.from_motion_dir(args.motion_dir, device=device)
        if ref_bank is not None:
            print(f"[DynaMimic] Loaded offline ReferenceTrajectoryBank ({ref_bank.num_motions} clips, max_T={ref_bank.max_time_steps}).")

    # Scale ring buffer capacity by num_envs (~524k transitions cap -> ~4 GB VRAM at 4096 envs, 384 steps at <=512 envs)
    buf_capacity = min(max(256, args.steps_per_iter * 16), max(64, int(524288 // max(1, args.num_envs))))
    buffer = TransitionBuffer(
        capacity=buf_capacity,
        num_envs=args.num_envs,
        obs_dim=REFINER_OBS_DIM,
        device=device,
    )
    ctx = PhysicsContext.from_box_spec(args.num_envs, box_spec, device)
    tracker_builder = (
        TrackerObsBuilder(
            num_envs=args.num_envs,
            device=device,
            noise_cfg=TrackerNoiseCfg.train(),
            sdk_to_sim_idx=sdk_to_sim_idx,
        )
        if args.stage == "tracker"
        else None
    )

    off_motion_ids = torch.zeros(args.num_envs, dtype=torch.long, device=device)
    off_time_steps = torch.zeros(args.num_envs, dtype=torch.long, device=device)

    # Initial reset
    if env is not None:
        obs_dict, _ = env.reset()
        cur_state = extract_coupled_state_from_env(env.unwrapped, sim_to_sdk_idx=sim_to_sdk_idx)
        cur_priv_obs = obs_dict["critic"].to(device) if isinstance(obs_dict, dict) and "critic" in obs_dict else obs_dict["policy"].to(device)
        cur_actor_obs = obs_dict["policy"].to(device) if isinstance(obs_dict, dict) else obs_dict.to(device)
    else:
        cur_state = _make_initial_states(args.num_envs, box_spec, device)
        last_act = torch.zeros(args.num_envs, NUM_JOINTS, device=device)
        if ref_bank is not None:
            off_motion_ids = torch.arange(args.num_envs, dtype=torch.long, device=device) % ref_bank.num_motions
            off_time_steps = torch.zeros(args.num_envs, dtype=torch.long, device=device)
            init_ref = ref_bank.get_future_ref(off_motion_ids, off_time_steps)
            cur_state[:, 7:36] = init_ref.joint_pos[:, 0]
            cur_state[:, 71:74] = init_ref.obj_pos_w[:, 0]
            cur_state[:, 74:78] = init_ref.obj_quat_w[:, 0]
            cur_priv_obs = trainer.obs_rebuilder.rebuild(cur_state, init_ref, last_act)
            cmd0 = ref_bank.get_tracker_command_sequence(off_motion_ids, off_time_steps, 1)[:, 0]
        else:
            dummy_ref = _build_dummy_future_ref(args.num_envs, device, box_spec)
            cur_priv_obs = trainer.obs_rebuilder.rebuild(cur_state, dummy_ref, last_act)
            cmd0 = torch.zeros(args.num_envs, GENERATOR_CMD_DIM, device=device)
        if tracker_builder is not None:
            cur_actor_obs = tracker_builder.reset_from_state(cur_state, cmd0, last_act, enable_noise=True)
        else:
            cur_actor_obs = cur_priv_obs

    t_start = time.monotonic()
    last_action = torch.zeros(args.num_envs, NUM_JOINTS, device=device)
    last_true_substeps = 0
    rollout_tracker = RolloutMetricsTracker(num_envs=args.num_envs, box_spec=box_spec, device=device)
    print(
        f"[DynaMimic:{args.stage}] [4/4] Training loop started "
        f"(iter {trainer.iteration}/{args.budget}, num_envs={args.num_envs}, "
        f"wm_batch={cfg.wm_batch_size}, bptt_batch={cfg.bptt_batch_size}, wm_warmup={cfg.wm_warmup_iters})...",
        flush=True,
    )
    try:
        while trainer.iteration < args.budget:
            iter_t0 = time.monotonic()
            rollout_tracker.begin_iteration()
            # 1. Collect real (or offline WM) control steps
            for _ in range(args.steps_per_iter):
                with torch.no_grad():
                    action, _, _ = trainer.policy.act_reparameterized(cur_actor_obs)
                clip_length = None
                cmd_metrics = None
                extras_log = None
                step_ref_obj_pos = None
                step_ref_obj_quat = None
                step_ref_joint_pos = None
                step_ref_joint_vel = None
                step_ref_anchor_pos = None
                if env is not None:
                    cmd_term = env.unwrapped.command_manager.get_term("motion")
                    step_motion_id = (
                        cmd_term.motion_id.detach().to(device).long()
                        if hasattr(cmd_term, "motion_id")
                        else torch.zeros(args.num_envs, dtype=torch.long, device=device)
                    )
                    step_time_step = (
                        cmd_term.time_steps.detach().to(device).long()
                        if hasattr(cmd_term, "time_steps")
                        else torch.zeros(args.num_envs, dtype=torch.long, device=device)
                    )
                    phase_id = (
                        cmd_term.phase_id.detach().to(device).long()
                        if hasattr(cmd_term, "phase_id")
                        else torch.zeros(args.num_envs, dtype=torch.long, device=device)
                    )
                    if hasattr(cmd_term, "motion") and hasattr(cmd_term.motion, "time_step_total_permotion"):
                        clip_length = cmd_term.motion.time_step_total_permotion[step_motion_id].detach().to(device).long()
                    elif ref_bank is not None:
                        clip_length = ref_bank.lengths[step_motion_id]
                    if contact_collector is not None:
                        contact_collector.begin_control_step()
                    obs_next_dict, rew, term, trunc, extras = env.step(action)
                    post_step_state = extract_coupled_state_from_env(env.unwrapped, sim_to_sdk_idx=sim_to_sdk_idx)
                    if contact_collector is not None:
                        forces, f_valid = contact_collector.finalize_control_step()
                        last_true_substeps = contact_collector.last_true_substep_count
                        next_state_buf = contact_collector.consume_pre_reset_state(post_step_state)
                    else:
                        forces, f_valid = None, None
                        next_state_buf = post_step_state
                    cmd_metrics = getattr(cmd_term, "metrics", None)
                    extras_log = extras.get("log") if isinstance(extras, dict) else None
                    if ref_bank is not None:
                        step_fref = ref_bank.get_future_ref(step_motion_id, step_time_step)
                        step_ref_obj_pos = step_fref.obj_pos_w[:, 0]
                        step_ref_obj_quat = step_fref.obj_quat_w[:, 0]
                        step_ref_joint_pos = step_fref.joint_pos[:, 0]
                        step_ref_joint_vel = step_fref.joint_vel[:, 0]
                        step_ref_anchor_pos = step_fref.anchor_pos_w[:, 0]
                    next_priv_obs = (
                        obs_next_dict["critic"].to(device)
                        if isinstance(obs_next_dict, dict) and "critic" in obs_next_dict
                        else obs_next_dict["policy"].to(device)
                    )
                    next_actor_obs = obs_next_dict["policy"].to(device) if isinstance(obs_next_dict, dict) else obs_next_dict.to(device)
                else:
                    step_motion_id = off_motion_ids.clone()
                    step_time_step = off_time_steps.clone()
                    with torch.no_grad():
                        wm_out = trainer.world_model.step_control(cur_state, action, ctx)
                        post_step_state = wm_out["next_state"]
                    next_state_buf = post_step_state
                    forces = wm_out["substep_forces"]
                    f_valid = torch.ones(args.num_envs, 4, 5, dtype=torch.bool, device=device)
                    if ref_bank is not None:
                        clip_length = ref_bank.lengths[step_motion_id].clamp(min=2)
                        phase_id = ref_bank.get_phase_sequence(step_motion_id, step_time_step, 1)[:, 0]
                        next_ts_raw = step_time_step + 1
                        trunc = next_ts_raw >= clip_length
                        step_fref = ref_bank.get_future_ref(step_motion_id, next_ts_raw.clamp(max=clip_length - 1))
                        step_ref_obj_pos = step_fref.obj_pos_w[:, 0]
                        step_ref_obj_quat = step_fref.obj_quat_w[:, 0]
                        step_ref_joint_pos = step_fref.joint_pos[:, 0]
                        step_ref_joint_vel = step_fref.joint_vel[:, 0]
                        step_ref_anchor_pos = step_fref.anchor_pos_w[:, 0]

                        ref_state_step = next_state_buf.detach().clone()
                        ref_state_step[:, 7:36] = step_ref_joint_pos
                        ref_state_step[:, 71:74] = step_ref_obj_pos
                        ref_state_step[:, 74:78] = step_ref_obj_quat
                        with torch.no_grad():
                            rew = compute_carrybox_phase_rewards(
                                state=next_state_buf,
                                ref_state=ref_state_step,
                                contact_forces=forces[:, -1],
                                phase_id=phase_id,
                                box_spec=box_spec,
                            )["total"]
                        obj_err = torch.norm(next_state_buf[:, 71:74] - step_ref_obj_pos, dim=-1)
                        term = (obj_err > 0.35) | (next_state_buf[:, 2] < 0.35)
                        done_off = term | trunc

                        off_time_steps = torch.where(done_off, torch.zeros_like(off_time_steps), next_ts_raw)
                        if bool(done_off.any().item()):
                            done_idx = torch.nonzero(done_off, as_tuple=False).reshape(-1)
                            off_motion_ids[done_idx] = (off_motion_ids[done_idx] + 1) % ref_bank.num_motions
                            rst_ref = ref_bank.get_future_ref(off_motion_ids[done_idx], off_time_steps[done_idx])
                            post_step_state = post_step_state.clone()
                            post_step_state[done_idx] = _make_initial_states(done_idx.numel(), box_spec, device)
                            post_step_state[done_idx, 7:36] = rst_ref.joint_pos[:, 0]
                            post_step_state[done_idx, 71:74] = rst_ref.obj_pos_w[:, 0]
                            post_step_state[done_idx, 74:78] = rst_ref.obj_quat_w[:, 0]

                        step_ref = ref_bank.get_future_ref(off_motion_ids, off_time_steps)
                        next_priv_obs = trainer.obs_rebuilder.rebuild(post_step_state, step_ref, action)
                        cmd = ref_bank.get_tracker_command_sequence(off_motion_ids, off_time_steps, 1)[:, 0]
                    else:
                        dummy_ref = _build_dummy_future_ref(args.num_envs, device, box_spec)
                        step_ref_obj_pos = dummy_ref.obj_pos_w[:, 0]
                        step_ref_obj_quat = dummy_ref.obj_quat_w[:, 0]
                        step_ref_joint_pos = dummy_ref.joint_pos[:, 0]
                        step_ref_joint_vel = dummy_ref.joint_vel[:, 0]
                        step_ref_anchor_pos = dummy_ref.anchor_pos_w[:, 0]
                        next_priv_obs = trainer.obs_rebuilder.rebuild(post_step_state, dummy_ref, action)
                        cmd = torch.zeros(args.num_envs, GENERATOR_CMD_DIM, device=device)
                        phase_id = torch.full((args.num_envs,), 2, dtype=torch.long, device=device)
                        rew = torch.zeros(args.num_envs, device=device)
                        term = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
                        trunc = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
                    if tracker_builder is not None:
                        next_actor_obs = tracker_builder.step(post_step_state, cmd, action, enable_noise=True)
                    else:
                        next_actor_obs = next_priv_obs

                rollout_tracker.record_step(
                    state=next_state_buf,
                    action=action,
                    prev_action=last_action,
                    reward=rew,
                    terminated=term,
                    truncated=trunc,
                    phase_id=phase_id,
                    time_step=step_time_step,
                    clip_length=clip_length,
                    forces=forces,
                    ref_obj_pos=step_ref_obj_pos,
                    ref_obj_quat=step_ref_obj_quat,
                    ref_joint_pos=step_ref_joint_pos,
                    ref_joint_vel=step_ref_joint_vel,
                    ref_anchor_pos=step_ref_anchor_pos,
                    cmd_metrics=cmd_metrics,
                    extras_log=extras_log,
                )

                buffer.add_step(
                    state=cur_state,
                    action=action,
                    next_state=next_state_buf,
                    obs=cur_priv_obs,
                    next_obs=next_priv_obs,
                    reward=rew.to(device),
                    terminated=term.to(device),
                    truncated=trunc.to(device),
                    forces=forces,
                    force_valid=f_valid,
                    phase_id=phase_id,
                    motion_id=step_motion_id,
                    time_step=step_time_step,
                )
                cur_state = post_step_state
                cur_priv_obs = next_priv_obs
                cur_actor_obs = next_actor_obs
                last_action = action
                trainer.total_env_steps += args.num_envs

            # 2. World model fit
            wm_metrics = trainer.update_world_model(buffer)

            # 3. Critic TD update (time truncation bootstraps, true term does not)
            critic_metrics = trainer.update_critic(buffer)

            # 4. Frozen-WM short-horizon differentiable BPTT actor update (skipped during WM warmup to avoid model bias)
            bptt_metrics: dict[str, float] = {}
            in_wm_warmup = trainer.iteration < cfg.wm_warmup_iters
            if in_wm_warmup:
                bptt_metrics = {
                    "actor_loss": 0.0,
                    "imagined_return": 0.0,
                    "kl_loss": 0.0,
                    "kl_coef": float(cfg.current_kl_coef(trainer.iteration)),
                    "bptt_horizon": 0.0,
                    "Loss/wm_warmup_active": 1.0,
                }
            else:
                if trainer.iteration == cfg.wm_warmup_iters and cfg.wm_warmup_iters > 0:
                    print(
                        f"[DynaMimic:{args.stage}] WM warmup complete (iter={trainer.iteration}, wm_loss={wm_metrics.get('wm_total', 0.0):.4f}) -> enabling Actor BPTT!",
                        flush=True,
                    )
                sample_b = buffer.sample_transitions(min(cfg.bptt_batch_size, args.num_envs * 4), device=device)
                if sample_b is not None:
                    bsz = sample_b["state"].shape[0]
                    max_h = max(horizon_map.values())
                    b_mid = sample_b["motion_id"]
                    b_ts = sample_b["time_step"]

                    if ref_bank is not None:
                        ref_pos_seq, ref_quat_seq = ref_bank.get_obj_sequence(b_mid, b_ts, max_h)
                        bptt_phase_ids = ref_bank.get_phase_sequence(b_mid, b_ts, max_h)
                        ref_future_fn = lambda t: ref_bank.get_future_ref(b_mid, b_ts + t)
                    else:
                        ref_pos_seq = sample_b["state"][:, 71:74].unsqueeze(1).expand(bsz, max_h, 3).clone()
                        ref_quat_seq = sample_b["state"][:, 74:78].unsqueeze(1).expand(bsz, max_h, 4).clone()
                        bptt_phase_ids = sample_b["phase_id"]
                        dummy_f = _build_dummy_future_ref(bsz, device, box_spec)
                        ref_future_fn = lambda _t: dummy_f

                    t_builder_bptt = None
                    t_hist_bptt = None
                    cmd_seq = None
                    if args.stage == "tracker":
                        t_builder_bptt = TrackerObsBuilder(
                            num_envs=bsz,
                            device=device,
                            noise_cfg=TrackerNoiseCfg.clean(),
                            sdk_to_sim_idx=sdk_to_sim_idx,
                        )
                        if ref_bank is not None:
                            cmd_seq = ref_bank.get_tracker_command_sequence(b_mid, b_ts, max_h)
                        else:
                            cmd_seq = torch.zeros(bsz, max_h, GENERATOR_CMD_DIM, device=device)
                        t_builder_bptt.reset_from_state(sample_b["state"], cmd_seq[:, 0], sample_b["action"], enable_noise=False)
                        t_hist_bptt = t_builder_bptt.get_history_snapshot()

                    bptt_metrics = trainer.update_actor_bptt(
                        init_state=sample_b["state"],
                        phase_ids=bptt_phase_ids,
                        ref_obj_pos_seq=ref_pos_seq,
                        ref_obj_quat_seq=ref_quat_seq,
                        ref_future_fn=ref_future_fn,
                        last_action=sample_b["action"],
                        tracker_obs_builder=t_builder_bptt,
                        tracker_history=t_hist_bptt,
                        command_seq=cmd_seq,
                    )
                    bptt_metrics["Loss/wm_warmup_active"] = 0.0

            trainer.iteration += 1
            iter_dt = time.monotonic() - iter_t0
            trainer.wall_clock_s += iter_dt

            rollout_metrics = rollout_tracker.summarize()
            std_det = trainer.policy.std.detach()
            metrics = {
                **wm_metrics,
                **critic_metrics,
                **bptt_metrics,
                **rollout_metrics,
                "Policy/action_std_mean": float(std_det.mean().item()),
                "Policy/action_std_min": float(std_det.min().item()),
                "Policy/action_std_max": float(std_det.max().item()),
                "Perf/iter_time_s": float(iter_dt),
                "Perf/env_fps": float((args.steps_per_iter * args.num_envs) / max(iter_dt, 1e-6)),
            }
            if contact_collector is not None:
                metrics["true_substeps_captured"] = float(last_true_substeps)
            if args.diagnostic:
                metrics["policy_std_mean"] = float(std_det.mean().item())
            trainer.log_metrics(metrics)

            succ_pct = 100.0 * metrics.get("Task/success_rate", 0.0)
            obj_err_m = metrics.get("Tracking/obj_pos_err_m", float("nan"))
            j_err_rad = metrics.get("Tracking/joint_pos_err_rad", float("nan"))
            ep_ret = metrics.get("Episode/mean_return", float("nan"))
            if trainer.iteration % args.interval == 0 or trainer.iteration >= args.budget:
                paths = trainer.save_checkpoint()
                print(
                    f"[DynaMimic:{args.stage}] iter={trainer.iteration}/{args.budget} "
                    f"env_steps={trainer.total_env_steps} succ={succ_pct:.1f}% "
                    f"obj_err={obj_err_m:.3f}m j_err={j_err_rad:.3f}rad ep_ret={ep_ret:.2f} "
                    f"wm_loss={wm_metrics.get('wm_total', 0.0):.4f} ckpt={paths['play'].name}",
                    flush=True,
                )
            elif trainer.iteration == 1 or trainer.iteration % 10 == 0:
                print(
                    f"[DynaMimic:{args.stage}] iter={trainer.iteration}/{args.budget} "
                    f"env_steps={trainer.total_env_steps} succ={succ_pct:.1f}% "
                    f"obj_err={obj_err_m:.3f}m j_err={j_err_rad:.3f}rad ep_ret={ep_ret:.2f} "
                    f"wm={wm_metrics.get('wm_total', 0.0):.4f} "
                    f"critic={critic_metrics.get('critic_loss', 0.0):.4f} "
                    f"actor={bptt_metrics.get('actor_loss', 0.0):.4f}",
                    flush=True,
                )

        export_info = trainer.export_stage_artifacts(Path(args.log_dir) / "exported")
        (Path(args.log_dir) / "export_summary.json").write_text(
            json.dumps(export_info, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(
            f"[DynaMimic:{args.stage}] Finished {trainer.iteration} iters in "
            f"{time.monotonic() - t_start:.1f}s -> {args.log_dir}"
        )
    finally:
        if contact_collector is not None:
            contact_collector.detach()
        trainer.close()
        if env is not None:
            env.close()
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
