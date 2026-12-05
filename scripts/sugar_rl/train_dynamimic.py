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
from sugar_rl.dynamimic.runtime import (
    SubstepContactCollector,
    TransitionBuffer,
    extract_coupled_state_from_env,
)
from sugar_rl.dynamimic.tracker_obs import TrackerNoiseCfg, TrackerObsBuilder
from sugar_rl.dynamimic.training import (
    DynaMimicStageConfig,
    DynaMimicTrainer,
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
    if not os.environ.get("VK_DRIVER_FILES") and os.path.isfile("/etc/vulkan/icd.d/nvidia_icd.json"):
        os.environ["VK_DRIVER_FILES"] = "/etc/vulkan/icd.d/nvidia_icd.json"

    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True if args.headless else False, enable_cameras=False)
    app = launcher.app

    import gymnasium as gym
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
    # Scale PhysX rigid patch buffer to num_envs so T4 (16GB) / L4 (24GB) avoid unnecessary VRAM pre-allocation
    if hasattr(cfg, "sim") and hasattr(cfg.sim, "physx") and hasattr(cfg.sim.physx, "gpu_max_rigid_patch_count"):
        cfg.sim.physx.gpu_max_rigid_patch_count = max(2**15, min(10 * 2**15, int(args.num_envs) * 128))
    if args.motion_dir:
        cfg.commands.motion.motion_folder = args.motion_dir
    env = gym.make(task_id, cfg=cfg)
    return app, env


def main() -> None:
    args = _parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    box_spec = BoxSpec.load(args.box_spec) if args.box_spec else BoxSpec.default_carrybox()
    horizon_map = parse_horizon_by_phase(args.horizon_by_phase)

    actor_obs_dim = REFINER_OBS_DIM if args.stage == "refiner" else TRACKER_OBS_DIM
    cfg = DynaMimicStageConfig(
        stage=args.stage,
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=REFINER_OBS_DIM,
        wm_updates=args.wm_updates,
        horizon_by_phase=horizon_map,
        seed=args.seed,
        device=str(device),
    )

    wm: DynaMimicWorldModel | None = None
    if args.wm_init and not args.independent_wm:
        wm, _ = DynaMimicWorldModel.load_checkpoint(args.wm_init, device=device)
        print(f"[DynaMimic] Loaded pretrained WM from {args.wm_init}")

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
    if not args.offline_sim:
        app, env = _create_isaaclab_env(args)
        contact_collector = SubstepContactCollector(env.unwrapped)

    buffer = TransitionBuffer(
        capacity=max(256, args.steps_per_iter * 16),
        num_envs=args.num_envs,
        obs_dim=REFINER_OBS_DIM,
        device=device,
    )
    ctx = PhysicsContext.from_box_spec(args.num_envs, box_spec, device)
    tracker_builder = (
        TrackerObsBuilder(num_envs=args.num_envs, device=device, noise_cfg=TrackerNoiseCfg.train())
        if args.stage == "tracker"
        else None
    )

    # Initial reset
    if env is not None:
        obs_dict, _ = env.reset()
        cur_state = extract_coupled_state_from_env(env.unwrapped)
        cur_priv_obs = obs_dict["critic"].to(device) if isinstance(obs_dict, dict) and "critic" in obs_dict else obs_dict["policy"].to(device)
        cur_actor_obs = obs_dict["policy"].to(device) if isinstance(obs_dict, dict) else obs_dict.to(device)
    else:
        cur_state = _make_initial_states(args.num_envs, box_spec, device)
        last_act = torch.zeros(args.num_envs, NUM_JOINTS, device=device)
        dummy_ref = _build_dummy_future_ref(args.num_envs, device, box_spec)
        cur_priv_obs = trainer.obs_rebuilder.rebuild(cur_state, dummy_ref, last_act)
        if tracker_builder is not None:
            cmd0 = torch.zeros(args.num_envs, GENERATOR_CMD_DIM, device=device)
            cur_actor_obs = tracker_builder.reset_from_state(cur_state, cmd0, last_act, enable_noise=True)
        else:
            cur_actor_obs = cur_priv_obs

    t_start = time.monotonic()
    last_action = torch.zeros(args.num_envs, NUM_JOINTS, device=device)
    try:
        while trainer.iteration < args.budget:
            iter_t0 = time.monotonic()
            # 1. Collect real (or offline WM) control steps
            for _ in range(args.steps_per_iter):
                with torch.no_grad():
                    action, _, _ = trainer.policy.act_reparameterized(cur_actor_obs)
                if env is not None:
                    obs_next_dict, rew, term, trunc, extras = env.step(action)
                    next_state = extract_coupled_state_from_env(env.unwrapped)
                    next_priv_obs = (
                        obs_next_dict["critic"].to(device)
                        if isinstance(obs_next_dict, dict) and "critic" in obs_next_dict
                        else obs_next_dict["policy"].to(device)
                    )
                    next_actor_obs = obs_next_dict["policy"].to(device) if isinstance(obs_next_dict, dict) else obs_next_dict.to(device)
                    forces, f_valid = contact_collector.finalize_control_step() if contact_collector is not None else (None, None)
                    cmd_term = env.unwrapped.command_manager.get_term("motion")
                    phase_id = cmd_term.phase_id.to(device) if hasattr(cmd_term, "phase_id") else torch.zeros(args.num_envs, dtype=torch.long, device=device)
                else:
                    with torch.no_grad():
                        wm_out = trainer.world_model.step_control(cur_state, action, ctx)
                        next_state = wm_out["next_state"]
                    dummy_ref = _build_dummy_future_ref(args.num_envs, device, box_spec)
                    next_priv_obs = trainer.obs_rebuilder.rebuild(next_state, dummy_ref, action)
                    if tracker_builder is not None:
                        cmd = torch.zeros(args.num_envs, GENERATOR_CMD_DIM, device=device)
                        next_actor_obs = tracker_builder.step(next_state, cmd, action, enable_noise=True)
                    else:
                        next_actor_obs = next_priv_obs
                    rew = torch.zeros(args.num_envs, device=device)
                    term = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
                    trunc = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
                    forces = wm_out["substep_forces"]
                    f_valid = torch.ones(args.num_envs, 4, 5, dtype=torch.bool, device=device)
                    phase_id = torch.full((args.num_envs,), 2, dtype=torch.long, device=device)

                buffer.add_step(
                    state=cur_state,
                    action=action,
                    next_state=next_state,
                    obs=cur_priv_obs,
                    next_obs=next_priv_obs,
                    reward=rew.to(device),
                    terminated=term.to(device),
                    truncated=trunc.to(device),
                    forces=forces,
                    force_valid=f_valid,
                    phase_id=phase_id,
                )
                cur_state = next_state
                cur_priv_obs = next_priv_obs
                cur_actor_obs = next_actor_obs
                last_action = action
                trainer.total_env_steps += args.num_envs

            # 2. World model fit
            wm_metrics = trainer.update_world_model(buffer)

            # 3. Critic TD update (time truncation bootstraps, true term does not)
            critic_metrics = trainer.update_critic(buffer)

            # 4. Frozen-WM short-horizon differentiable BPTT actor update
            sample_b = buffer.sample_transitions(min(cfg.bptt_batch_size, args.num_envs * 4), device=device)
            bptt_metrics: dict[str, float] = {}
            if sample_b is not None:
                bsz = sample_b["state"].shape[0]
                max_h = max(horizon_map.values())
                ref_pos_seq = sample_b["state"][:, 71:74].unsqueeze(1).expand(bsz, max_h, 3).clone()
                ref_quat_seq = sample_b["state"][:, 74:78].unsqueeze(1).expand(bsz, max_h, 4).clone()
                dummy_f = _build_dummy_future_ref(bsz, device, box_spec)
                t_builder_bptt = None
                t_hist_bptt = None
                cmd_seq = None
                if args.stage == "tracker":
                    t_builder_bptt = TrackerObsBuilder(num_envs=bsz, device=device, noise_cfg=TrackerNoiseCfg.clean())
                    cmd_seq = torch.zeros(bsz, max_h, GENERATOR_CMD_DIM, device=device)
                    t_builder_bptt.reset_from_state(sample_b["state"], cmd_seq[:, 0], sample_b["action"], enable_noise=False)
                    t_hist_bptt = t_builder_bptt.get_history_snapshot()

                bptt_metrics = trainer.update_actor_bptt(
                    init_state=sample_b["state"],
                    phase_ids=sample_b["phase_id"],
                    ref_obj_pos_seq=ref_pos_seq,
                    ref_obj_quat_seq=ref_quat_seq,
                    ref_future_fn=lambda _t: dummy_f,
                    last_action=sample_b["action"],
                    tracker_obs_builder=t_builder_bptt,
                    tracker_history=t_hist_bptt,
                    command_seq=cmd_seq,
                )

            trainer.iteration += 1
            trainer.wall_clock_s += time.monotonic() - iter_t0

            metrics = {**wm_metrics, **critic_metrics, **bptt_metrics}
            if args.diagnostic:
                metrics["policy_std_mean"] = float(trainer.policy.std.detach().mean().item())
            trainer.log_metrics(metrics)

            if trainer.iteration % args.interval == 0 or trainer.iteration >= args.budget:
                paths = trainer.save_checkpoint()
                print(
                    f"[DynaMimic:{args.stage}] iter={trainer.iteration}/{args.budget} "
                    f"env_steps={trainer.total_env_steps} wm_loss={wm_metrics.get('wm_total', 0.0):.4f} "
                    f"ckpt={paths['play'].name}"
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
        trainer.close()
        if env is not None:
            env.close()
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
