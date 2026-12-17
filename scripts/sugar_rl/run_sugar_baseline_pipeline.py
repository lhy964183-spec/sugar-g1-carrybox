#!/usr/bin/env python3
"""Paired SUGAR 5-step pipeline for CarryBoxUnified (supports PartyMimic & PPO/BCPPO).

1. ``refiner``         : Stage 1 Refiner (``Sugar-G129dof-CarryBoxUnified-Refiner``, default 1000 iters)
2. ``refiner_rollout`` : ``play.py`` (``Refiner-Rollout``) + ``process_refiner_rollout.py`` -> ``rl_dataset``
3. ``tracker``         : Stage 2 Tracker (``Sugar-G129dof-CarryBoxUnified-Tracker``, default 2000 iters)
4. ``tracker_rollout`` : ``play.py`` (``Tracker-Rollout``) + ``process_tracker_rollout.py`` -> ``il_dataset``
5. ``generator``       : Diffusion Stage 3 Generator (``scripts/sugar_il/train.py``) on ``il_dataset``

Supports ``--resume`` at every stage:
- RL stages auto-detect latest ``model_<N>.pt``, skip if already completed, and run only remaining iters.
- Rollout stages use atomic ``.play_complete`` / ``.rl_dataset_complete`` / ``.il_dataset_complete`` sentinels.
- Generator enables ``checkpoint.save_last_ckpt=True`` and ``training.resume=True`` on resume.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


_MODEL_CKPT_RE = re.compile(r"^model_(\d+)\.pt$")
_KIT_ARGS = "--kit_args=--/rtx/verifyDriverVersion/enabled=false"


def _run_cmd(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> float:
    t0 = time.monotonic()
    print(f"[Pipeline] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)
    return time.monotonic() - t0


def _wrap_torchrun(cmd: list[str], *, py: str, num_gpus: int, master_port: int) -> list[str]:
    if num_gpus <= 1:
        return cmd
    if not cmd or cmd[0] != py:
        raise ValueError(f"Expected python executable prefix {py!r}, got {cmd[:2]!r}")
    out = [
        py,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc_per_node={num_gpus}",
    ]
    if master_port > 0:
        out.append(f"--master_port={master_port}")
    out.extend(cmd[1:])
    return out


def _find_latest_model_ckpt(log_dir: Path) -> tuple[Path | None, int]:
    """Return ``(latest_ckpt_path, iter_num)`` for ``model_<N>.pt`` inside ``log_dir``."""
    if not log_dir.is_dir():
        return None, -1
    best_path: Path | None = None
    best_iter = -1
    for p in log_dir.iterdir():
        if not p.is_file():
            continue
        m = _MODEL_CKPT_RE.match(p.name)
        if m:
            it = int(m.group(1))
            if it > best_iter:
                best_iter = it
                best_path = p
    return best_path, best_iter


def compute_same_quality_comparison(dynamimic_metrics: dict[str, Any], baseline_metrics: dict[str, Any]) -> dict[str, Any]:
    dm_wall = max(1e-6, float(dynamimic_metrics.get("total_wall_clock_s", 0.0)))
    bs_wall = float(baseline_metrics.get("total_wall_clock_s", 0.0))
    return {
        "dynamimic_wall_clock_s": dm_wall,
        "baseline_wall_clock_s": bs_wall,
        "wall_clock_speedup": round(bs_wall / dm_wall, 4) if bs_wall > 0 else None,
    }


def _build_rl_stage_cmd(
    *,
    py: str,
    repo_root: Path,
    task: str,
    num_envs: int,
    target_iterations: int,
    save_interval: int | None,
    seed: int,
    log_dir: Path,
    motion_dir: Path,
    resume: bool,
    distributed: bool = False,
    extra_args: list[str] | None = None,
) -> tuple[list[str] | None, dict[str, Any]]:
    """Build RSL-RL ``train.py`` command with optional resume & remaining-iter calculation."""
    latest_ckpt, latest_iter = _find_latest_model_ckpt(log_dir) if resume else (None, -1)
    if resume and latest_ckpt is not None and latest_iter >= max(0, target_iterations - 1):
        return None, {
            "skipped": True,
            "reason": "already_completed",
            "checkpoint": str(latest_ckpt),
            "iteration": latest_iter,
            "algo": "ppo",
        }

    run_iters = target_iterations
    resume_args: list[str] = []
    meta: dict[str, Any] = {
        "resumed_from": None,
        "start_iteration": 0,
        "target_iterations": target_iterations,
        "algo": "ppo",
    }
    if resume and latest_ckpt is not None and latest_iter > 0:
        run_iters = max(1, target_iterations - latest_iter)
        resume_args = ["--resume", "--checkpoint", str(latest_ckpt)]
        meta["resumed_from"] = str(latest_ckpt)
        meta["start_iteration"] = latest_iter

    cmd = [
        py,
        str(repo_root / "scripts/sugar_rl/train.py"),
        "--task",
        task,
        "--num_envs",
        str(num_envs),
        "--max_iterations",
        str(run_iters),
        "--seed",
        str(seed),
        "--log_dir",
        str(log_dir),
        "--motion_folder",
        str(motion_dir),
        "--headless",
        _KIT_ARGS,
    ]
    if distributed:
        cmd.append("--distributed")
    if save_interval is not None and save_interval > 0:
        cmd.extend(["--save_interval", str(save_interval)])
    if extra_args:
        cmd.extend(extra_args)
    if resume_args:
        cmd.extend(resume_args)
    return cmd, meta


def _build_partymimic_stage_cmd(
    *,
    py: str,
    repo_root: Path,
    task: str,
    num_envs: int,
    target_iterations: int,
    save_interval: int | None,
    seed: int,
    log_dir: Path,
    motion_dir: Path,
    resume: bool,
    horizon: int = 32,
    use_pipeline: bool = False,
    freeze_wm_norm_iters: int | None = None,
    residual_rate_weight: float | None = None,
    residual_jerk_weight: float | None = None,
    extra_args: list[str] | None = None,
) -> tuple[list[str] | None, dict[str, Any]]:
    """Build SuperMimic/PartyMimic ``scripts/supermimic/train.py`` command."""
    latest_ckpt, latest_iter = _find_latest_model_ckpt(log_dir) if resume else (None, -1)
    if resume and latest_ckpt is not None and latest_iter >= max(0, target_iterations - 1):
        return None, {
            "skipped": True,
            "reason": "already_completed",
            "checkpoint": str(latest_ckpt),
            "iteration": latest_iter,
            "algo": "partymimic",
        }

    meta: dict[str, Any] = {
        "resumed_from": str(latest_ckpt) if (resume and latest_ckpt is not None) else None,
        "start_iteration": latest_iter if (resume and latest_ckpt is not None) else 0,
        "target_iterations": target_iterations,
        "algo": "partymimic",
    }
    cmd = [
        py,
        str(repo_root / "scripts/supermimic/train.py"),
        "--task",
        task,
        "--num_envs",
        str(num_envs),
        "--max_iterations",
        str(target_iterations),
        "--seed",
        str(seed),
        "--log_dir",
        str(log_dir),
        "--motion_folder",
        str(motion_dir),
        "--horizon",
        str(horizon),
        "--headless",
        _KIT_ARGS,
    ]
    if save_interval is not None and save_interval > 0:
        cmd.extend(["--save_interval", str(save_interval)])
    if freeze_wm_norm_iters is not None:
        cmd.extend(["--freeze_wm_norm_iters", str(freeze_wm_norm_iters)])
    if residual_rate_weight is not None:
        cmd.extend(["--residual_rate_weight", str(residual_rate_weight)])
    if residual_jerk_weight is not None:
        cmd.extend(["--residual_jerk_weight", str(residual_jerk_weight)])
    if resume:
        cmd.append("--auto_resume")
    if use_pipeline:
        cmd.append("--pipeline")
    if extra_args:
        cmd.extend(extra_args)
    return cmd, meta


def _expand_stages(requested: list[str], *, use_refiner_rollout: bool) -> list[str]:
    """Auto-insert ``refiner_rollout`` before ``tracker`` and ``tracker_rollout`` before ``generator``."""
    expanded: list[str] = []
    for st in requested:
        if st == "tracker" and use_refiner_rollout and "refiner_rollout" not in expanded:
            expanded.append("refiner_rollout")
        if st == "generator" and "tracker_rollout" not in expanded:
            expanded.append("tracker_rollout")
        if st not in expanded:
            expanded.append(st)
    return expanded


def _has_rl_dataset(rl_dataset_dir: Path) -> bool:
    return rl_dataset_dir.is_dir() and any(rl_dataset_dir.glob("data_*"))


def _has_il_dataset(il_dataset_dir: Path) -> bool:
    return il_dataset_dir.is_dir() and (
        (il_dataset_dir / ".zgroup").is_file() or (il_dataset_dir / "meta" / "episode_ends").exists()
    )


def _default_dataset_dir(repo_root: Path) -> str:
    if (repo_root / "data" / "CarryBoxUnified_v6").is_dir():
        return "data/CarryBoxUnified_v6"
    return "data/CarryBoxUnified"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run full 5-step SUGAR CarryBoxUnified pipeline (PartyMimic / PPO).")
    parser.add_argument("--dataset-dir", type=str, default=_default_dataset_dir(repo_root))
    parser.add_argument("--work-dir", type=str, required=True)
    parser.add_argument("--num_envs", "--num-envs", dest="num_envs", type=int, default=4096)
    parser.add_argument("--rollout-envs", type=int, default=1000, help="Parallel envs for Refiner/Tracker rollout play (default 1000).")
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument(
        "--refiner-max-iterations",
        type=int,
        default=0,
        help="Stage 1 Refiner iteration override (0 = 1000 for partymimic, else --max-iterations).",
    )
    parser.add_argument(
        "--tracker-max-iterations",
        type=int,
        default=2000,
        help="Stage 2 Tracker iteration budget (default: 2000; pass 0 to inherit --max-iterations).",
    )
    parser.add_argument(
        "--bc-warmup-iters",
        type=int,
        default=400,
        help="PartyMimic Tracker full-weight Teacher BC warmup iterations before annealing (default: 400).",
    )
    parser.add_argument(
        "--bc-anneal-iters",
        type=int,
        default=1100,
        help="PartyMimic Tracker iteration where Teacher BC reaches --bc-min-coef (default: 1100).",
    )
    parser.add_argument(
        "--freeze-wm-norm-iters",
        type=int,
        default=None,
        help="Override PartyMimic WM normalizer freeze iteration (default: 450 for Refiner, bc_anneal_iters for Tracker).",
    )
    parser.add_argument("--residual-rate-weight", type=float, default=None, help="Optional PartyMimic 1st-order rate weight.")
    parser.add_argument("--residual-jerk-weight", type=float, default=None, help="Optional PartyMimic 2nd-order jerk weight.")
    parser.add_argument("--save-interval", "--interval", dest="save_interval", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--generator-save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="Number of GPUs for training stages (1=single-GPU, >=2=async PartyMimic pipeline or DDP).",
    )
    parser.add_argument("--gpu-ids", type=str, default=None, help="Comma-separated GPU IDs (e.g. '0,1').")
    parser.add_argument("--master-port", type=int, default=29624, help="torch.distributed.run master port (0=auto).")
    parser.add_argument(
        "--rl-algo",
        choices=["partymimic", "ppo"],
        default="partymimic",
        help="RL optimizer for Stage 1 Refiner & Stage 2 Tracker (default: partymimic).",
    )
    parser.add_argument(
        "--refiner-algo",
        choices=["auto", "partymimic", "ppo"],
        default="auto",
        help="Override Stage 1 Refiner algorithm ('auto' inherits --rl-algo).",
    )
    parser.add_argument(
        "--tracker-algo",
        choices=["auto", "partymimic", "ppo"],
        default="auto",
        help="Override Stage 2 Tracker algorithm ('auto' inherits --rl-algo).",
    )
    parser.add_argument("--partymimic-horizon", type=int, default=32, help="PartyMimic WM BPTT horizon H.")
    parser.add_argument(
        "--partymimic-pipeline",
        action="store_true",
        help="Enable 2-GPU async Actor/WM (cuda:0) || BPTT/Critic (cuda:1) pipeline (auto on --num-gpus >= 2).",
    )
    parser.add_argument(
        "--perturbed-rollout-passes",
        type=int,
        default=0,
        help="Optional extra contact-only held-box micro-perturbed Tracker Rollout passes (default: 0).",
    )
    parser.add_argument(
        "--generator-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable EMA weights for Stage 3 Generator training (default: True).",
    )
    parser.add_argument(
        "--generator-subdir",
        type=str,
        default="stage3_generator",
        help="Subdirectory under work-dir for Stage 3 Generator outputs.",
    )
    parser.add_argument("--stages", type=str, default="refiner,tracker,generator")
    parser.add_argument("--resume", action="store_true", help="Resume unfinished stages and skip completed ones.")
    parser.add_argument(
        "--no-refiner-rollout",
        action="store_true",
        help="Ablation: skip Refiner Rollout and feed raw dataset directly to Tracker.",
    )
    parser.add_argument("--compare-with", type=str, default=None, help="Optional metrics JSON path for wall-clock comparison.")
    parser.add_argument("--dry-run", action="store_true", help="Write command plan without launching IsaacLab.")
    args = parser.parse_args()

    num_gpus = max(1, int(args.num_gpus))
    master_port = int(args.master_port)
    train_env = os.environ.copy()
    rollout_env = os.environ.copy()
    if args.gpu_ids is not None:
        gpu_id_list = [g.strip() for g in args.gpu_ids.split(",") if g.strip()]
        if len(gpu_id_list) < num_gpus:
            raise ValueError(f"--gpu-ids={args.gpu_ids!r} provides fewer GPUs than --num-gpus={num_gpus}")
        train_env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_id_list[:num_gpus])
        rollout_env["CUDA_VISIBLE_DEVICES"] = gpu_id_list[0]
    if num_gpus > 1:
        train_env.setdefault("NCCL_P2P_DISABLE", "1")
        train_env.setdefault("NCCL_IB_DISABLE", "1")

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(args.dataset_dir).resolve()
    requested = [s.strip() for s in args.stages.split(",") if s.strip()]
    stages_plan = _expand_stages(requested, use_refiner_rollout=not args.no_refiner_rollout)
    py = sys.executable

    motion_dir = (dataset_dir / "train") if (dataset_dir / "train").is_dir() else dataset_dir
    rollout_envs = min(max(1, int(args.rollout_envs)), max(64, int(args.num_envs)))

    refiner_log_dir = work_dir / "stage1_refiner"
    tracker_log_dir = work_dir / "stage2_tracker"
    generator_log_dir = work_dir / str(args.generator_subdir)
    perturbed_passes = max(0, int(args.perturbed_rollout_passes))
    il_dataset_rebuilt = False

    refiner_rollout_dir = work_dir / "rollout_datasets" / "refiner"
    refiner_raw_dir = refiner_rollout_dir / "raw_npz"
    refiner_rl_dataset_dir = refiner_rollout_dir / "rl_dataset"

    tracker_rollout_dir = work_dir / "rollout_datasets" / "tracker"
    tracker_raw_dir = tracker_rollout_dir / "raw_npz"
    tracker_il_dataset_dir = tracker_rollout_dir / "il_dataset"

    refiner_algo = args.rl_algo if args.refiner_algo == "auto" else args.refiner_algo
    tracker_algo = args.rl_algo if args.tracker_algo == "auto" else args.tracker_algo
    if int(args.refiner_max_iterations) > 0:
        refiner_iters = int(args.refiner_max_iterations)
    elif refiner_algo == "partymimic":
        refiner_iters = 1000 if int(args.max_iterations) == 1000 else int(args.max_iterations)
    else:
        refiner_iters = int(args.max_iterations)
    tracker_iters = int(args.tracker_max_iterations) if int(args.tracker_max_iterations) > 0 else int(args.max_iterations)
    use_pm_pipeline = bool(args.partymimic_pipeline or num_gpus >= 2)

    metrics: dict[str, Any] = {
        "pipeline": "sugar_carrybox_unified_v6",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "algo": {"refiner": refiner_algo, "tracker": tracker_algo},
        "schedules": {
            "refiner_iters": refiner_iters,
            "tracker_iters": tracker_iters,
            "bc_warmup_iters": int(args.bc_warmup_iters),
            "bc_anneal_iters": int(args.bc_anneal_iters),
        },
        "args": vars(args),
        "stages_plan": stages_plan,
        "stages": {},
    }

    for st in stages_plan:
        if st == "refiner":
            if refiner_algo == "partymimic":
                cmd, meta = _build_partymimic_stage_cmd(
                    py=py,
                    repo_root=repo_root,
                    task="Sugar-G129dof-CarryBoxUnified-Refiner",
                    num_envs=args.num_envs,
                    target_iterations=refiner_iters,
                    save_interval=args.save_interval,
                    seed=args.seed,
                    log_dir=refiner_log_dir,
                    motion_dir=motion_dir,
                    resume=args.resume,
                    horizon=args.partymimic_horizon,
                    use_pipeline=use_pm_pipeline,
                    freeze_wm_norm_iters=args.freeze_wm_norm_iters,
                    residual_rate_weight=args.residual_rate_weight,
                    residual_jerk_weight=args.residual_jerk_weight,
                )
            else:
                cmd, meta = _build_rl_stage_cmd(
                    py=py,
                    repo_root=repo_root,
                    task="Sugar-G129dof-CarryBoxUnified-Refiner",
                    num_envs=args.num_envs,
                    target_iterations=refiner_iters,
                    save_interval=args.save_interval,
                    seed=args.seed,
                    log_dir=refiner_log_dir,
                    motion_dir=motion_dir,
                    resume=args.resume,
                    distributed=(num_gpus > 1),
                )
                if cmd is not None:
                    cmd = _wrap_torchrun(cmd, py=py, num_gpus=num_gpus, master_port=master_port)

            if cmd is None:
                print(
                    f"[Pipeline] Stage 1 refiner already completed at iter {meta['iteration']} "
                    f"({meta['checkpoint']}); skipping.",
                    flush=True,
                )
                metrics["stages"][st] = {"wall_clock_s": 0.0, **meta}
            elif args.dry_run:
                metrics["stages"][st] = {"wall_clock_s": 0.0, "command": cmd, "dry_run": True, **meta}
            else:
                if meta.get("resumed_from"):
                    print(
                        f"[Pipeline] Resuming Stage 1 refiner from {meta['resumed_from']} "
                        f"(iter {meta['start_iteration']} -> {refiner_iters})",
                        flush=True,
                    )
                dt_s = _run_cmd(cmd, repo_root, env=train_env)
                final_ckpt, final_iter = _find_latest_model_ckpt(refiner_log_dir)
                metrics["stages"][st] = {
                    "wall_clock_s": round(dt_s, 2),
                    "command": cmd,
                    "final_checkpoint": str(final_ckpt) if final_ckpt else None,
                    "final_iteration": final_iter,
                    **meta,
                }

        elif st == "refiner_rollout":
            play_done = refiner_rollout_dir / ".play_complete"
            ds_done = refiner_rollout_dir / ".rl_dataset_complete"
            if args.resume and ds_done.is_file() and _has_rl_dataset(refiner_rl_dataset_dir):
                print(
                    f"[Pipeline] Stage 1.5 refiner_rollout already completed ({refiner_rl_dataset_dir}); skipping.",
                    flush=True,
                )
                metrics["stages"][st] = {
                    "wall_clock_s": 0.0,
                    "skipped": True,
                    "reason": "already_completed",
                    "rl_dataset_dir": str(refiner_rl_dataset_dir),
                }
                continue

            refiner_ckpt, _ = _find_latest_model_ckpt(refiner_log_dir)
            if refiner_ckpt is None:
                if args.dry_run:
                    refiner_ckpt = refiner_log_dir / f"model_{max(0, refiner_iters - 1)}.pt"
                else:
                    raise FileNotFoundError(
                        f"No Stage 1 Refiner checkpoint (model_*.pt) found in {refiner_log_dir} for Refiner Rollout."
                    )

            ref_play_script = "scripts/supermimic/play.py" if refiner_algo == "partymimic" else "scripts/sugar_rl/play.py"
            play_cmd = [
                py,
                str(repo_root / ref_play_script),
                "--task",
                "Sugar-G129dof-CarryBoxUnified-Refiner-Rollout",
                "--num_envs",
                str(rollout_envs),
                "--checkpoint",
                str(refiner_ckpt),
                "--rollout_dir",
                str(refiner_raw_dir),
                "--motion_folder",
                str(motion_dir),
                "--headless",
                _KIT_ARGS,
            ]
            proc_cmd = [
                py,
                str(repo_root / "scripts/sugar_rl/process_refiner_rollout.py"),
                "--data_dir",
                str(refiner_rollout_dir),
                "--task_name",
                "CarryBoxUnified",
            ]
            if args.dry_run:
                metrics["stages"][st] = {
                    "wall_clock_s": 0.0,
                    "commands": [play_cmd, proc_cmd],
                    "rl_dataset_dir": str(refiner_rl_dataset_dir),
                    "dry_run": True,
                }
            else:
                refiner_rollout_dir.mkdir(parents=True, exist_ok=True)
                dt_play = 0.0
                if args.resume and play_done.is_file() and (refiner_raw_dir / "trajectory_complete").is_dir():
                    print(f"[Pipeline] Reusing completed refiner raw rollout in {refiner_raw_dir}", flush=True)
                else:
                    if refiner_raw_dir.exists():
                        shutil.rmtree(refiner_raw_dir)
                    if play_done.exists():
                        play_done.unlink()
                    dt_play = _run_cmd(play_cmd, repo_root, env=rollout_env)
                    play_done.write_text(f"checkpoint={refiner_ckpt}\n", encoding="utf-8")

                if refiner_rl_dataset_dir.exists():
                    shutil.rmtree(refiner_rl_dataset_dir)
                if ds_done.exists():
                    ds_done.unlink()
                dt_proc = _run_cmd(proc_cmd, repo_root, env=rollout_env)
                ds_done.write_text(f"checkpoint={refiner_ckpt}\n", encoding="utf-8")
                metrics["stages"][st] = {
                    "wall_clock_s": round(dt_play + dt_proc, 2),
                    "commands": [play_cmd, proc_cmd],
                    "rl_dataset_dir": str(refiner_rl_dataset_dir),
                    "num_clips": len(list(refiner_rl_dataset_dir.glob("data_*"))),
                }

        elif st == "tracker":
            refiner_ckpt, _ = _find_latest_model_ckpt(refiner_log_dir)
            if refiner_ckpt is None:
                if args.dry_run:
                    refiner_ckpt = refiner_log_dir / f"model_{max(0, refiner_iters - 1)}.pt"
                else:
                    raise FileNotFoundError(
                        f"No Stage 1 Refiner checkpoint (model_*.pt) found in {refiner_log_dir}. "
                        "Run with --stages refiner,tracker (or complete Stage 1 first)."
                    )

            if args.no_refiner_rollout:
                tracker_motion_dir = motion_dir
            else:
                tracker_motion_dir = refiner_rl_dataset_dir
                if not args.dry_run and not _has_rl_dataset(tracker_motion_dir):
                    raise FileNotFoundError(
                        f"Refiner rollout RL dataset not found in {tracker_motion_dir}. "
                        "Run Stage 1.5 refiner_rollout first (or pass --no-refiner-rollout to ablate)."
                    )

            if tracker_algo == "partymimic":
                cmd, meta = _build_partymimic_stage_cmd(
                    py=py,
                    repo_root=repo_root,
                    task="Sugar-G129dof-CarryBoxUnified-Tracker",
                    num_envs=args.num_envs,
                    target_iterations=tracker_iters,
                    save_interval=args.save_interval,
                    seed=args.seed,
                    log_dir=tracker_log_dir,
                    motion_dir=tracker_motion_dir,
                    resume=args.resume,
                    horizon=args.partymimic_horizon,
                    use_pipeline=use_pm_pipeline,
                    freeze_wm_norm_iters=args.freeze_wm_norm_iters,
                    residual_rate_weight=args.residual_rate_weight,
                    residual_jerk_weight=args.residual_jerk_weight,
                    extra_args=[
                        "--teacher_motion_folder",
                        str(motion_dir),
                        "--teacher_ckpt",
                        str(refiner_ckpt),
                        "--bc_warmup_iters",
                        str(args.bc_warmup_iters),
                        "--bc_anneal_iters",
                        str(args.bc_anneal_iters),
                    ],
                )
            else:
                cmd, meta = _build_rl_stage_cmd(
                    py=py,
                    repo_root=repo_root,
                    task="Sugar-G129dof-CarryBoxUnified-Tracker",
                    num_envs=args.num_envs,
                    target_iterations=tracker_iters,
                    save_interval=args.save_interval,
                    seed=args.seed,
                    log_dir=tracker_log_dir,
                    motion_dir=tracker_motion_dir,
                    resume=args.resume,
                    distributed=(num_gpus > 1),
                    extra_args=[
                        "--teacher_motion_folder",
                        str(motion_dir),
                        "--teacher_ckpt",
                        str(refiner_ckpt),
                    ],
                )
                if cmd is not None:
                    cmd = _wrap_torchrun(cmd, py=py, num_gpus=num_gpus, master_port=master_port)

            if cmd is None:
                print(
                    f"[Pipeline] Stage 2 tracker already completed at iter {meta['iteration']} "
                    f"({meta['checkpoint']}); skipping.",
                    flush=True,
                )
                metrics["stages"][st] = {
                    "wall_clock_s": 0.0,
                    "teacher_ckpt": str(refiner_ckpt),
                    "motion_folder": str(tracker_motion_dir),
                    **meta,
                }
            elif args.dry_run:
                metrics["stages"][st] = {
                    "wall_clock_s": 0.0,
                    "command": cmd,
                    "dry_run": True,
                    "teacher_ckpt": str(refiner_ckpt),
                    "motion_folder": str(tracker_motion_dir),
                    **meta,
                }
            else:
                if meta.get("resumed_from"):
                    print(
                        f"[Pipeline] Resuming Stage 2 tracker from {meta['resumed_from']} "
                        f"(iter {meta['start_iteration']} -> {tracker_iters}, teacher={refiner_ckpt})",
                        flush=True,
                    )
                else:
                    print(
                        f"[Pipeline] Starting Stage 2 tracker (motion={tracker_motion_dir}, teacher={refiner_ckpt})",
                        flush=True,
                    )
                dt_s = _run_cmd(cmd, repo_root, env=train_env)
                final_ckpt, final_iter = _find_latest_model_ckpt(tracker_log_dir)
                metrics["stages"][st] = {
                    "wall_clock_s": round(dt_s, 2),
                    "command": cmd,
                    "teacher_ckpt": str(refiner_ckpt),
                    "motion_folder": str(tracker_motion_dir),
                    "final_checkpoint": str(final_ckpt) if final_ckpt else None,
                    "final_iteration": final_iter,
                    **meta,
                }

        elif st == "tracker_rollout":
            play_done = tracker_rollout_dir / ".play_complete"
            ds_done = tracker_rollout_dir / ".il_dataset_complete"
            expected_ds_tag = f"perturbed_passes={perturbed_passes}"
            ds_matches = ds_done.is_file() and (expected_ds_tag in ds_done.read_text(encoding="utf-8", errors="ignore"))
            if args.resume and ds_matches and _has_il_dataset(tracker_il_dataset_dir):
                print(
                    f"[Pipeline] Stage 2.5 tracker_rollout already completed ({tracker_il_dataset_dir}, "
                    f"{expected_ds_tag}); skipping.",
                    flush=True,
                )
                metrics["stages"][st] = {
                    "wall_clock_s": 0.0,
                    "skipped": True,
                    "reason": "already_completed",
                    "perturbed_rollout_passes": perturbed_passes,
                    "il_dataset_dir": str(tracker_il_dataset_dir),
                }
                continue

            tracker_ckpt, _ = _find_latest_model_ckpt(tracker_log_dir)
            refiner_ckpt, _ = _find_latest_model_ckpt(refiner_log_dir)

            if tracker_ckpt is None and _has_il_dataset(dataset_dir / "il_dataset_train") and not args.dry_run:
                print(
                    f"[Pipeline] Using prebuilt IL dataset at {dataset_dir / 'il_dataset_train'}; skipping tracker_rollout.",
                    flush=True,
                )
                metrics["stages"][st] = {
                    "wall_clock_s": 0.0,
                    "skipped": True,
                    "reason": "prebuilt_il_dataset",
                    "il_dataset_dir": str(dataset_dir / "il_dataset_train"),
                }
                continue

            if tracker_ckpt is None:
                if args.dry_run:
                    tracker_ckpt = tracker_log_dir / f"model_{max(0, tracker_iters - 1)}.pt"
                else:
                    raise FileNotFoundError(
                        f"No Stage 2 Tracker checkpoint (model_*.pt) found in {tracker_log_dir} for Tracker Rollout."
                    )
            if refiner_ckpt is None:
                if args.dry_run:
                    refiner_ckpt = refiner_log_dir / f"model_{max(0, refiner_iters - 1)}.pt"
                else:
                    raise FileNotFoundError(
                        f"No Stage 1 Refiner checkpoint (model_*.pt) found in {refiner_log_dir} for Tracker Rollout."
                    )

            tracker_motion_dir = (
                refiner_rl_dataset_dir
                if (not args.no_refiner_rollout and (args.dry_run or _has_rl_dataset(refiner_rl_dataset_dir)))
                else motion_dir
            )
            trk_play_script = "scripts/supermimic/play.py" if tracker_algo == "partymimic" else "scripts/sugar_rl/play.py"
            play_cmd = [
                py,
                str(repo_root / trk_play_script),
                "--task",
                "Sugar-G129dof-CarryBoxUnified-Tracker-Rollout",
                "--num_envs",
                str(rollout_envs),
                "--checkpoint",
                str(tracker_ckpt),
                "--rollout_dir",
                str(tracker_raw_dir),
                "--motion_folder",
                str(tracker_motion_dir),
                "--teacher_motion_folder",
                str(motion_dir),
                "--teacher_ckpt",
                str(refiner_ckpt),
                "--seed",
                str(args.seed),
                "--headless",
                _KIT_ARGS,
            ]
            perturbed_specs: list[tuple[Path, Path, list[str]]] = []
            for p_idx in range(1, perturbed_passes + 1):
                p_raw_dir = tracker_rollout_dir / f"raw_npz_perturbed_{p_idx}"
                p_done = tracker_rollout_dir / f".play_perturbed_{p_idx}_complete"
                p_cmd = [
                    py,
                    str(repo_root / trk_play_script),
                    "--task",
                    "Sugar-G129dof-CarryBoxUnified-Tracker-Rollout-Perturbed",
                    "--num_envs",
                    str(rollout_envs),
                    "--checkpoint",
                    str(tracker_ckpt),
                    "--rollout_dir",
                    str(p_raw_dir),
                    "--motion_folder",
                    str(tracker_motion_dir),
                    "--teacher_motion_folder",
                    str(motion_dir),
                    "--teacher_ckpt",
                    str(refiner_ckpt),
                    "--seed",
                    str(args.seed + 100 * p_idx),
                    "--headless",
                    _KIT_ARGS,
                ]
                perturbed_specs.append((p_raw_dir, p_done, p_cmd))

            proc_cmd = [
                py,
                str(repo_root / "scripts/sugar_rl/process_tracker_rollout.py"),
                "--data_dir",
                str(tracker_rollout_dir),
            ]
            for p_raw_dir, _, _ in perturbed_specs:
                proc_cmd.extend(["--extra_data_dir", str(p_raw_dir)])

            all_rollout_cmds = [play_cmd] + [c for _, _, c in perturbed_specs] + [proc_cmd]
            if args.dry_run:
                metrics["stages"][st] = {
                    "wall_clock_s": 0.0,
                    "commands": all_rollout_cmds,
                    "perturbed_rollout_passes": perturbed_passes,
                    "il_dataset_dir": str(tracker_il_dataset_dir),
                    "dry_run": True,
                }
            else:
                tracker_rollout_dir.mkdir(parents=True, exist_ok=True)
                dt_play = 0.0
                if args.resume and play_done.is_file() and (tracker_raw_dir / "trajectory_complete").is_dir():
                    print(f"[Pipeline] Reusing completed clean tracker raw rollout in {tracker_raw_dir}", flush=True)
                else:
                    if tracker_raw_dir.exists():
                        shutil.rmtree(tracker_raw_dir)
                    if play_done.exists():
                        play_done.unlink()
                    dt_play += _run_cmd(play_cmd, repo_root, env=rollout_env)
                    play_done.write_text(f"checkpoint={tracker_ckpt}\n", encoding="utf-8")

                for p_raw_dir, p_done, p_cmd in perturbed_specs:
                    if args.resume and p_done.is_file() and (p_raw_dir / "trajectory_complete").is_dir():
                        print(f"[Pipeline] Reusing completed perturbed tracker raw rollout in {p_raw_dir}", flush=True)
                    else:
                        if p_raw_dir.exists():
                            shutil.rmtree(p_raw_dir)
                        if p_done.exists():
                            p_done.unlink()
                        dt_play += _run_cmd(p_cmd, repo_root, env=rollout_env)
                        p_done.write_text(f"checkpoint={tracker_ckpt}\n", encoding="utf-8")

                if tracker_il_dataset_dir.exists():
                    shutil.rmtree(tracker_il_dataset_dir)
                if ds_done.exists():
                    ds_done.unlink()
                dt_proc = _run_cmd(proc_cmd, repo_root, env=rollout_env)
                ds_done.write_text(f"checkpoint={tracker_ckpt}\n{expected_ds_tag}\n", encoding="utf-8")
                il_dataset_rebuilt = True
                metrics["stages"][st] = {
                    "wall_clock_s": round(dt_play + dt_proc, 2),
                    "commands": all_rollout_cmds,
                    "perturbed_rollout_passes": perturbed_passes,
                    "il_dataset_dir": str(tracker_il_dataset_dir),
                }

        elif st == "generator":
            il_dataset_dir = tracker_il_dataset_dir
            if not _has_il_dataset(il_dataset_dir) and _has_il_dataset(dataset_dir / "il_dataset_train"):
                il_dataset_dir = dataset_dir / "il_dataset_train"

            epoch_dir = generator_log_dir / "epoch_checkpoints"
            done_ckpts = [
                epoch_dir / f"epoch={ep}.ckpt"
                for ep in (args.epochs, max(0, args.epochs - 1))
                if (epoch_dir / f"epoch={ep}.ckpt").is_file()
            ]
            if args.resume and done_ckpts and not il_dataset_rebuilt:
                print(
                    f"[Pipeline] Stage 3 generator already completed ({done_ckpts[0]}); skipping.",
                    flush=True,
                )
                metrics["stages"][st] = {
                    "wall_clock_s": 0.0,
                    "skipped": True,
                    "reason": "already_completed",
                    "checkpoint": str(done_ckpts[0]),
                }
                continue

            if not args.dry_run and not _has_il_dataset(il_dataset_dir):
                raise FileNotFoundError(
                    f"Stage 3 Generator IL dataset not found at {il_dataset_dir}. "
                    "Complete Stage 2 Tracker + tracker_rollout first."
                )

            if il_dataset_rebuilt and (generator_log_dir / "checkpoints" / "latest.ckpt").is_file():
                print(
                    f"[Pipeline] Note: il_dataset was just rebuilt; starting fresh or use --generator-subdir "
                    f"to avoid mixing old normalizer/EMA checkpoints in {generator_log_dir}.",
                    flush=True,
                )

            il_cmd = [
                py,
                str(repo_root / "scripts/sugar_il/train.py"),
                "--config-name",
                "train_generator_workspace.yaml",
                "task=CarryBoxUnified",
                "use_target=True",
                f"training.use_ema={'True' if args.generator_ema else 'False'}",
                f"dataset_path={il_dataset_dir}",
                f"num_epochs={args.epochs}",
                f"log_path={generator_log_dir}",
                "checkpoint.save_last_ckpt=True",
                f"training.checkpoint_every={int(args.generator_save_every)}",
                "training.gen_attn_map=False",
                f"training.sample_every={int(args.generator_save_every)}",
            ]
            if args.resume and not il_dataset_rebuilt:
                il_cmd.append("training.resume=True")
            cmd = _wrap_torchrun(il_cmd, py=py, num_gpus=num_gpus, master_port=master_port)

            if args.dry_run:
                metrics["stages"][st] = {"wall_clock_s": 0.0, "command": cmd, "dry_run": True}
            else:
                dt_s = _run_cmd(cmd, repo_root, env=train_env)
                metrics["stages"][st] = {"wall_clock_s": round(dt_s, 2), "command": cmd}
        else:
            raise ValueError(
                f"Unknown stage '{st}'. Expected one of: refiner, refiner_rollout, tracker, tracker_rollout, generator."
            )

    metrics["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    metrics["total_wall_clock_s"] = round(
        sum(float(v.get("wall_clock_s", 0.0)) for v in metrics["stages"].values()), 2
    )
    if args.compare_with and Path(args.compare_with).is_file():
        dm = json.loads(Path(args.compare_with).read_text(encoding="utf-8"))
        metrics["comparison"] = compute_same_quality_comparison(dm, metrics)

    out_path = work_dir / "baseline_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[Pipeline] Written -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
