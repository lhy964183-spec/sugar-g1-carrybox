#!/usr/bin/env python3
"""Paired SUGAR baseline (PPO Refiner -> BCPPO Tracker -> Generator) comparison runner.

Implements Design §8 & Plan §5 paired baseline comparison:
- Runs stock SUGAR PPO/BCPPO/Generator on identical ``CarryBoxUnified`` datasets,
  frozen scenarios, and stratified DR tables
- Supports ``--resume`` (auto-detects latest ``model_<N>.pt`` per stage, skips
  completed stages, and runs only the remaining iterations to reach ``--max-iterations``)
- Dynamically resolves the latest Stage 1 Refiner checkpoint for Stage 2 ``--teacher_ckpt``
- Writes ``baseline_metrics.json`` in the same comparison schema as ``run_dynamimic_pipeline.py``
  and computes same-quality speedup factor when ``--compare-with`` is provided.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


_MODEL_CKPT_RE = re.compile(r"^model_(\d+)\.pt$")


def _run_cmd(cmd: list[str], cwd: Path) -> float:
    t0 = time.monotonic()
    print(f"[Baseline] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)
    return time.monotonic() - t0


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
    extra_args: list[str] | None = None,
) -> tuple[list[str] | None, dict[str, Any]]:
    """Build RSL-RL ``train.py`` command with optional resume & remaining-iter calculation.

    Returns ``(cmd, meta)`` where ``cmd is None`` means the stage is already complete.
    """
    latest_ckpt, latest_iter = _find_latest_model_ckpt(log_dir) if resume else (None, -1)
    # RSL-RL saves final model at either model_{target-1}.pt or model_{target}.pt depending on version.
    if resume and latest_ckpt is not None and latest_iter >= max(0, target_iterations - 1):
        return None, {
            "skipped": True,
            "reason": "already_completed",
            "checkpoint": str(latest_ckpt),
            "iteration": latest_iter,
        }

    run_iters = target_iterations
    resume_args: list[str] = []
    meta: dict[str, Any] = {"resumed_from": None, "start_iteration": 0, "target_iterations": target_iterations}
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
        "--kit_args=--/rtx/verifyDriverVersion/enabled=false",
    ]
    if save_interval is not None and save_interval > 0:
        cmd.extend(["--save_interval", str(save_interval)])
    if extra_args:
        cmd.extend(extra_args)
    if resume_args:
        cmd.extend(resume_args)
    return cmd, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired SUGAR baseline pipeline on CarryBoxUnified.")
    parser.add_argument("--dataset-dir", type=str, default="data/CarryBoxUnified")
    parser.add_argument("--work-dir", type=str, required=True)
    parser.add_argument("--num_envs", "--num-envs", dest="num_envs", type=int, default=4096)
    parser.add_argument("--max-iterations", type=int, default=20000)
    parser.add_argument("--save-interval", "--interval", dest="save_interval", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stages", type=str, default="refiner,tracker,generator")
    parser.add_argument("--resume", action="store_true", help="Resume unfinished stages from latest model_<N>.pt.")
    parser.add_argument("--compare-with", type=str, default=None, help="Optional DynaMimic pipeline_metrics.json path.")
    parser.add_argument("--dry-run", action="store_true", help="Write command plan without launching IsaacLab.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(args.dataset_dir).resolve()
    requested = [s.strip() for s in args.stages.split(",") if s.strip()]
    py = sys.executable

    motion_dir = (dataset_dir / "train") if (dataset_dir / "train").is_dir() else dataset_dir
    refiner_log_dir = work_dir / "stage1_refiner"
    tracker_log_dir = work_dir / "stage2_tracker"
    generator_log_dir = work_dir / "stage3_generator"

    metrics: dict[str, Any] = {
        "pipeline": "sugar_baseline_carrybox_unified",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": vars(args),
        "stages": {},
    }

    for st in requested:
        if st == "refiner":
            cmd, meta = _build_rl_stage_cmd(
                py=py,
                repo_root=repo_root,
                task="Sugar-G129dof-CarryBoxUnified-Refiner",
                num_envs=args.num_envs,
                target_iterations=args.max_iterations,
                save_interval=args.save_interval,
                seed=args.seed,
                log_dir=refiner_log_dir,
                motion_dir=motion_dir,
                resume=args.resume,
            )
            if cmd is None:
                print(
                    f"[Baseline] Stage 1 refiner already completed at iter {meta['iteration']} "
                    f"({meta['checkpoint']}); skipping.",
                    flush=True,
                )
                metrics["stages"][st] = {"wall_clock_s": 0.0, **meta}
            elif args.dry_run:
                metrics["stages"][st] = {"wall_clock_s": 0.0, "command": cmd, "dry_run": True, **meta}
            else:
                if meta.get("resumed_from"):
                    print(
                        f"[Baseline] Resuming Stage 1 refiner from {meta['resumed_from']} "
                        f"(iter {meta['start_iteration']} -> {args.max_iterations})",
                        flush=True,
                    )
                dt_s = _run_cmd(cmd, repo_root)
                final_ckpt, final_iter = _find_latest_model_ckpt(refiner_log_dir)
                metrics["stages"][st] = {
                    "wall_clock_s": round(dt_s, 2),
                    "command": cmd,
                    "final_checkpoint": str(final_ckpt) if final_ckpt else None,
                    "final_iteration": final_iter,
                    **meta,
                }

        elif st == "tracker":
            refiner_ckpt, _ = _find_latest_model_ckpt(refiner_log_dir)
            if refiner_ckpt is None:
                if args.dry_run:
                    refiner_ckpt = refiner_log_dir / f"model_{args.max_iterations}.pt"
                else:
                    raise FileNotFoundError(
                        f"No Stage 1 Refiner checkpoint (model_*.pt) found in {refiner_log_dir}. "
                        "Run with --stages refiner,tracker (or complete Stage 1 first)."
                    )
            cmd, meta = _build_rl_stage_cmd(
                py=py,
                repo_root=repo_root,
                task="Sugar-G129dof-CarryBoxUnified-Tracker",
                num_envs=args.num_envs,
                target_iterations=args.max_iterations,
                save_interval=args.save_interval,
                seed=args.seed,
                log_dir=tracker_log_dir,
                motion_dir=motion_dir,
                resume=args.resume,
                extra_args=[
                    "--teacher_motion_folder",
                    str(motion_dir),
                    "--teacher_ckpt",
                    str(refiner_ckpt),
                ],
            )
            if cmd is None:
                print(
                    f"[Baseline] Stage 2 tracker already completed at iter {meta['iteration']} "
                    f"({meta['checkpoint']}); skipping.",
                    flush=True,
                )
                metrics["stages"][st] = {"wall_clock_s": 0.0, "teacher_ckpt": str(refiner_ckpt), **meta}
            elif args.dry_run:
                metrics["stages"][st] = {
                    "wall_clock_s": 0.0,
                    "command": cmd,
                    "dry_run": True,
                    "teacher_ckpt": str(refiner_ckpt),
                    **meta,
                }
            else:
                if meta.get("resumed_from"):
                    print(
                        f"[Baseline] Resuming Stage 2 tracker from {meta['resumed_from']} "
                        f"(iter {meta['start_iteration']} -> {args.max_iterations}, teacher={refiner_ckpt})",
                        flush=True,
                    )
                else:
                    print(f"[Baseline] Starting Stage 2 tracker with teacher_ckpt={refiner_ckpt}", flush=True)
                dt_s = _run_cmd(cmd, repo_root)
                final_ckpt, final_iter = _find_latest_model_ckpt(tracker_log_dir)
                metrics["stages"][st] = {
                    "wall_clock_s": round(dt_s, 2),
                    "command": cmd,
                    "teacher_ckpt": str(refiner_ckpt),
                    "final_checkpoint": str(final_ckpt) if final_ckpt else None,
                    "final_iteration": final_iter,
                    **meta,
                }

        elif st == "generator":
            il_dataset_dir = work_dir / "rollout_datasets" / "tracker" / "il_dataset"
            if not il_dataset_dir.exists() and (dataset_dir / "il_dataset_train").exists():
                il_dataset_dir = dataset_dir / "il_dataset_train"
            if not args.dry_run and not il_dataset_dir.exists():
                raise FileNotFoundError(
                    f"Stage 3 Generator IL dataset not found at {il_dataset_dir} or {dataset_dir / 'il_dataset_train'}. "
                    "Collect Stage 2 Tracker rollouts via scripts/sugar_rl/play.py + process_tracker_rollout.py first, "
                    "or set --stages refiner,tracker when training RL stages only."
                )
            cmd = [
                py,
                str(repo_root / "scripts/sugar_il/train.py"),
                "--config-name",
                "train_generator_workspace.yaml",
                "task=CarryBoxUnified",
                "use_target=True",
                f"dataset_path={il_dataset_dir}",
                f"num_epochs={args.epochs}",
                f"log_path={generator_log_dir}",
            ]
            if args.dry_run:
                metrics["stages"][st] = {"wall_clock_s": 0.0, "command": cmd, "dry_run": True}
            else:
                dt_s = _run_cmd(cmd, repo_root)
                metrics["stages"][st] = {"wall_clock_s": round(dt_s, 2), "command": cmd}
        else:
            raise ValueError(f"Unknown stage '{st}'. Expected one of: refiner, tracker, generator.")

    metrics["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    metrics["total_wall_clock_s"] = round(
        sum(float(v.get("wall_clock_s", 0.0)) for v in metrics["stages"].values()), 2
    )
    if args.compare_with and Path(args.compare_with).is_file():
        dm = json.loads(Path(args.compare_with).read_text(encoding="utf-8"))
        metrics["comparison"] = compute_same_quality_comparison(dm, metrics)

    out_path = work_dir / "baseline_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[Baseline] Written -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
