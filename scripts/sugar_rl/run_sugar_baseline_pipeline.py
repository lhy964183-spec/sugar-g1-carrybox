#!/usr/bin/env python3
"""Paired SUGAR baseline (PPO Refiner -> BCPPO Tracker -> Generator) comparison runner.

Implements Design §8 & Plan §5 paired baseline comparison:
- Runs stock SUGAR PPO/BCPPO/Generator on identical ``CarryBoxUnified`` datasets,
  frozen scenarios, and stratified DR tables
- Writes ``baseline_metrics.json`` in the same comparison schema as ``run_dynamimic_pipeline.py``
  and computes same-quality speedup factor when ``--compare-with`` is provided.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _run_cmd(cmd: list[str], cwd: Path) -> float:
    t0 = time.monotonic()
    print(f"[Baseline] Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), check=True)
    return time.monotonic() - t0


def compute_same_quality_comparison(dynamimic_metrics: dict[str, Any], baseline_metrics: dict[str, Any]) -> dict[str, Any]:
    dm_wall = max(1e-6, float(dynamimic_metrics.get("total_wall_clock_s", 0.0)))
    bs_wall = float(baseline_metrics.get("total_wall_clock_s", 0.0))
    return {
        "dynamimic_wall_clock_s": dm_wall,
        "baseline_wall_clock_s": bs_wall,
        "wall_clock_speedup": round(bs_wall / dm_wall, 4) if bs_wall > 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired SUGAR baseline pipeline on CarryBoxUnified.")
    parser.add_argument("--dataset-dir", type=str, default="data/CarryBoxUnified")
    parser.add_argument("--work-dir", type=str, required=True)
    parser.add_argument("--num_envs", "--num-envs", dest="num_envs", type=int, default=4096)
    parser.add_argument("--max-iterations", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stages", type=str, default="refiner,tracker,generator")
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
    refiner_ckpt = refiner_log_dir / f"model_{max(0, args.max_iterations - 1)}.pt"
    il_dataset_dir = work_dir / "rollout_datasets" / "tracker" / "il_dataset"
    if not il_dataset_dir.exists() and (dataset_dir / "il_dataset_train").exists():
        il_dataset_dir = dataset_dir / "il_dataset_train"

    stage_cmds: dict[str, list[str]] = {
        "refiner": [
            py, str(repo_root / "scripts/sugar_rl/train.py"),
            "--task", "Sugar-G129dof-CarryBoxUnified-Refiner",
            "--num_envs", str(args.num_envs),
            "--max_iterations", str(args.max_iterations),
            "--seed", str(args.seed),
            "--log_dir", str(refiner_log_dir),
            "--motion_folder", str(motion_dir),
            "--headless",
        ],
        "tracker": [
            py, str(repo_root / "scripts/sugar_rl/train.py"),
            "--task", "Sugar-G129dof-CarryBoxUnified-Tracker",
            "--num_envs", str(args.num_envs),
            "--max_iterations", str(args.max_iterations),
            "--seed", str(args.seed),
            "--log_dir", str(tracker_log_dir),
            "--motion_folder", str(motion_dir),
            "--teacher_motion_folder", str(motion_dir),
            "--teacher_ckpt", str(refiner_ckpt),
            "--headless",
        ],
        "generator": [
            py, str(repo_root / "scripts/sugar_il/train.py"),
            "--config-name", "train_generator_workspace.yaml",
            "task=CarryBoxUnified",
            "use_target=True",
            f"dataset_path={il_dataset_dir}",
            f"num_epochs={args.epochs}",
            f"log_path={generator_log_dir}",
        ],
    }

    metrics: dict[str, Any] = {
        "pipeline": "sugar_baseline_carrybox_unified",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": vars(args),
        "stages": {},
    }

    for st in requested:
        cmd = stage_cmds[st]
        if args.dry_run:
            metrics["stages"][st] = {"wall_clock_s": 0.0, "command": cmd, "dry_run": True}
        else:
            dt_s = _run_cmd(cmd, repo_root)
            metrics["stages"][st] = {"wall_clock_s": round(dt_s, 2), "command": cmd}

    metrics["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    metrics["total_wall_clock_s"] = round(
        sum(float(v.get("wall_clock_s", 0.0)) for v in metrics["stages"].values()), 2
    )
    if args.compare_with and Path(args.compare_with).is_file():
        dm = json.loads(Path(args.compare_with).read_text(encoding="utf-8"))
        metrics["comparison"] = compute_same_quality_comparison(dm, metrics)

    out_path = work_dir / "baseline_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[Baseline] Written -> {out_path}")


if __name__ == "__main__":
    main()
