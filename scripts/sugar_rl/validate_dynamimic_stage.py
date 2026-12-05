#!/usr/bin/env python3
"""Enforce 2-consecutive-pass stage promotion gate & export verified stage artifacts.

Implements Design §7.3 & Plan §5.3:
- Persists consecutive-pass counter in ``stage_state.json`` across chunked resumes
- Requires ``measurement_valid_rate == 1.0`` and ``all_5_pass_rate >= min_pass_rate``
  for ``--required-consecutive`` (default 2) consecutive checkpoints
- On promotion: copies selected checkpoint to ``selected/``, exports ``teacher_frozen.pt``
  (for Refiner) and ``wm_dynamimic.pt`` with SHA-256 checksums and equivalence check.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from sugar_rl.dynamimic.names import BoxSpec, sha256_file


def _verify_torch_teacher_file(ckpt_path: Path) -> dict[str, Any]:
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", {})
    actor_keys = sorted([k for k in sd if k.startswith("actor.") and k.endswith(".weight")], key=lambda x: int(x.split(".")[1]))
    if not actor_keys or "std" not in sd:
        raise ValueError(f"Checkpoint {ckpt_path} lacks valid RSL-RL actor/std keys.")
    std = sd["std"]
    out_dim = int(sd[actor_keys[-1]].shape[0])
    if tuple(std.shape) != (out_dim,) or not bool(torch.isfinite(std).all().item()) or bool((std <= 0).any().item()):
        raise ValueError(f"Checkpoint {ckpt_path} has invalid std tensor: shape={tuple(std.shape)}")
    return {
        "input_dim": int(sd[actor_keys[0]].shape[1]),
        "hidden_dims": [int(sd[k].shape[0]) for k in actor_keys[:-1]],
        "output_dim": out_dim,
        "sha256": sha256_file(ckpt_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate DynaMimic stage gate (2 consecutive passes) & export.")
    parser.add_argument("--stage", choices=["refiner", "tracker", "generator"], required=True)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--eval-report", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--wm-ckpt", type=str, default=None)
    parser.add_argument("--box-spec", type=str, default=None)
    parser.add_argument("--min-pass-rate", type=float, default=0.80)
    parser.add_argument("--required-consecutive", type=int, default=2)
    parser.add_argument("--export-dir", type=str, default=None)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "stage_state.json"
    state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}

    report = json.loads(Path(args.eval_report).read_text(encoding="utf-8"))
    summary = report["summary"]
    valid_rate = float(summary.get("measurement_valid_rate", 0.0))
    pass_rate = float(summary.get("all_5_pass_rate", 0.0))
    passed_this = (valid_rate >= 1.0 - 1e-9) and (pass_rate >= args.min_pass_rate)

    prev_consec = int(state.get("consecutive_passes", 0))
    consec = (prev_consec + 1) if passed_this else 0
    promoted = consec >= args.required_consecutive

    history = list(state.get("validation_history", []))
    history.append(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ckpt": str(args.ckpt),
            "eval_report": str(args.eval_report),
            "all_5_pass_rate": pass_rate,
            "measurement_valid_rate": valid_rate,
            "passed_this": passed_this,
            "consecutive_passes": consec,
        }
    )

    selected_info: dict[str, Any] = state.get("selected", {})
    if promoted:
        export_dir = Path(args.export_dir) if args.export_dir else (run_dir / "selected")
        export_dir.mkdir(parents=True, exist_ok=True)
        ckpt_src = Path(args.ckpt)
        sel_ckpt = export_dir / f"{args.stage}_selected{ckpt_src.suffix or '.pt'}"
        shutil.copy2(ckpt_src, sel_ckpt)
        selected_info = {
            "promoted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "selected_ckpt": str(sel_ckpt),
            "selected_sha256": sha256_file(sel_ckpt),
            "all_5_pass_rate": pass_rate,
        }
        if args.stage == "refiner":
            teacher_dst = export_dir / "teacher_frozen.pt"
            shutil.copy2(ckpt_src, teacher_dst)
            selected_info["teacher_frozen"] = str(teacher_dst)
            try:
                selected_info["teacher_verification"] = _verify_torch_teacher_file(teacher_dst)
            except ImportError:
                selected_info["teacher_sha256"] = sha256_file(teacher_dst)
        if args.wm_ckpt and Path(args.wm_ckpt).is_file():
            wm_dst = export_dir / "wm_dynamimic.pt"
            shutil.copy2(args.wm_ckpt, wm_dst)
            selected_info["wm_dynamimic"] = str(wm_dst)
            selected_info["wm_sha256"] = sha256_file(wm_dst)
        if args.box_spec and Path(args.box_spec).is_file():
            bs = BoxSpec.load(args.box_spec)
            selected_info["box_spec_sha256"] = bs.sha256()

    state.update(
        {
            "stage": args.stage,
            "consecutive_passes": consec,
            "required_consecutive": args.required_consecutive,
            "promoted": promoted or bool(state.get("promoted", False)),
            "last_eval_pass_rate": pass_rate,
            "last_measurement_valid_rate": valid_rate,
            "validation_history": history,
            "selected": selected_info,
        }
    )
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"[StageGate:{args.stage}] passed_this={passed_this} consecutive={consec}/{args.required_consecutive} "
        f"promoted={state['promoted']}"
    )


if __name__ == "__main__":
    main()
