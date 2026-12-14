#!/usr/bin/env python3
"""Single-path offline Windows MuJoCo CarryBoxUnified verification entrypoint.

USAGE (Plan §7.2):
  1. Edit ONLY ``MODEL_PATH`` below (point to a downloaded bundle folder,
     a reference trajectory folder, or a single Refiner/Tracker/Generator checkpoint).
  2. Run inside ``.venv-mujoco`` (Python 3.11, ZERO IsaacLab/Omniverse dependencies):
       python scripts/mujoco/verify_model.py
     Or with optional CLI flags:
       python scripts/mujoco/verify_model.py --stage all --headless --record out.mp4 --report report.json --parity-check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# =============================================================================
# >>> EDIT ONLY THIS SINGLE PATH FOR LOCAL WINDOWS MUJOCO VERIFICATION <<<
# Accepts:
#   - Offline verification bundle dir (containing bundle_manifest.json)
#   - Reference trajectory dir (containing robot_50hz.npz or data_*)
#   - Single Refiner / Tracker / Generator checkpoint file
# =============================================================================
MODEL_PATH = r"verify_bundles\carrybox_v5_run01"
# =============================================================================

# Ensure local source/sugar_rl and source/sugar_il are importable without pip install or IsaacLab
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _src_dir in (_REPO_ROOT / "source" / "sugar_rl", _REPO_ROOT / "source" / "sugar_il"):
    if _src_dir.is_dir() and str(_src_dir) not in sys.path:
        sys.path.insert(0, str(_src_dir))

from sugar_rl.carrybox.bundle import resolve_model_input  # noqa: E402
from sugar_rl.mujoco_verify.sim_runner import MuJoCoVerifyConfig, run_mujoco_verification  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-path offline MuJoCo CarryBoxUnified verifier.")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH, help="Override top-of-file MODEL_PATH.")
    parser.add_argument(
        "--stage",
        choices=["all", "reference", "refiner", "tracker", "generator"],
        default="all",
        help="Verification stage(s) to run.",
    )
    parser.add_argument("--ref-mode", choices=["pd_track", "kinematic"], default="pd_track")
    parser.add_argument("--headless", action="store_true", help="Disable interactive MuJoCo viewer.")
    parser.add_argument("--record", type=str, default=None, help="Output MP4 path (or prefix when --stage all).")
    parser.add_argument("--report", type=str, default=None, help="Output JSON report path.")
    parser.add_argument("--parity-check", action="store_true", help="Compare against bundle parity/*.npz dump.")
    parser.add_argument("--tracker", type=str, default=None, help="Explicit paired Tracker ckpt (strictly verified).")
    parser.add_argument("--box-spec", type=str, default=None, help="Explicit box_spec.json (strictly verified).")
    parser.add_argument("--ref-dir", type=str, default=None, help="Reference trajectory dir for standalone Refiner/Tracker ckpt (default: data/CarryBoxUnified).")
    parser.add_argument("--clip", type=str, default=None, help="Specific clip folder name (e.g. data_000, data_010) inside ref-dir.")
    parser.add_argument("--joint-order", choices=["auto", "isaaclab", "sdk"], default="auto", help="Policy joint order (auto detects IsaacLab URDF BFS vs SDK).")
    parser.add_argument("--quality", choices=["fast", "balanced", "medium", "high"], default="balanced", help="Render quality vs FPS preset: balanced (~69 FPS, crisp G1 STL, no shadow/mirror pass), medium (~39 FPS, +shadow), high (~29 FPS, +mirror reflection).")
    parser.add_argument("--max-steps", type=int, default=0, help="Max 50 Hz control steps per episode (0 = full reference clip).")
    parser.add_argument("--realtime", action="store_true", help="Pace interactive viewer at 50 Hz realtime (auto-enabled in interactive mode unless --no-realtime).")
    parser.add_argument("--no-realtime", action="store_true", help="Disable realtime pacing in interactive viewer (run as fast as possible).")
    parser.add_argument("--loop", action="store_true", help="In reference mode, use interactive loop viewer.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier for interactive viewer.")
    parser.add_argument(
        "--sandbox",
        action="store_true",
        help="Run interactive viewer indefinitely for live generalization testing (mouse Ctrl+Right-Drag & keyboard I/J/K/L/P/B/T/R box perturbations).",
    )
    parser.add_argument(
        "--box-push",
        action="append",
        default=[],
        help="Reproducible external box push 't_s,fx_n,fy_n,dur_s' (repeatable, e.g. --box-push 2.0,0,-22,0.28).",
    )
    parser.add_argument(
        "--replan-interval",
        type=int,
        default=8,
        help="Generator replan interval in 50 Hz control steps (default: 8=0.16s/6.25Hz; baseline was 20=0.40s/2.5Hz).",
    )
    parser.add_argument(
        "--temporal-ensemble-alpha",
        type=float,
        default=0.65,
        help="Temporal ensembling weight on new Generator chunk over overlapping tail (0.0=disabled, 1.0=hard replace).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible Generator sampling.")
    parser.add_argument("--inspect-only", action="store_true", help="Only resolve & validate MODEL_PATH manifest.")
    args = parser.parse_args()

    resolved = resolve_model_input(
        args.model_path,
        strict_integrity=True,
        require_tracker_for_generator=True,
        explicit_tracker_path=args.tracker,
        explicit_box_spec_path=args.box_spec,
    )

    # For standalone Refiner/Tracker/Generator checkpoints, attach CarryBoxUnified scenarios & BoxSpec
    if args.ref_dir:
        resolved.reference_dir = Path(args.ref_dir).expanduser().resolve()
    elif resolved.reference_dir is None and resolved.kind in ("refiner", "tracker", "generator"):
        default_ds = _REPO_ROOT / "data" / "CarryBoxUnified"
        if default_ds.is_dir():
            resolved.reference_dir = default_ds
    if resolved.box_spec_path is None and resolved.reference_dir is not None:
        for cand in (resolved.reference_dir / "box_spec.json", resolved.reference_dir.parent / "box_spec.json"):
            if cand.is_file():
                resolved.box_spec_path = cand
                break

    available = resolved.available_stages()
    # When validating a standalone checkpoint, default --stage all runs that checkpoint stage (not redundant reference)
    if args.stage == "all" and resolved.kind in ("refiner", "tracker", "generator"):
        stages_to_run = [resolved.kind]
    else:
        stages_to_run = available if args.stage == "all" else [args.stage]

    print(f"[MuJoCoVerify] Resolved kind={resolved.kind} | path={resolved.input_path}")
    print(f"[MuJoCoVerify] Reference dir={resolved.reference_dir} | clip={args.clip or 'first'} | joint_order={args.joint_order}")
    print(f"[MuJoCoVerify] Available stages: {available} | running: {stages_to_run} | box_spec_sha256={resolved.box_spec_sha256}")

    if args.inspect_only:
        summary = {
            "kind": resolved.kind,
            "path": str(resolved.input_path),
            "available_stages": available,
            "box_spec_sha256": resolved.box_spec_sha256,
        }
        print(json.dumps(summary, indent=2))
        return

    # Shortcut: interactive loop reference viewer when --loop is requested on reference stage
    if args.loop and args.stage in ("reference", "all") and resolved.reference_dir is not None and not args.headless:
        from sugar_rl.mujoco_verify.ref_viewer import run_reference_viewer

        run_reference_viewer(
            ref_path=resolved.reference_dir,
            box_spec_path=resolved.box_spec_path,
            mode=args.ref_mode,
            speed=args.speed,
            loop=True,
            headless=False,
            record_mp4=args.record,
        )
        return

    if not stages_to_run:
        raise RuntimeError(f"No runnable verification stages found for {resolved.input_path}.")

    parsed_pushes: list[tuple[float, float, float, float]] = []
    for spec in args.box_push or []:
        parts = [float(x.strip()) for x in spec.split(",")]
        if len(parts) == 3:
            parsed_pushes.append((parts[0], parts[1], parts[2], 0.25))
        elif len(parts) == 4:
            parsed_pushes.append((parts[0], parts[1], parts[2], parts[3]))
        else:
            raise ValueError(f"Invalid --box-push '{spec}': expected 't_s,fx_n,fy_n[,dur_s]'")

    reports = {}
    all_passed = True
    for st in stages_to_run:
        rec_path = None
        if args.record:
            rec_p = Path(args.record)
            rec_path = str(rec_p.with_name(f"{rec_p.stem}_{st}{rec_p.suffix}")) if len(stages_to_run) > 1 else str(rec_p)
        use_realtime = (not args.headless and not args.no_realtime) or bool(args.realtime)
        cfg = MuJoCoVerifyConfig(
            stage=st,
            ref_mode=args.ref_mode,
            headless=args.headless,
            record_mp4=rec_path,
            report_json=None,
            parity_check=args.parity_check,
            max_steps=args.max_steps,
            realtime=use_realtime,
            speed=args.speed,
            quality=args.quality,
            clip_name=args.clip,
            joint_order=args.joint_order,
            sandbox=bool(args.sandbox),
            box_pushes=tuple(parsed_pushes),
            replan_interval=int(args.replan_interval),
            temporal_ensemble_alpha=float(args.temporal_ensemble_alpha),
            seed=args.seed,
        )
        rep = run_mujoco_verification(resolved, cfg)
        reports[st] = rep
        q_ok = bool(rep["qualification"]["passed"] and rep["qualification"]["measurement_valid"])
        p_ok = True if rep["parity"] is None else bool(rep["parity"]["passed"])
        tr = rep.get("tracking", {})
        extra_gen = (
            f" | replan={tr.get('replan_interval')}({tr.get('gen_replan_avg_ms')}ms)"
            if "replan_interval" in tr
            else ""
        )
        print(
            f"[MuJoCoVerify:{st}] clip={tr.get('clip')} | joint_order={tr.get('joint_order')} | "
            f"steps={rep['control_steps']} | pelvis_z(min/end)={tr.get('min_pelvis_z_m')}/{tr.get('final_pelvis_z_m')}m | "
            f"obj_err={tr.get('mean_obj_pos_err_m')}m | box_lift={tr.get('box_lift_gain_m')}m | "
            f"end_xy={tr.get('final_obj_xy_err_m')}m (min={tr.get('min_obj_xy_err_m')}m) | "
            f"end_tilt={tr.get('final_box_tilt_deg')}deg | fps={tr.get('wall_fps')}{extra_gen}"
        )
        print(
            f"[MuJoCoVerify:{st}] 5-stage_passed={q_ok} valid={rep['qualification']['measurement_valid']} "
            f"stages={rep['qualification'].get('stage_passed')} "
            f"parity={rep['parity']['passed'] if rep['parity'] else 'skipped'}"
        )
        if not (q_ok and p_ok):
            all_passed = False

    combined = {
        "model_path": str(resolved.input_path),
        "kind": resolved.kind,
        "all_passed": all_passed,
        "stages": reports,
    }
    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(combined, indent=2, sort_keys=True), encoding="utf-8")
        print(f"[MuJoCoVerify] Saved combined report -> {rp}")

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
