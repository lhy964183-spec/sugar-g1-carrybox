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
MODEL_PATH = r"verify_bundles\carrybox_v4_dynamimic_run01"
# =============================================================================

# Ensure local source/sugar_rl is importable without pip install or IsaacLab
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _REPO_ROOT / "source" / "sugar_rl"
if str(_SUGAR_RL_SRC) not in sys.path:
    sys.path.insert(0, str(_SUGAR_RL_SRC))

from sugar_rl.dynamimic.bundle import resolve_model_input  # noqa: E402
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
    parser.add_argument("--max-steps", type=int, default=400, help="Max 50 Hz control steps per episode.")
    parser.add_argument("--realtime", action="store_true", help="Pace interactive viewer at 50 Hz realtime.")
    parser.add_argument("--loop", action="store_true", help="In reference mode, use interactive loop viewer.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier for interactive viewer.")
    parser.add_argument("--inspect-only", action="store_true", help="Only resolve & validate MODEL_PATH manifest.")
    args = parser.parse_args()

    resolved = resolve_model_input(
        args.model_path,
        strict_integrity=True,
        require_tracker_for_generator=True,
        explicit_tracker_path=args.tracker,
        explicit_box_spec_path=args.box_spec,
    )

    available = resolved.available_stages()
    print(f"[MuJoCoVerify] Resolved kind={resolved.kind} | path={resolved.input_path}")
    print(f"[MuJoCoVerify] Available stages: {available} | box_spec_sha256={resolved.box_spec_sha256}")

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

    stages_to_run = available if args.stage == "all" else [args.stage]
    if not stages_to_run:
        raise RuntimeError(f"No runnable verification stages found for {resolved.input_path}.")

    reports = {}
    all_passed = True
    for st in stages_to_run:
        rec_path = None
        if args.record:
            rec_p = Path(args.record)
            rec_path = str(rec_p.with_name(f"{rec_p.stem}_{st}{rec_p.suffix}")) if len(stages_to_run) > 1 else str(rec_p)
        cfg = MuJoCoVerifyConfig(
            stage=st,
            ref_mode=args.ref_mode,
            headless=args.headless,
            record_mp4=rec_path,
            report_json=None,
            parity_check=args.parity_check,
            max_steps=args.max_steps,
            realtime=args.realtime,
        )
        rep = run_mujoco_verification(resolved, cfg)
        reports[st] = rep
        q_ok = bool(rep["qualification"]["passed"] and rep["qualification"]["measurement_valid"])
        p_ok = True if rep["parity"] is None else bool(rep["parity"]["passed"])
        print(
            f"[MuJoCoVerify:{st}] 5-stage_passed={q_ok} valid={rep['qualification']['measurement_valid']} "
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
