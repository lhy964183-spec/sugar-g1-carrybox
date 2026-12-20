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

# Ensure local repo root, source/sugar_rl and source/sugar_il are importable without pip install or IsaacLab
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _src_dir in (_REPO_ROOT, _REPO_ROOT / "source" / "sugar_rl", _REPO_ROOT / "source" / "sugar_il"):
    if _src_dir.is_dir() and str(_src_dir) not in sys.path:
        sys.path.insert(0, str(_src_dir))

from sugar_rl.dynamimic.bundle import ResolvedModelInput, resolve_model_input  # noqa: E402
from sugar_rl.mujoco_verify.sim_runner import MuJoCoVerifyConfig, run_mujoco_verification  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-path offline MuJoCo CarryBoxUnified verifier.")
    parser.add_argument("--model-path", "--model", dest="model_path", type=str, default=MODEL_PATH, help="Override top-of-file MODEL_PATH.")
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
    parser.add_argument("--start-paused", action="store_true", help="Start interactive viewer paused at step 0 so you can adjust target before robot moves.")
    parser.add_argument("--gen-call-interval", type=int, default=10, help="50 Hz control steps between Generator replans (default: 10 = 5 Hz).")
    parser.add_argument("--gen-ddim-steps", type=int, default=8, help="Generator DDIM inference steps (<=0 keeps checkpoint default; default: 8).")
    parser.add_argument("--gen-blend-steps", type=int, default=4, help="Linear cross-fade steps across Generator chunk transitions (0 disables; default: 4).")
    parser.add_argument("--gen-async", action="store_true", help="Force background async Generator inference.")
    parser.add_argument("--no-gen-async", action="store_true", help="Force synchronous Generator inference (auto: async in realtime viewer, sync in headless).")
    parser.add_argument("--gen-device", choices=["auto", "cpu", "cuda"], default="auto", help="Device for Generator inference (default: auto).")
    parser.add_argument("--no-gen-multi-goal-assist", action="store_true", help="Disable multi-goal wake-up, pre-grasp alignment, and sub-goal clamping for Generator.")
    parser.add_argument("--box-push-step", type=str, default=None, help="50 Hz control step(s) to push the box (comma-separated, e.g. 120 or 120,550).")
    parser.add_argument("--box-push-force", type=str, default="0,10,0", help="World-frame box force Fx,Fy,Fz in N (semicolon-separated for multiple steps, e.g. '0,10,0;-8,0,0').")
    parser.add_argument("--box-push-duration", type=float, default=0.25, help="Scheduled push duration in seconds (default: 0.25s).")
    parser.add_argument("--box-push-key-force", type=float, default=14.0, help="Interactive arrow-key box push force in N (default: 14.0N).")
    parser.add_argument("--box-push-mode", choices=["slide", "raw"], default="slide", help="Box push physics mode: 'slide' applies anti-tip planar ground sliding (default), 'raw' applies unconstrained COM force.")
    parser.add_argument("--target-pos", type=str, default=None, help="Override initial target world pos 'x,y' or 'x,y,z' in meters.")
    parser.add_argument("--target-offset", type=str, default=None, help="Offset added to initial target pos 'dx,dy' or 'dx,dy,dz' in meters.")
    parser.add_argument("--target-yaw-deg", type=float, default=None, help="Override initial target yaw angle in degrees.")
    parser.add_argument("--target-yaw-offset-deg", type=float, default=None, help="Yaw offset added to initial target orientation in degrees.")
    parser.add_argument("--target-change-step", type=str, default=None, help="50 Hz control step(s) to switch target mid-episode (comma-separated, e.g. 550 or 300,650).")
    parser.add_argument("--target-change-pos", type=str, default=None, help="New target pos 'x,y' or 'x,y,z' at --target-change-step (semicolon-separated for multiple).")
    parser.add_argument("--target-change-offset", type=str, default=None, help="Relative shift 'dx,dy' or 'dx,dy,dz' at --target-change-step (semicolon-separated for multiple).")
    parser.add_argument("--target-change-yaw-deg", type=str, default=None, help="Relative target yaw offset in degrees at --target-change-step (comma-separated for multiple).")
    parser.add_argument("--target-key-step", type=float, default=0.20, help="Interactive I/K/J/L target step size in meters (default: 0.20m).")
    parser.add_argument("--export-rollout-dir", type=str, default=None, help="Export 50 Hz rollout trajectory as a data_* clip folder (for feeding Refiner rollout c_t into Tracker --ref-dir).")
    parser.add_argument(
        "--sim2real-onboard",
        action="store_true",
        help="Run full onboard Sim2Real stack in MuJoCo: 25Hz D435i depth + DepthBoxEstimator + BoxPoseFusionFSM + ONNXRuntime + NumpyDDIM + PolicyRuntime + SafetyGuard.",
    )
    parser.add_argument(
        "--onboard-export-dir",
        type=str,
        default="sim2real/exports/v6.0_onboard",
        help="Directory containing exported tracker_510d.onnx, tracker_meta.json, generator_*.onnx, generator_norm_cfg.npz.",
    )
    parser.add_argument(
        "--onboard-camera",
        choices=["gemini335", "d435i"],
        default="gemini335",
        help="Head depth camera for --sim2real-onboard (default: gemini335 calibrated 35-deg 640x480; d435i for legacy 47.6-deg 424x240).",
    )
    parser.add_argument(
        "--sensor-view",
        action="store_true",
        help="Show live D435i sensor HUD window in interactive mode and PiP overlay in recorded MP4 (auto-enabled for --sim2real-onboard).",
    )
    parser.add_argument(
        "--no-sensor-view",
        action="store_true",
        help="Disable D435i sensor HUD window and MP4 PiP overlay.",
    )
    parser.add_argument("--inspect-only", action="store_true", help="Only resolve & validate MODEL_PATH manifest.")
    # Allow negative numeric/vector strings (e.g. `-8,-8,0` or `-30`) without argparse treating them as flags.
    _neg_value_flags = {
        "--box-push-force",
        "--target-pos",
        "--target-offset",
        "--target-change-pos",
        "--target-change-offset",
        "--target-yaw-deg",
        "--target-yaw-offset-deg",
        "--target-change-yaw-deg",
    }
    raw_argv = list(sys.argv[1:])
    norm_argv: list[str] = []
    i_arg = 0
    while i_arg < len(raw_argv):
        tok = raw_argv[i_arg]
        if tok in _neg_value_flags and i_arg + 1 < len(raw_argv) and raw_argv[i_arg + 1].startswith("-"):
            norm_argv.append(f"{tok}={raw_argv[i_arg + 1]}")
            i_arg += 2
        else:
            norm_argv.append(tok)
            i_arg += 1
    args = parser.parse_args(norm_argv)

    exp_dir_path = Path(args.onboard_export_dir)
    if not exp_dir_path.is_absolute():
        exp_dir_path = _REPO_ROOT / exp_dir_path

    _mp = Path(args.model_path)
    _is_onboard_export = args.sim2real_onboard and (
        not _mp.exists()
        or ((_mp / "tracker_510d.onnx").is_file() and _mp.is_dir())
        or (_mp.is_dir() and not (_mp / "bundle_manifest.json").is_file() and not (_mp / "robot_50hz.npz").is_file() and not list(_mp.glob("data_*")))
    )
    if _is_onboard_export and exp_dir_path.is_dir():
        resolved = ResolvedModelInput(
            input_path=exp_dir_path.resolve(),
            kind="generator",
            box_spec_path=Path(args.box_spec).expanduser().resolve() if args.box_spec else None,
        )
    else:
        resolved = resolve_model_input(
            args.model_path,
            strict_integrity=True,
            require_tracker_for_generator=not args.sim2real_onboard,
            explicit_tracker_path=args.tracker,
            explicit_box_spec_path=args.box_spec,
        )

    # For standalone Refiner/Tracker/Generator checkpoints, attach reference trajectories & BoxSpec
    if args.ref_dir:
        resolved.reference_dir = Path(args.ref_dir).expanduser().resolve()
    elif resolved.reference_dir is None and resolved.kind in ("refiner", "tracker", "generator"):
        for ds_name in ("CarryBoxUnified_v7", "CarryBoxUnified_v6", "CarryBoxUnified"):
            default_ds = _REPO_ROOT / "data" / ds_name
            if default_ds.is_dir():
                resolved.reference_dir = default_ds
                break
    if resolved.box_spec_path is None and resolved.reference_dir is not None:
        for cand in (resolved.reference_dir / "box_spec.json", resolved.reference_dir.parent / "box_spec.json"):
            if cand.is_file():
                resolved.box_spec_path = cand
                break

    available = resolved.available_stages()
    # When validating a standalone checkpoint, default --stage all runs that checkpoint stage (not redundant reference)
    if args.sim2real_onboard and args.stage in ("all", "generator"):
        stages_to_run = ["generator"]
    elif args.stage == "all" and resolved.kind in ("refiner", "tracker", "generator"):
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

    box_push_events = None
    if args.box_push_step:
        steps_list = [int(x.strip()) for x in args.box_push_step.split(",") if x.strip()]
        force_specs = [s.strip() for s in args.box_push_force.split(";") if s.strip()]
        parsed_forces = []
        for fs in force_specs:
            parts = [float(v.strip()) for v in fs.split(",")]
            if len(parts) != 3:
                raise ValueError(f"Expected 3 components Fx,Fy,Fz for --box-push-force, got: {fs}")
            parsed_forces.append((parts[0], parts[1], parts[2]))
        if not parsed_forces:
            parsed_forces = [(0.0, 10.0, 0.0)]
        dur_steps = max(1, int(round(float(args.box_push_duration) / 0.02)))
        box_push_events = [
            (s0, dur_steps, parsed_forces[min(idx, len(parsed_forces) - 1)])
            for idx, s0 in enumerate(steps_list)
        ]

    def _parse_xy_or_xyz(spec: str, default_z: float) -> tuple[float, float, float]:
        parts = [float(v.strip()) for v in spec.split(",")]
        if len(parts) == 2:
            return (parts[0], parts[1], default_z)
        if len(parts) == 3:
            return (parts[0], parts[1], parts[2])
        raise ValueError(f"Expected 2 or 3 comma-separated floats, got: {spec}")

    target_pos_arg = _parse_xy_or_xyz(args.target_pos, float("nan")) if args.target_pos else None
    target_offset_arg = _parse_xy_or_xyz(args.target_offset, 0.0) if args.target_offset else None

    target_change_events = None
    if args.target_change_step:
        chg_steps = [int(x.strip()) for x in args.target_change_step.split(",") if x.strip()]
        chg_pos_list = (
            [_parse_xy_or_xyz(s, float("nan")) for s in args.target_change_pos.split(";") if s.strip()]
            if args.target_change_pos
            else []
        )
        chg_off_list = (
            [_parse_xy_or_xyz(s, 0.0) for s in args.target_change_offset.split(";") if s.strip()]
            if args.target_change_offset
            else []
        )
        chg_yaw_list = (
            [float(s.strip()) for s in args.target_change_yaw_deg.split(",") if s.strip()]
            if args.target_change_yaw_deg
            else []
        )
        target_change_events = []
        for idx, s0 in enumerate(chg_steps):
            ev: dict[str, object] = {"step": s0}
            if chg_pos_list:
                ev["pos"] = chg_pos_list[min(idx, len(chg_pos_list) - 1)]
            if chg_off_list:
                ev["offset"] = chg_off_list[min(idx, len(chg_off_list) - 1)]
            if chg_yaw_list:
                ev["yaw_offset_deg"] = chg_yaw_list[min(idx, len(chg_yaw_list) - 1)]
            target_change_events.append(ev)

    reports = {}
    all_passed = True
    for st in stages_to_run:
        rec_path = None
        if args.record:
            rec_p = Path(args.record)
            rec_path = str(rec_p.with_name(f"{rec_p.stem}_{st}{rec_p.suffix}")) if len(stages_to_run) > 1 else str(rec_p)
        use_realtime = (not args.headless and not args.no_realtime) or bool(args.realtime)
        gen_async = True if args.gen_async else (False if args.no_gen_async else None)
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
            gen_call_interval=args.gen_call_interval,
            gen_ddim_steps=args.gen_ddim_steps,
            gen_blend_steps=args.gen_blend_steps,
            gen_async=gen_async,
            gen_device=args.gen_device,
            box_push_events=box_push_events,
            box_push_key_force=args.box_push_key_force,
            box_push_mode=args.box_push_mode,
            target_pos=target_pos_arg,
            target_offset=target_offset_arg,
            target_yaw_deg=args.target_yaw_deg,
            target_yaw_offset_deg=args.target_yaw_offset_deg,
            target_change_events=target_change_events,
            target_key_step_m=args.target_key_step,
            start_paused=args.start_paused,
            gen_multi_goal_assist=not args.no_gen_multi_goal_assist,
            export_rollout_dir=args.export_rollout_dir,
            sim2real_onboard=args.sim2real_onboard,
            onboard_export_dir=args.onboard_export_dir,
            onboard_camera=args.onboard_camera,
            sensor_view=(True if args.sensor_view else (False if args.no_sensor_view else None)),
        )
        rep = run_mujoco_verification(resolved, cfg)
        reports[st] = rep
        q_ok = bool(rep["qualification"]["passed"] and rep["qualification"]["measurement_valid"])
        p_ok = True if rep["parity"] is None else bool(rep["parity"]["passed"])
        tr = rep.get("tracking", {})
        print(
            f"[MuJoCoVerify:{st}] clip={tr.get('clip')} | joint_order={tr.get('joint_order')} | "
            f"steps={rep['control_steps']} | pelvis_z(min/end)={tr.get('min_pelvis_z_m')}/{tr.get('final_pelvis_z_m')}m | "
            f"pelvis_err={tr.get('mean_pelvis_pos_err_m')}m | j_err={tr.get('mean_joint_pos_err_rad')}rad | "
            f"obj_err={tr.get('mean_obj_pos_err_m')}m | box_lift={tr.get('box_lift_gain_m')}m | "
            f"end_tgt={tr.get('final_box_to_target_xy_m')}m | steps_before_obj030={tr.get('steps_before_obj_err_030m')}"
        )
        if rep.get("sim2real_onboard_stats"):
            s2r = rep["sim2real_onboard_stats"]
            print(
                f"[MuJoCoVerify:{st}:sim2real_onboard] export={s2r['export_dir']} | "
                f"camera={s2r.get('camera', 'd435i')} | "
                f"init_vision={s2r['init_vision_valid']} | depth_valid={s2r['depth_valid_detections']}/{s2r['depth_render_frames']} | "
                f"fsm={s2r['fsm_state_counts']} | safety={s2r['safety_mode_counts']} (fault={s2r['safety_fault_latched']}:{s2r['safety_fault_reason']}) | "
                f"async={s2r.get('async_planner')} gen_ms={s2r.get('mean_gen_infer_ms')} "
                f"p95_step_ms={s2r.get('p95_step_wall_ms')} max_step_ms={s2r.get('max_step_wall_ms')} | "
                f"lifted={s2r['has_lifted_box']} latched={s2r['task_latched']} "
                f"recarry_wakeups={s2r.get('recarry_wakeups', 0)} end_tgt={s2r['final_box_to_target_xy_m']}m"
            )
        print(
            f"[MuJoCoVerify:{st}] 5-stage_passed={q_ok} valid={rep['qualification']['measurement_valid']} "
            f"stages={rep['qualification'].get('stage_passed')} "
            f"parity={rep['parity']['passed'] if rep['parity'] else 'skipped'}"
        )
        if st == "generator" and rep.get("generator_stats"):
            gs = rep["generator_stats"]
            print(
                f"[MuJoCoVerify:generator:replan] call_interval={gs['call_interval']} "
                f"ddim_steps={gs['ddim_steps']} blend_steps={gs['blend_steps']} "
                f"async_mode={gs['async_mode']} device={gs['device']} "
                f"num_calls={gs['num_calls']} mean_infer_ms={gs['mean_infer_ms']} "
                f"p95_step_wall_ms={gs['p95_step_wall_ms']} max_step_wall_ms={gs['max_step_wall_ms']}"
            )
        if rep.get("box_push_stats"):
            ps = rep["box_push_stats"]
            print(
                f"[MuJoCoVerify:{st}:box_push] mode={ps.get('mode')} | num_pushes={ps['num_pushes']} | "
                f"before={ps['box_pos_before_first_push']} -> settle={ps['box_pos_after_settle']} | "
                f"push_xy_shift={ps['push_xy_shift_m']}m | max_tilt={ps.get('max_tilt_deg_during_push')}deg | "
                f"settle_tilt={ps.get('tilt_deg_after_settle')}deg | final_box_to_target={ps['final_box_to_target_xy_m']}m"
            )
        if rep.get("target_stats"):
            ts = rep["target_stats"]
            print(
                f"[MuJoCoVerify:{st}:target] init={ts['initial_target_pos']}({ts['initial_target_yaw_deg']}deg) -> "
                f"final={ts['final_target_pos']}({ts['final_target_yaw_deg']}deg) | "
                f"changes={ts['num_mid_episode_changes']} | final_box_to_target={ts['final_box_to_target_xy_m']}m"
            )
        if rep.get("exported_rollout_dir"):
            print(f"[MuJoCoVerify:{st}] Exported rollout -> {rep['exported_rollout_dir']}")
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
