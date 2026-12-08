#!/usr/bin/env python3
"""Build Unified CarryBox v3/v4 dataset, frozen scenarios, stratified DR & manifest.

Implements Sections 2 & 3 of ``dynamimic_g1_carrybox_optimization_design.md``.
Supports both OmniRetarget archives and deterministic canonical synthesis for
calibrated CarryBox cycles (approach 1.0-2.5 m -> grasp -> lift -> carry -> soft place + retreat).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _REPO_ROOT / "source" / "sugar_rl"
if _SUGAR_RL_SRC.is_dir() and str(_SUGAR_RL_SRC) not in sys.path:
    sys.path.insert(0, str(_SUGAR_RL_SRC))

from sugar_rl.dynamimic.mirror import mirror_synthesized_clip
from sugar_rl.dynamimic.names import BoxSpec, SUBJECT_SPLITS, sha256_file
from sugar_rl.dynamimic.retarget import (
    export_motion_clip,
    infer_subject_split,
    parse_omniretarget_qpos,
    synthesize_full_cycle_carrybox_clip,
)
from sugar_rl.dynamimic.scene import (
    ScenarioRegistry,
    ScenarioSpec,
    build_default_autonomous_scenarios,
    generate_stratified_dr_table,
    save_stratified_dr_table,
)


def _check_calibration_signoff(calibration_path: Path | None, box_spec: BoxSpec) -> dict[str, Any]:
    if calibration_path is None:
        return {"present": False, "passed": False, "sha256": None, "reason": "no_calibration_file"}
    if not calibration_path.is_file():
        return {"present": False, "passed": False, "sha256": None, "reason": f"missing:{calibration_path}"}
    data = json.loads(calibration_path.read_text(encoding="utf-8"))
    passed = bool(data.get("passed", False))
    spec_match = data.get("box_spec_sha256") in (None, box_spec.sha256())
    return {
        "present": True,
        "passed": passed and spec_match,
        "sha256": sha256_file(calibration_path),
        "spec_match": spec_match,
        "reason": "ok" if (passed and spec_match) else "calibration_failed_or_spec_mismatch",
    }


def _sample_signed_band(rng: random.Random, lo: float, hi: float) -> float:
    sign = -1.0 if rng.random() < 0.5 else 1.0
    return sign * rng.uniform(lo, hi)


def _sample_v5_clip_params(idx: int, rng: random.Random) -> dict[str, Any]:
    """Stratified 6-regime P0 sampler covering straight, curved, angled, wide-turn, short-place & push-recovery takes."""
    # Proportional 20-slot schedule: 4 nominal, 5 curved-approach, 3 angled-approach, 4 wide-turn-carry, 2 short-place, 2 close-recovery
    regimes = (
        "nominal_straight",
        "curved_lateral_approach",
        "angled_turn_approach",
        "wide_turn_carry",
        "curved_lateral_approach",
        "nominal_straight",
        "wide_turn_carry",
        "short_precision_place",
        "curved_lateral_approach",
        "close_push_recovery",
        "nominal_straight",
        "angled_turn_approach",
        "wide_turn_carry",
        "curved_lateral_approach",
        "short_precision_place",
        "nominal_straight",
        "angled_turn_approach",
        "wide_turn_carry",
        "curved_lateral_approach",
        "close_push_recovery",
    )
    regime = regimes[idx % len(regimes)]
    carry_h = round(rng.uniform(0.64, 0.80), 3)
    cadence = round(rng.uniform(0.88, 1.15), 3)

    if regime == "nominal_straight":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(0.90, 2.60), 3),
            approach_lat=0.0,
            init_yaw_off=0.0,
            carry_d=round(rng.uniform(1.00, 2.30), 3),
            carry_lat=round(rng.uniform(-0.45, 0.45), 3),
            target_yaw_delta=0.0,
            box_yaw=round(rng.uniform(-0.45, 0.45), 3),
            carry_h=carry_h,
            cadence=cadence,
        )
    if regime == "curved_lateral_approach":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(1.10, 2.70), 3),
            approach_lat=round(_sample_signed_band(rng, 0.25, 0.85), 3),
            init_yaw_off=round(rng.uniform(-0.40, 0.40), 3),
            carry_d=round(rng.uniform(0.90, 2.20), 3),
            carry_lat=round(rng.uniform(-0.65, 0.65), 3),
            target_yaw_delta=round(rng.uniform(-0.35, 0.35), 3),
            box_yaw=round(rng.uniform(-0.55, 0.55), 3),
            carry_h=carry_h,
            cadence=cadence,
        )
    if regime == "angled_turn_approach":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(1.10, 2.50), 3),
            approach_lat=round(rng.uniform(-0.65, 0.65), 3),
            init_yaw_off=round(_sample_signed_band(rng, 0.28, 0.70), 3),
            carry_d=round(rng.uniform(0.90, 2.10), 3),
            carry_lat=round(rng.uniform(-0.65, 0.65), 3),
            target_yaw_delta=round(rng.uniform(-0.45, 0.45), 3),
            box_yaw=round(rng.uniform(-0.55, 0.55), 3),
            carry_h=carry_h,
            cadence=cadence,
        )
    if regime == "wide_turn_carry":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(0.90, 2.30), 3),
            approach_lat=round(rng.uniform(-0.55, 0.55), 3),
            init_yaw_off=round(rng.uniform(-0.35, 0.35), 3),
            carry_d=round(rng.uniform(0.90, 2.40), 3),
            carry_lat=round(rng.uniform(-1.05, 1.05), 3),
            target_yaw_delta=round(_sample_signed_band(rng, 0.30, 0.85), 3),
            box_yaw=round(rng.uniform(-0.55, 0.55), 3),
            carry_h=carry_h,
            cadence=cadence,
        )
    if regime == "short_precision_place":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(0.80, 2.00), 3),
            approach_lat=round(rng.uniform(-0.50, 0.50), 3),
            init_yaw_off=round(rng.uniform(-0.30, 0.30), 3),
            carry_d=round(rng.uniform(0.35, 0.95), 3),
            carry_lat=round(rng.uniform(-0.45, 0.45), 3),
            target_yaw_delta=round(rng.uniform(-0.40, 0.40), 3),
            box_yaw=round(rng.uniform(-0.50, 0.50), 3),
            carry_h=carry_h,
            cadence=cadence,
        )
    # close_push_recovery
    return dict(
        regime=regime,
        approach_d=round(rng.uniform(0.65, 1.15), 3),
        approach_lat=round(_sample_signed_band(rng, 0.15, 0.45), 3),
        init_yaw_off=round(rng.uniform(-0.45, 0.45), 3),
        carry_d=round(rng.uniform(0.80, 2.00), 3),
        carry_lat=round(rng.uniform(-0.75, 0.75), 3),
        target_yaw_delta=round(rng.uniform(-0.50, 0.50), 3),
        box_yaw=round(rng.uniform(-0.50, 0.50), 3),
        carry_h=carry_h,
        cadence=cadence,
    )


def _clip_result_entry(
    clip: Any,
    job: dict[str, Any],
    *,
    clip_name: str,
    scenario_suffix: str,
    box_yaw: float,
    mirrored: bool,
    mirror_source_clip: str | None = None,
) -> dict[str, Any]:
    sign = -1.0 if mirrored else 1.0
    init_yaw = box_yaw + sign * float(job.get("init_yaw_off", 0.0))
    tgt_yaw = box_yaw + sign * float(job.get("target_yaw_delta", 0.0))
    return {
        "split": job["split"],
        "clip_record": {
            "clip_name": clip_name,
            "split": job["split"],
            "subject": job["sub"],
            "parent_id": clip.parent_id,
            "regime": job.get("regime", "nominal"),
            "num_frames": len(clip.joint_pos),
            "feasible_ratio": round(clip.feasible_ratio, 4),
            "approach_dist_m": job["approach_d"],
            "approach_lateral_m": round(sign * float(job.get("approach_lat", 0.0)), 3),
            "robot_init_yaw_offset_rad": round(sign * float(job.get("init_yaw_off", 0.0)), 3),
            "carry_dist_m": job["carry_d"],
            "carry_lateral_m": round(sign * float(job["carry_lat"]), 3),
            "target_yaw_delta_rad": round(sign * float(job.get("target_yaw_delta", 0.0)), 3),
            "mirrored": mirrored,
            "mirror_source_clip": mirror_source_clip,
            "box_face_flip": False,
            "fixed_target_pos": list(clip.fixed_target_pos),
        },
        "ref_scenario": (
            ScenarioSpec(
                scenario_id=f"{job['split']}_ref_{job['idx']:04d}{scenario_suffix}",
                split=f"{job['split']}_reference",
                mode="reference",
                clip_name=clip_name,
                robot_start_pos=clip.body_pos_w[0][0],
                robot_start_yaw=init_yaw,
                box_start_pos=clip.obj_pos_w[0],
                box_start_yaw=box_yaw,
                target_pos=clip.fixed_target_pos,
                target_yaw=tgt_yaw,
                approach_dist_m=job["approach_d"],
                carry_dist_m=job["carry_d"],
                seed=job["seed"],
                parent_id=clip.parent_id,
            ).to_dict()
            if job["split"] in ("train", "val")
            else None
        ),
    }


def _build_one_clip_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker entrypoint for deterministic parallel clip synthesis, DiPLO mirror & export."""
    box_spec = BoxSpec.from_dict(job["box_spec"])
    src_prior = None
    parent_id = job["parent_id"]
    if job["archive_path"]:
        try:
            parsed = parse_omniretarget_qpos(job["archive_path"])
            src_prior = [float(x) for x in parsed["joint_pos"][0]]
            parent_id = Path(job["archive_path"]).stem
        except Exception:
            src_prior = None

    clip = synthesize_full_cycle_carrybox_clip(
        clip_name=job["clip_name"],
        box_spec=box_spec,
        split=job["split"],
        parent_id=parent_id,
        approach_dist_m=job["approach_d"],
        carry_dist_m=job["carry_d"],
        carry_lateral_m=job["carry_lat"],
        carry_height_m=job["carry_h"],
        box_yaw_rad=job["box_yaw"],
        seed=job["seed"],
        source_joint_prior=src_prior,
        approach_lateral_m=float(job.get("approach_lat", 0.0)),
        robot_init_yaw_offset_rad=float(job.get("init_yaw_off", 0.0)),
        target_yaw_delta_rad=float(job.get("target_yaw_delta", 0.0)),
        step_cadence_scale=float(job.get("cadence", 1.0)),
        regime=str(job.get("regime", "nominal")),
    )
    clip.metadata["mirrored"] = False
    clip.metadata["box_face_flip"] = False
    compressed = bool(job.get("compressed", False))

    if not job["no_export_arrays"]:
        export_motion_clip(clip, Path(job["clip_parent_dir"]) / job["clip_name"], compressed=compressed)

    entries = [
        _clip_result_entry(
            clip,
            job,
            clip_name=job["clip_name"],
            scenario_suffix="",
            box_yaw=job["box_yaw"],
            mirrored=False,
        )
    ]

    if job.get("mirror_clip_name"):
        m_name = str(job["mirror_clip_name"])
        m_clip = mirror_synthesized_clip(clip, new_clip_name=m_name)
        if not job["no_export_arrays"]:
            export_motion_clip(m_clip, Path(job["clip_parent_dir"]) / m_name, compressed=compressed)
        entries.append(
            _clip_result_entry(
                m_clip,
                job,
                clip_name=m_name,
                scenario_suffix="_mirror",
                box_yaw=-job["box_yaw"],
                mirrored=True,
                mirror_source_clip=job["clip_name"],
            )
        )

    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Unified CarryBox v3/v4/v5 dataset & frozen scenarios.")
    parser.add_argument("--version", choices=["candidate", "v3", "v4", "v5"], default="v4")
    parser.add_argument("--output-dir", type=str, default="data/CarryBoxUnified", help="Output directory (default: single flat data/CarryBoxUnified).")
    parser.add_argument("--split-dirs", action="store_true", help="Optional: place clips into train/val/test subdirs instead of a single flat SUGAR folder.")
    parser.add_argument("--archive", type=str, default=None, help="Optional OmniRetarget qpos archive directory.")
    parser.add_argument("--box-spec", type=str, default=None, help="Optional calibrated box_spec.json path.")
    parser.add_argument("--calibration", type=str, default=None, help="Optional calibration_signoff.json path.")
    parser.add_argument("--lift-cycles", type=int, default=1, help="Number of lift-carry-place cycles per take.")
    parser.add_argument("--grasp-candidate", type=str, default="bilateral_y_palm")
    parser.add_argument("--drive-trace", type=str, default=None, help="Optional drive-trace metadata directory.")
    parser.add_argument("--hold-dir", type=str, default=None, help="Optional hold-test verification directory.")
    parser.add_argument("--num-train", type=int, default=None, help="Base train clips before mirror (default: 58 for v4, 500 for v5 -> 1000 train).")
    parser.add_argument("--num-val", type=int, default=None, help="Base val clips before mirror (default: 12 for v4, 60 for v5 -> 120 val).")
    parser.add_argument("--num-test", type=int, default=None, help="Base test clips before mirror (default: 7 for v4, 40 for v5 -> 80 test).")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--compressed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write compressed .npz files (default: True for v5, False for v3/v4).",
    )
    parser.add_argument(
        "--mirror-splits",
        type=str,
        default="all",
        help="DiPLO bilateral XZ-plane mirror augmentation (no box face flipping): 'all', 'none', or comma-separated splits (e.g. 'train,val').",
    )
    parser.add_argument("--no-mirror-augment", action="store_true", help="Disable DiPLO bilateral mirror augmentation.")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="Parallel worker processes.")
    parser.add_argument("--no-export-arrays", action="store_true", help="Skip numpy/pkl clip writing (metadata-only smoke).")
    args = parser.parse_args()

    is_v5 = args.version == "v5"
    num_train = int(args.num_train) if args.num_train is not None else (500 if is_v5 else 58)
    num_val = int(args.num_val) if args.num_val is not None else (60 if is_v5 else 12)
    num_test = int(args.num_test) if args.num_test is not None else (40 if is_v5 else 7)
    use_compressed = bool(is_v5) if args.compressed is None else bool(args.compressed)

    if args.no_mirror_augment or args.mirror_splits.strip().lower() == "none":
        mirror_splits: set[str] = set()
    elif args.mirror_splits.strip().lower() == "all":
        mirror_splits = {"train", "val", "test"}
    else:
        mirror_splits = {s.strip().lower() for s in args.mirror_splits.split(",") if s.strip()}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    box_spec = BoxSpec.load(args.box_spec) if args.box_spec else BoxSpec.default_carrybox()
    box_spec_path = box_spec.save(out_dir / "box_spec.json")

    cal_info = _check_calibration_signoff(Path(args.calibration) if args.calibration else None, box_spec)
    # Only promote training_candidate=True for v3/v4/v5 when calibration signoff passed
    training_candidate = bool(args.version in ("v3", "v4", "v5") and cal_info["passed"])

    # Discover optional OmniRetarget archive clips
    archive_clips: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    if args.archive:
        arch = Path(args.archive)
        if arch.is_dir():
            for fp in sorted(list(arch.rglob("*.npz")) + list(arch.rglob("*.pkl"))):
                split = infer_subject_split(fp.stem)
                archive_clips[split].append(fp)

    split_targets = {"train": num_train, "val": num_val, "test": num_test}
    total_expected = sum(cnt * (2 if sp in mirror_splits else 1) for sp, cnt in split_targets.items())
    idx_width = 4 if total_expected >= 1000 else 3

    rng = random.Random(args.seed)
    clip_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    ref_scenarios: dict[str, list[ScenarioSpec]] = {"train": [], "val": []}

    # Pre-sample all clip specs deterministically on the main process before parallel synthesis
    jobs: list[dict[str, Any]] = []
    box_spec_dict = box_spec.to_dict()
    global_idx = 0
    src_counter = 0
    for split, count in split_targets.items():
        if args.split_dirs:
            parent_dir = out_dir / split
            parent_dir.mkdir(parents=True, exist_ok=True)
        else:
            parent_dir = out_dir
        subjects = SUBJECT_SPLITS[split]
        do_mirror = split in mirror_splits
        for idx in range(count):
            sub = subjects[idx % len(subjects)]
            if args.split_dirs:
                clip_name = f"data_{idx:0{idx_width}d}_{sub}_carrybox_{args.version}"
                mirror_clip_name = f"data_{idx:0{idx_width}d}_{sub}_carrybox_{args.version}_mirror" if do_mirror else None
            else:
                clip_name = f"data_{global_idx:0{idx_width}d}"
                global_idx += 1
                if do_mirror:
                    mirror_clip_name = f"data_{global_idx:0{idx_width}d}"
                    global_idx += 1
                else:
                    mirror_clip_name = None

            if is_v5:
                params = _sample_v5_clip_params(idx, rng)
            else:
                params = dict(
                    regime="nominal",
                    approach_d=round(rng.uniform(1.0, 2.5), 3),
                    approach_lat=0.0,
                    init_yaw_off=0.0,
                    carry_d=round(rng.uniform(1.0, 2.2), 3),
                    carry_lat=round(rng.uniform(-0.45, 0.45), 3),
                    target_yaw_delta=0.0,
                    box_yaw=round(rng.uniform(-0.25, 0.25), 3),
                    carry_h=round(rng.uniform(0.66, 0.78), 3),
                    cadence=1.0,
                )

            jobs.append(
                {
                    "split": split,
                    "clip_parent_dir": str(parent_dir),
                    "idx": idx,
                    "sub": sub,
                    "clip_name": clip_name,
                    "mirror_clip_name": mirror_clip_name,
                    "parent_id": f"{sub}_clip_{idx:04d}",
                    "archive_path": str(archive_clips[split][idx]) if idx < len(archive_clips[split]) else None,
                    **params,
                    "seed": args.seed + src_counter * 13,
                    "box_spec": box_spec_dict,
                    "compressed": use_compressed,
                    "no_export_arrays": bool(args.no_export_arrays),
                }
            )
            src_counter += 1

    workers = max(1, int(args.workers))
    if workers == 1 or len(jobs) <= 2:
        grouped_results = [_build_one_clip_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            grouped_results = list(pool.map(_build_one_clip_job, jobs))

    for res_group in grouped_results:
        for res in res_group:
            sp = res["split"]
            clip_records[sp].append(res["clip_record"])
            if res["ref_scenario"] is not None:
                ref_scenarios[sp].append(ScenarioSpec.from_dict(res["ref_scenario"]))

    # Save frozen scenario registries
    ScenarioRegistry("train_reference", box_spec.sha256(), ref_scenarios["train"]).save(out_dir / "train_reference.json")
    ScenarioRegistry("val_reference", box_spec.sha256(), ref_scenarios["val"]).save(out_dir / "val_reference.json")
    build_default_autonomous_scenarios(
        box_spec, "val_autonomous", [c["clip_name"] for c in clip_records["val"]], seed=args.seed + 1000
    ).save(out_dir / "val_autonomous.json")
    build_default_autonomous_scenarios(
        box_spec, "test_autonomous", [c["clip_name"] for c in clip_records["test"]], seed=args.seed + 2000
    ).save(out_dir / "test_autonomous.json")

    dr_table = generate_stratified_dr_table(box_spec, num_samples=24, seed=args.seed)
    dr_path = save_stratified_dr_table(dr_table, out_dir / "stratified_dr.json")

    # Verify zero subject overlap across train / val / test
    train_subs = {c["subject"] for c in clip_records["train"]}
    val_subs = {c["subject"] for c in clip_records["val"]}
    test_subs = {c["subject"] for c in clip_records["test"]}
    if (train_subs & val_subs) or (train_subs & test_subs) or (val_subs & test_subs):
        raise RuntimeError("Subject leakage detected across train/val/test splits!")

    regime_counts: dict[str, int] = {}
    for sp_list in clip_records.values():
        for rec in sp_list:
            rg = str(rec.get("regime", "nominal"))
            regime_counts[rg] = regime_counts.get(rg, 0) + 1

    manifest = {
        "schema_version": "unified_carrybox_manifest_v1",
        "version": args.version,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "training_candidate": training_candidate,
        "compressed_npz": use_compressed,
        "regime_counts": regime_counts,
        "mirror_augmentation": {
            "enabled": bool(mirror_splits),
            "method": "diplo_xz_plane_bilateral_mirror",
            "mirror_splits": sorted(list(mirror_splits)),
            "box_face_flip": False,
        },
        "box_spec_path": str(box_spec_path),
        "box_spec_sha256": box_spec.sha256(),
        "calibration": cal_info,
        "lift_cycles": int(args.lift_cycles),
        "grasp_candidate": args.grasp_candidate,
        "drive_trace": args.drive_trace,
        "hold_dir": args.hold_dir,
        "stratified_dr_path": str(dr_path),
        "stratified_dr_sha256": dr_table["sha256"],
        "split_counts": {k: len(v) for k, v in clip_records.items()},
        "subject_splits": {k: sorted(list(v)) for k, v in SUBJECT_SPLITS.items()},
        "subject_disjoint_verified": True,
        "clips": clip_records,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"[CarryBoxUnified] Built {args.version} at {out_dir} | "
        f"counts={manifest['split_counts']} | training_candidate={training_candidate}"
    )


if __name__ == "__main__":
    main()
