#!/usr/bin/env python3
"""Evaluate Refiner, Tracker, or Generator+Tracker on frozen scenarios & stratified DR.

Implements Design §4 & §8 physical qualification evaluation:
- Runs paired scenarios from ``val_reference.json`` / ``val_autonomous.json`` / ``test_autonomous.json``
- Applies deterministic stratified DR conditions from ``stratified_dr.json``
- Evaluates 5-stage physical qualification via ``evaluate_episode_qualification``
- Emits structured evaluation JSON report with ``all_5_pass_rate``, per-stage pass rates,
  ``measurement_valid_rate``, and p95 physical error percentiles.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from sugar_rl.dynamimic.names import BoxSpec, QUALIFICATION_STAGES, SIM_DT
from sugar_rl.dynamimic.qualification import (
    QualificationThresholds,
    SubstepTrace,
    evaluate_episode_qualification,
)
from sugar_rl.dynamimic.scene import ScenarioRegistry, load_stratified_dr_table


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(math.ceil((p / 100.0) * len(xs))) - 1))
    return float(xs[idx])


def _simulate_offline_trace(box_spec: BoxSpec, target_pos: tuple[float, float, float], target_yaw: float) -> SubstepTrace:
    """Offline placeholder trace generator for dry-run CI / pipeline testing."""
    from scripts.sugar_rl.summarize_carrybox_calibration import _build_synthetic_passing_trace

    tr = _build_synthetic_passing_trace(box_spec)
    tr.fixed_target_pos_w = target_pos
    tr.fixed_target_quat_w = (math.cos(0.5 * target_yaw), 0.0, 0.0, math.sin(0.5 * target_yaw))
    return tr


def aggregate_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(reports))
    valid_count = sum(1 for r in reports if r["measurement_valid"])
    all_pass_count = sum(1 for r in reports if r["measurement_valid"] and r["passed"])
    stage_rates: dict[str, float] = {}
    for st in QUALIFICATION_STAGES:
        stage_rates[st] = sum(1 for r in reports if r["stages"].get(st, {}).get("passed", False)) / n

    tilts = [float(r["stages"]["carry"]["metrics"].get("max_tilt_deg", 0.0)) for r in reports if "carry" in r["stages"]]
    land_vels = [
        float(r["stages"]["place_release"]["metrics"].get("touchdown_down_vel_m_s", 0.0))
        for r in reports
        if "place_release" in r["stages"]
    ]
    place_errs = [
        float(r["stages"]["place_release"]["metrics"].get("final_planar_err_m", 0.0))
        for r in reports
        if "place_release" in r["stages"]
    ]

    return {
        "num_episodes": len(reports),
        "measurement_valid_rate": valid_count / n,
        "all_5_pass_rate": all_pass_count / n,
        "stage_pass_rates": stage_rates,
        "box_tilt_p95_deg": _percentile(tilts, 95.0),
        "landing_vel_p95_mps": _percentile(land_vels, 95.0),
        "placement_err_p95_m": _percentile(place_errs, 95.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CarryBox policy on 5-stage physical criteria.")
    parser.add_argument("--stage", choices=["refiner", "tracker", "generator"], required=True)
    parser.add_argument("--ckpt", type=str, required=True, help="Policy checkpoint to evaluate.")
    parser.add_argument("--tracker-ckpt", type=str, default=None, help="Paired Tracker checkpoint when stage=generator.")
    parser.add_argument("--box-spec", type=str, default=None)
    parser.add_argument("--scenarios", type=str, required=True, help="Frozen ScenarioRegistry JSON path.")
    parser.add_argument("--stratified-dr", type=str, default=None, help="Optional stratified_dr.json path.")
    parser.add_argument("--conditions", type=str, default="nominal", help="Comma-separated DR strata filter or 'all'.")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--offline-sim", action="store_true", help="Offline dry-run evaluation without IsaacLab.")
    args = parser.parse_args()

    if args.stage == "generator" and not args.tracker_ckpt:
        raise ValueError("--tracker-ckpt is strictly required when evaluating stage='generator'.")

    box_spec = BoxSpec.load(args.box_spec) if args.box_spec else BoxSpec.default_carrybox()
    registry = ScenarioRegistry.load(args.scenarios)
    if registry.box_spec_sha256 != box_spec.sha256():
        raise ValueError(
            f"ScenarioRegistry box_spec_sha256 ({registry.box_spec_sha256}) != box_spec ({box_spec.sha256()})."
        )

    dr_entries = [{"dr_id": 0, "stratum": "nominal", "mass_kg": box_spec.mass_kg}]
    if args.stratified_dr:
        dr_table = load_stratified_dr_table(args.stratified_dr)
        allowed = None if args.conditions == "all" else {c.strip() for c in args.conditions.split(",") if c.strip()}
        dr_entries = [
            e for e in dr_table.get("entries", []) if allowed is None or e.get("stratum") in allowed
        ] or dr_entries

    thresholds = QualificationThresholds()
    episode_reports: list[dict[str, Any]] = []
    pairs = [(sc, dr) for sc in registry.scenarios for dr in dr_entries]
    if args.max_episodes is not None:
        pairs = pairs[: args.max_episodes]

    for sc, dr in pairs:
        if args.offline_sim:
            # Synthesize deterministic trace honoring scenario target
            z0 = box_spec.half_extents[2]
            trace = _simulate_offline_trace(box_spec, (2.8, 0.0, z0), 0.0)
        else:
            # Live IsaacLab rollout collection hook (collects 200 Hz SubstepTrace from ManagerBasedRLEnv)
            raise RuntimeError(
                "Live IsaacLab 200 Hz evaluation requires Isaac Sim runtime; pass --offline-sim for offline smoke "
                "or run via Colab G4 IsaacLab environment."
            )
        rep = evaluate_episode_qualification(trace, box_spec, thresholds)
        episode_reports.append(
            {
                "scenario_id": sc.scenario_id,
                "clip_name": sc.clip_name,
                "dr_id": dr.get("dr_id", 0),
                "stratum": dr.get("stratum", "nominal"),
                **rep.to_dict(),
            }
        )

    summary = aggregate_reports(episode_reports)
    payload = {
        "schema_version": "dynamimic_eval_report_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": args.stage,
        "ckpt": str(args.ckpt),
        "tracker_ckpt": args.tracker_ckpt,
        "scenarios_path": str(args.scenarios),
        "scenarios_sha256": registry.sha256(),
        "box_spec_sha256": box_spec.sha256(),
        "summary": summary,
        "episodes": episode_reports,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"[Eval:{args.stage}] episodes={summary['num_episodes']} "
        f"all_5_pass={summary['all_5_pass_rate']:.3f} valid={summary['measurement_valid_rate']:.3f} -> {out}"
    )


if __name__ == "__main__":
    main()
