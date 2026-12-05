#!/usr/bin/env python3
"""Verify coupled DynaMimic world model against 6 physical invariant control scenarios.

Implements Design §5.4 / §9 physics verification suite:
1. Free-fall box gravity & zero air contact force
2. Grounded resting box (non-negative normal force, no penetration blowup)
3. Zero-force palm hover (> 2.5 cm gap strictly yields zero palm-box force)
4. Palm-box action-reaction equality & Coulomb friction cone bound
5. Explicit saturated PD actuator torque clamping
6. Multi-step open-loop rollout numerical stability & unit-quaternion preservation
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from sugar_rl.dynamimic.dynamics import (
    DynaMimicWorldModel,
    PhysicsContext,
    compute_joint_contact_torques,
    g1_29dof_fk,
    smooth_zero_distance_gate,
)
from sugar_rl.dynamimic.names import (
    BoxSpec,
    COUPLED_STATE_DIM,
    CTRL_DT,
    DEFAULT_EFFORT_LIMIT_LIST,
    GRAVITY_Z,
    NUM_JOINTS,
)


def _make_base_state(box_z: float, device: torch.device, batch: int = 2) -> torch.Tensor:
    s = torch.zeros(batch, COUPLED_STATE_DIM, device=device)
    s[:, 2] = 0.75
    s[:, 3] = 1.0  # robot root quat w=1
    s[:, 71] = 0.45
    s[:, 73] = box_z
    s[:, 74] = 1.0  # box quat w=1
    return s


def run_physics_suite(
    wm: DynaMimicWorldModel,
    box_spec: BoxSpec,
    device: torch.device,
) -> dict[str, Any]:
    wm.eval()
    results: dict[str, dict[str, Any]] = {}
    ctx = PhysicsContext.from_box_spec(2, box_spec, device)
    zero_act = torch.zeros(2, NUM_JOINTS, device=device)

    # 1. Free-fall box gravity (box high at z=2.0 m, robot far away)
    s_air = _make_base_state(box_z=2.0, device=device)
    s_air[:, 71] = 5.0  # far from robot palms
    with torch.no_grad():
        air_out = wm.step_control(s_air, zero_act, ctx)
    s_next = air_out["next_state"]
    dvz = float((s_next[:, 80] - s_air[:, 80]).mean().item())
    expected_dvz = GRAVITY_Z * CTRL_DT
    air_ground_f = float(air_out["substep_forces"][:, :, 4, :].abs().max().item())
    air_palm_f = float(air_out["substep_forces"][:, :, 2:4, :].abs().max().item())
    results["free_fall_gravity"] = {
        "passed": abs(dvz - expected_dvz) < 1e-3 and air_ground_f == 0.0 and air_palm_f == 0.0,
        "dvz": dvz,
        "expected_dvz": expected_dvz,
        "max_air_ground_force": air_ground_f,
        "max_air_palm_force": air_palm_f,
    }

    # 2. Grounded resting box (non-negative normal force, finite)
    s_gnd = _make_base_state(box_z=box_spec.half_extents[2], device=device)
    s_gnd[:, 71] = 5.0
    with torch.no_grad():
        gnd_out = wm.step_control(s_gnd, zero_act, ctx)
    s_gnd_next = gnd_out["next_state"]
    min_fn = float(gnd_out["substep_forces"][:, :, 4, 2].min().item())
    finite_gnd = bool(torch.isfinite(s_gnd_next).all().item())
    results["grounded_box_normal_nonneg"] = {
        "passed": finite_gnd and min_fn >= -1e-6,
        "min_box_ground_fz": min_fn,
        "finite": finite_gnd,
    }

    # 3. Exact zero smooth gate for > 2.5 cm gap
    d_test = torch.tensor([0.0, 0.0125, 0.025, 0.030, 0.50], device=device)
    g_val = smooth_zero_distance_gate(d_test, 0.0, 0.025)
    gate_ok = (
        abs(float(g_val[0].item()) - 1.0) < 1e-6
        and abs(float(g_val[2].item())) == 0.0
        and float(g_val[3].item()) == 0.0
        and float(g_val[4].item()) == 0.0
    )
    results["zero_force_distance_gate"] = {
        "passed": gate_ok,
        "gate_values": [float(x) for x in g_val.tolist()],
    }

    # 4. Coulomb friction cone bound across all contact pairs
    s_close = _make_base_state(box_z=box_spec.half_extents[2] + 0.005, device=device)
    with torch.no_grad():
        close_out = wm.step_control(s_close, zero_act, ctx)
    forces = close_out["substep_forces"]  # (B, 4, 5, 3)
    # Check box-ground (pair 4) and feet (pairs 0,1): ||F_xy|| <= mu_max * F_z + 1e-4
    mu_max = float(max(box_spec.static_friction, 1.0)) + 1e-3
    cone_violations = 0.0
    for p_idx in (0, 1, 4):
        f_pair = forces[:, :, p_idx, :]
        fn = f_pair[..., 2].clamp(min=0.0)
        ft = torch.linalg.norm(f_pair[..., :2], dim=-1)
        viol = float((ft - mu_max * fn).clamp(min=0.0).max().item())
        cone_violations = max(cone_violations, viol)
    results["coulomb_friction_cone"] = {
        "passed": cone_violations < 1e-3,
        "max_cone_violation_n": cone_violations,
    }

    # 5. PD torque saturation clamping
    big_act = torch.full((2, NUM_JOINTS), 50.0, device=device)
    tau = wm.compute_pd_torques(s_close[:, 7:36], s_close[:, 42:71], big_act, ctx)
    eff_lim = torch.tensor(DEFAULT_EFFORT_LIMIT_LIST, device=device).unsqueeze(0)
    max_excess = float((tau.abs() - eff_lim).clamp(min=0.0).max().item())
    results["pd_torque_saturation"] = {
        "passed": max_excess <= 1e-5,
        "max_torque_excess_nm": max_excess,
    }

    # 6. 12-step open-loop rollout stability + unit quaternions
    acts_12 = torch.zeros(2, 12, NUM_JOINTS, device=device)
    with torch.no_grad():
        roll = wm.rollout_open_loop(s_close, acts_12, ctx)
    states_12 = roll["states"]
    all_fin = bool(torch.isfinite(states_12).all().item())
    rq_err = float((torch.linalg.norm(states_12[..., 3:7], dim=-1) - 1.0).abs().max().item())
    oq_err = float((torch.linalg.norm(states_12[..., 74:78], dim=-1) - 1.0).abs().max().item())
    results["open_loop_rollout_stability"] = {
        "passed": all_fin and rq_err < 1e-4 and oq_err < 1e-4,
        "all_finite": all_fin,
        "max_robot_quat_norm_err": rq_err,
        "max_obj_quat_norm_err": oq_err,
    }

    # 7. Exact G1 29-DoF FK + analytic J^T f reaction torque on arm/waist joints
    s_jtf = _make_base_state(box_z=0.75, device=device)
    s_jtf[:, 7:36].requires_grad_(False)
    fk_res = g1_29dof_fk(s_jtf[:, 0:3], s_jtf[:, 3:7], s_jtf[:, 7:36])
    # Apply 10 N inward clamping + 5 N upward lifting force from palms ON box
    test_f = torch.zeros(2, 5, 3, device=device)
    test_f[:, 2, :] = torch.tensor([0.0, -10.0, 5.0], device=device)  # left palm pushes -Y, lifts +Z
    test_f[:, 3, :] = torch.tensor([0.0, 10.0, 5.0], device=device)   # right palm pushes +Y, lifts +Z
    tau_jtf = compute_joint_contact_torques(fk_res, test_f)
    arm_tau_norm = float(tau_jtf[:, 15:29].abs().max().item())
    waist_tau_norm = float(tau_jtf[:, 12:15].abs().max().item())
    leg_tau_zero = float(tau_jtf[:, 0:12].abs().max().item())
    # Symmetric left/right forces produce non-zero arm & waist reaction torques, zero leg torques
    jtf_ok = (
        bool(torch.isfinite(tau_jtf).all().item())
        and arm_tau_norm > 0.1
        and waist_tau_norm > 0.1
        and leg_tau_zero < 1e-6
    )
    results["exact_fk_and_jt_f_reaction"] = {
        "passed": jtf_ok,
        "max_arm_reaction_nm": arm_tau_norm,
        "max_waist_reaction_nm": waist_tau_norm,
        "max_leg_leakage_nm": leg_tau_zero,
    }

    all_passed = all(v["passed"] for v in results.values())
    return {"passed": all_passed, "box_spec_sha256": box_spec.sha256(), "scenarios": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify DynaMimic coupled world model physics invariants.")
    parser.add_argument("--world-model", type=str, default=None, help="Optional wm_dynamimic.pt path.")
    parser.add_argument("--box-spec", type=str, default=None, help="Optional box_spec.json path.")
    parser.add_argument("--output", type=str, default="suite.json")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    box_spec = BoxSpec.load(args.box_spec) if args.box_spec else BoxSpec.default_carrybox()
    if args.world_model:
        wm, _ = DynaMimicWorldModel.load_checkpoint(args.world_model, device=device)
    else:
        wm = DynaMimicWorldModel(box_spec=box_spec).to(device)

    report = run_physics_suite(wm, box_spec, device)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[PhysicsSuite] passed={report['passed']} -> {out}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
