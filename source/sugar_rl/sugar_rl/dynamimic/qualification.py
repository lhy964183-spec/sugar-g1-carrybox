"""Five-stage physical CarryBox qualification scorer and phase-structured control rewards.

Implements Section 4 of ``dynamimic_g1_carrybox_optimization_design.md`` and Section 7.2 of
``dynamimic_g1_carrybox_colab_mujoco_full_plan.md`` at 200 Hz substep granularity (0.005 s).
Zero ``isaaclab``/``omni`` imports so the exact same scorer runs identically in IsaacLab and MuJoCo.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from sugar_rl.dynamimic.names import (
    BoxSpec,
    GRAVITY_Z,
    QUALIFICATION_STAGES,
    SIM_DT,
    box_tilt_rad_py,
    box_yaw_rad_py,
    quat_apply_inv_py,
    quat_apply_py,
    quat_to_rotmat_py,
    wrap_angle_rad,
)


@dataclass
class QualificationThresholds:
    """First-round thresholds for the 5-stage physical qualification protocol (Section 4)."""

    # Global / measurement validity
    ground_height_m: float = 0.0
    max_geometric_resolution_m: float = 0.002
    robot_min_pelvis_height_m: float = 0.35
    robot_max_pelvis_tilt_deg: float = 55.0

    # Stage 1: Approach
    initial_box_tilt_max_deg: float = 1.0
    initial_robot_box_dist_min_m: float = 0.80
    approach_net_progress_min_m: float = 0.50
    approach_lateral_offset_max_m: float = 0.03
    approach_heading_err_max_deg: float = 4.0
    approach_reach_min_m: float = 0.25
    approach_reach_max_m: float = 0.85
    approach_box_disturb_max_m: float = 0.015
    foot_contact_force_thresh_n: float = 15.0

    # Stage 2: Bilateral symmetric grasp
    grasp_contact_sync_max_s: float = 0.10
    grasp_min_inward_force_n: float = 8.0
    grasp_hold_min_s: float = 0.15
    grasp_box_horiz_shift_max_m: float = 0.01
    grasp_box_yaw_delta_max_deg: float = 2.0
    grasp_box_tilt_delta_max_deg: float = 2.0
    grasp_mirror_err_max_m: float = 0.005
    grasp_palm_normal_err_max_deg: float = 5.0
    grasp_gap_max_m: float = 0.002
    grasp_penetration_max_m: float = 0.002

    # Stage 3: Level lift
    lift_clearance_min_m: float = 0.10
    lift_clearance_hold_min_s: float = 0.20
    lift_tilt_max_deg: float = 5.0
    lift_palm_height_diff_max_m: float = 0.015
    box_floor_contact_thresh_n: float = 0.5

    # Stage 4: Level loaded carry
    carry_min_net_disp_m: float = 0.50
    carry_tilt_max_deg: float = 5.0
    carry_tilt_p95_max_deg: float = 3.0
    carry_horiz_ang_vel_max_rad_s: float = 0.35

    # Stage 5: Gentle placement & release
    place_descent_tilt_max_deg: float = 5.0
    place_touchdown_down_vel_max_m_s: float = 0.08
    place_landing_tilt_max_deg: float = 3.0
    place_impact_window_substeps: int = 10  # 50 ms at 200 Hz
    place_peak_force_ratio_max: float = 3.5  # peak F_z / (m g)
    place_excess_impulse_ratio_max: float = 0.15  # (integral max(F_z - mg, 0) dt) / (m g * 0.05s)
    release_palm_retreat_min_m: float = 0.03
    rest_window_min_s: float = 0.50
    rest_tilt_max_deg: float = 1.0
    rest_slip_max_m: float = 0.01
    rest_lin_vel_max_m_s: float = 0.03
    rest_ang_vel_max_rad_s: float = 0.10
    final_planar_err_max_m: float = 0.05
    final_yaw_err_max_deg: float = 10.0
    check_final_yaw: bool = False
    forbidden_contact_thresh_n: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SubstepTrace:
    """Continuous 200 Hz physical rollout trace shared across PhysX and MuJoCo (Plan Section 7.2)."""

    # [N, 84]: robot q (36), robot v (35), box x (7), box v (6)
    state: list[list[float]]
    # [N, 5, 3]: world-frame paired contact forces (lf_g, rf_g, lp_box, rp_box, box_g)
    pairs: list[list[list[float]]]
    left_palm_pos_w: list[list[float]]
    left_palm_quat_w: list[list[float]]
    right_palm_pos_w: list[list[float]]
    right_palm_quat_w: list[list[float]]
    left_foot_pos_w: list[list[float]]
    right_foot_pos_w: list[list[float]]
    forbidden_nonpalm_box_n: list[float]
    forbidden_nonfeet_ground_n: list[float]
    fixed_target_pos_w: tuple[float, float, float]
    fixed_target_quat_w: tuple[float, float, float, float] | None = None
    mass_kg: float = 0.75
    dt: float = SIM_DT
    backend: str = "physx"
    scenario_id: str = ""
    parent_id: str = ""
    split: str = ""
    # [N, 7]: validity flags for (state, lf_g, rf_g, lp_box, rp_box, box_g, forbidden)
    valid_flags: list[list[bool]] | None = None
    geometric_resolution_m: float = 0.001
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StageResult:
    stage: str
    passed: bool
    start_substep: int | None = None
    end_substep: int | None = None
    failure_substep: int | None = None
    failure_reason: str = ""
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class QualificationReport:
    passed: bool
    measurement_valid: bool
    invalid_reason: str
    reached_stage: str
    failure_stage: str | None
    failure_substep: int | None
    failure_time_s: float | None
    failure_reason: str
    backend: str
    scenario_id: str
    parent_id: str
    num_substeps: int
    stages: dict[str, StageResult] = field(default_factory=dict)
    summary_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "measurement_valid": self.measurement_valid,
            "invalid_reason": self.invalid_reason,
            "reached_stage": self.reached_stage,
            "failure_stage": self.failure_stage,
            "failure_substep": self.failure_substep,
            "failure_time_s": self.failure_time_s,
            "failure_reason": self.failure_reason,
            "backend": self.backend,
            "scenario_id": self.scenario_id,
            "parent_id": self.parent_id,
            "num_substeps": self.num_substeps,
            "stages": {k: asdict(v) for k, v in self.stages.items()},
            "summary_metrics": dict(self.summary_metrics),
        }


def _norm3(v: Sequence[float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _norm2(dx: float, dy: float) -> float:
    return math.sqrt(dx * dx + dy * dy)


def _cross3(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return float(s[idx])


def _box_min_corner_z(box_pos: Sequence[float], box_quat: Sequence[float], box_spec: BoxSpec) -> float:
    min_z = float("inf")
    for c in box_spec.local_corners():
        cw = quat_apply_py(box_quat, c)
        z = box_pos[2] + cw[2]
        if z < min_z:
            min_z = z
    return min_z


def _palm_inward_normal_force(
    force_w: Sequence[float], box_quat: Sequence[float], side: str
) -> float:
    """Project world contact force acting on the box into the inward face normal.

    Left palm pushes the +Y face toward -Y (so force on box along -Y is positive inward pressure).
    Right palm pushes the -Y face toward +Y (so force on box along +Y is positive inward pressure).
    """
    f_b = quat_apply_inv_py(box_quat, force_w)
    if side == "left":
        return max(0.0, -f_b[1])
    return max(0.0, f_b[1])


def _palm_surface_metrics(
    palm_pos_w: Sequence[float],
    palm_quat_w: Sequence[float],
    box_pos_w: Sequence[float],
    box_quat_w: Sequence[float],
    box_spec: BoxSpec,
    side: str,
) -> tuple[tuple[float, float, float], float, float, float]:
    """Return ``(palm_pos_b, gap_m, penetration_m, normal_err_deg)`` in canonical box frame."""
    rel_w = (palm_pos_w[0] - box_pos_w[0], palm_pos_w[1] - box_pos_w[1], palm_pos_w[2] - box_pos_w[2])
    p_b = quat_apply_inv_py(box_quat_w, rel_w)
    hy = box_spec.half_extents_m[1]
    if side == "left":
        signed_dist = p_b[1] - hy
        expected_normal_b = (0.0, -1.0, 0.0)
        local_n = box_spec.palm_patch.left_normal_local
    else:
        signed_dist = -hy - p_b[1]
        expected_normal_b = (0.0, 1.0, 0.0)
        local_n = box_spec.palm_patch.right_normal_local

    gap_m = max(0.0, signed_dist)
    pen_m = max(0.0, -signed_dist)

    n_w = quat_apply_py(palm_quat_w, local_n)
    n_b = quat_apply_inv_py(box_quat_w, n_w)
    dot = max(-1.0, min(1.0, n_b[0] * expected_normal_b[0] + n_b[1] * expected_normal_b[1] + n_b[2] * expected_normal_b[2]))
    normal_err_deg = math.degrees(math.acos(dot))
    return p_b, gap_m, pen_m, normal_err_deg


def evaluate_episode_qualification(
    trace: SubstepTrace,
    box_spec: BoxSpec,
    thresholds: QualificationThresholds | None = None,
) -> QualificationReport:
    """Evaluate a continuous 200 Hz rollout against all five CarryBox qualification stages."""
    th = thresholds or QualificationThresholds()
    N = len(trace.state)
    dt = float(trace.dt)
    mg = float(trace.mass_kg) * abs(GRAVITY_Z)

    def _fail(
        stage: str,
        substep: int | None,
        reason: str,
        stages: dict[str, StageResult],
        summary: dict[str, float],
        measurement_valid: bool = True,
        invalid_reason: str = "",
    ) -> QualificationReport:
        reached = "none"
        for sname in QUALIFICATION_STAGES:
            if sname in stages and stages[sname].passed:
                reached = sname
        return QualificationReport(
            passed=False,
            measurement_valid=measurement_valid,
            invalid_reason=invalid_reason,
            reached_stage=reached,
            failure_stage=stage,
            failure_substep=substep,
            failure_time_s=(substep * dt if substep is not None else None),
            failure_reason=reason,
            backend=trace.backend,
            scenario_id=trace.scenario_id,
            parent_id=trace.parent_id,
            num_substeps=N,
            stages=stages,
            summary_metrics=summary,
        )

    stages: dict[str, StageResult] = {}
    summary: dict[str, float] = {}

    # ------------------------------------------------------------------
    # 0. Measurement validity checks (Design Section 4)
    # ------------------------------------------------------------------
    if N == 0:
        return _fail("approach", 0, "empty_trace", stages, summary, False, "empty_trace")
    if trace.geometric_resolution_m > th.max_geometric_resolution_m:
        return _fail(
            "approach",
            0,
            f"geometric_resolution_exceeded:{trace.geometric_resolution_m:.4f}m",
            stages,
            summary,
            False,
            "geometric_resolution_exceeded",
        )
    if trace.valid_flags is not None:
        for t, flags in enumerate(trace.valid_flags):
            if not all(flags):
                return _fail(
                    "approach",
                    t,
                    f"invalid_sensor_flags_at_substep_{t}",
                    stages,
                    summary,
                    False,
                    "invalid_sensor_flags",
                )

    # Pre-extract arrays at 200 Hz
    robot_pos = [s[0:3] for s in trace.state]
    robot_quat = [s[3:7] for s in trace.state]
    box_pos = [s[71:74] for s in trace.state]
    box_quat = [s[74:78] for s in trace.state]
    box_lin_vel = [s[78:81] for s in trace.state]
    box_ang_vel_b = [s[81:84] for s in trace.state]

    box_tilt_deg = [math.degrees(box_tilt_rad_py(q)) for q in box_quat]
    box_yaw_rad = [box_yaw_rad_py(q) for q in box_quat]
    box_clearance = [_box_min_corner_z(box_pos[t], box_quat[t], box_spec) - th.ground_height_m for t in range(N)]

    lf_force = [_norm3(trace.pairs[t][0]) for t in range(N)]
    rf_force = [_norm3(trace.pairs[t][1]) for t in range(N)]
    lp_inward = [_palm_inward_normal_force(trace.pairs[t][2], box_quat[t], "left") for t in range(N)]
    rp_inward = [_palm_inward_normal_force(trace.pairs[t][3], box_quat[t], "right") for t in range(N)]
    box_floor_z = [max(0.0, trace.pairs[t][4][2]) for t in range(N)]

    # Global fall / forbidden contact check across entire episode
    for t in range(N):
        pelvis_tilt = math.degrees(box_tilt_rad_py(robot_quat[t]))
        if robot_pos[t][2] < th.robot_min_pelvis_height_m or pelvis_tilt > th.robot_max_pelvis_tilt_deg:
            return _fail("approach", t, f"robot_fall(z={robot_pos[t][2]:.2f},tilt={pelvis_tilt:.1f}deg)", stages, summary)
        if trace.forbidden_nonfeet_ground_n[t] > th.forbidden_contact_thresh_n:
            return _fail("approach", t, f"nonfoot_ground_contact({trace.forbidden_nonfeet_ground_n[t]:.2f}N)", stages, summary)
        if trace.forbidden_nonpalm_box_n[t] > th.forbidden_contact_thresh_n:
            return _fail("approach", t, f"nonpalm_box_contact({trace.forbidden_nonpalm_box_n[t]:.2f}N)", stages, summary)

    # ------------------------------------------------------------------
    # Stage 1: Approach
    # ------------------------------------------------------------------
    init_dist = _norm2(robot_pos[0][0] - box_pos[0][0], robot_pos[0][1] - box_pos[0][1])
    summary["initial_robot_box_dist_m"] = init_dist
    summary["initial_box_tilt_deg"] = box_tilt_deg[0]

    if lp_inward[0] > 0.1 or rp_inward[0] > 0.1:
        stages["approach"] = StageResult("approach", False, 0, 0, 0, "hands_initially_touching_box")
        return _fail("approach", 0, "hands_initially_touching_box", stages, summary)
    if box_tilt_deg[0] > th.initial_box_tilt_max_deg:
        stages["approach"] = StageResult("approach", False, 0, 0, 0, f"initial_box_tilt={box_tilt_deg[0]:.2f}deg")
        return _fail("approach", 0, f"initial_box_tilt={box_tilt_deg[0]:.2f}deg", stages, summary)
    if init_dist < th.initial_robot_box_dist_min_m:
        stages["approach"] = StageResult("approach", False, 0, 0, 0, f"initial_dist={init_dist:.2f}m")
        return _fail("approach", 0, f"initial_dist={init_dist:.2f}m", stages, summary)

    first_lp = next((t for t in range(N) if lp_inward[t] >= th.grasp_min_inward_force_n * 0.25), None)
    first_rp = next((t for t in range(N) if rp_inward[t] >= th.grasp_min_inward_force_n * 0.25), None)
    if first_lp is None or first_rp is None:
        stages["approach"] = StageResult("approach", False, 0, N - 1, N - 1, "never_contacted_both_palms")
        return _fail("approach", N - 1, "never_contacted_both_palms", stages, summary)

    t_first_touch = min(first_lp, first_rp)
    # Check alternating foot support & zero premature box disturbance before t_first_touch
    saw_left_single = False
    saw_right_single = False
    max_approach_box_shift = 0.0
    for t in range(t_first_touch + 1):
        lf_on = lf_force[t] >= th.foot_contact_force_thresh_n
        rf_on = rf_force[t] >= th.foot_contact_force_thresh_n
        if lf_on and not rf_on:
            saw_left_single = True
        if rf_on and not lf_on:
            saw_right_single = True
        shift = _norm2(box_pos[t][0] - box_pos[0][0], box_pos[t][1] - box_pos[0][1])
        if shift > max_approach_box_shift:
            max_approach_box_shift = shift
        if shift > th.approach_box_disturb_max_m:
            stages["approach"] = StageResult("approach", False, 0, t, t, f"box_pushed_during_approach({shift:.3f}m)")
            return _fail("approach", t, f"box_pushed_during_approach({shift:.3f}m)", stages, summary)

    dist_at_touch = _norm2(robot_pos[t_first_touch][0] - box_pos[t_first_touch][0], robot_pos[t_first_touch][1] - box_pos[t_first_touch][1])
    net_progress = init_dist - dist_at_touch
    # Robot position in canonical box frame: should stand on -X side (x < 0, |y| <= 3 cm)
    rel_robot_b = quat_apply_inv_py(
        box_quat[t_first_touch],
        (
            robot_pos[t_first_touch][0] - box_pos[t_first_touch][0],
            robot_pos[t_first_touch][1] - box_pos[t_first_touch][1],
            robot_pos[t_first_touch][2] - box_pos[t_first_touch][2],
        ),
    )
    lateral_err = abs(rel_robot_b[1])
    robot_yaw = box_yaw_rad_py(robot_quat[t_first_touch])
    heading_err_deg = abs(math.degrees(wrap_angle_rad(robot_yaw - box_yaw_rad[t_first_touch])))

    approach_metrics = {
        "net_progress_m": net_progress,
        "lateral_err_m": lateral_err,
        "heading_err_deg": heading_err_deg,
        "stand_dist_m": dist_at_touch,
        "max_box_shift_m": max_approach_box_shift,
    }
    summary.update({f"approach_{k}": v for k, v in approach_metrics.items()})

    if not (saw_left_single and saw_right_single):
        stages["approach"] = StageResult("approach", False, 0, t_first_touch, t_first_touch, "no_alternating_foot_support", approach_metrics)
        return _fail("approach", t_first_touch, "no_alternating_foot_support", stages, summary)
    if net_progress < th.approach_net_progress_min_m:
        stages["approach"] = StageResult("approach", False, 0, t_first_touch, t_first_touch, f"net_progress={net_progress:.3f}m", approach_metrics)
        return _fail("approach", t_first_touch, f"net_progress={net_progress:.3f}m", stages, summary)
    if rel_robot_b[0] >= 0.0 or lateral_err > th.approach_lateral_offset_max_m:
        stages["approach"] = StageResult("approach", False, 0, t_first_touch, t_first_touch, f"front_alignment_failed(x={rel_robot_b[0]:.3f},y={rel_robot_b[1]:.3f})", approach_metrics)
        return _fail("approach", t_first_touch, f"front_alignment_failed(x={rel_robot_b[0]:.3f},y={rel_robot_b[1]:.3f})", stages, summary)
    if heading_err_deg > th.approach_heading_err_max_deg:
        stages["approach"] = StageResult("approach", False, 0, t_first_touch, t_first_touch, f"heading_err={heading_err_deg:.2f}deg", approach_metrics)
        return _fail("approach", t_first_touch, f"heading_err={heading_err_deg:.2f}deg", stages, summary)
    if not (th.approach_reach_min_m <= dist_at_touch <= th.approach_reach_max_m):
        stages["approach"] = StageResult("approach", False, 0, t_first_touch, t_first_touch, f"stand_dist={dist_at_touch:.3f}m", approach_metrics)
        return _fail("approach", t_first_touch, f"stand_dist={dist_at_touch:.3f}m", stages, summary)

    stages["approach"] = StageResult("approach", True, 0, t_first_touch, None, "", approach_metrics)

    # ------------------------------------------------------------------
    # Stage 2: Bilateral symmetric grasp
    # ------------------------------------------------------------------
    sync_dt = abs(first_lp - first_rp) * dt
    hold_steps_req = max(1, int(round(th.grasp_hold_min_s / dt)))
    consec_bilateral = 0
    t_grasp_est = None
    for t in range(t_first_touch, N):
        if lp_inward[t] >= th.grasp_min_inward_force_n and rp_inward[t] >= th.grasp_min_inward_force_n:
            consec_bilateral += 1
            if consec_bilateral >= hold_steps_req:
                t_grasp_est = t
                break
        else:
            consec_bilateral = 0

    if sync_dt > th.grasp_contact_sync_max_s:
        stages["grasp"] = StageResult("grasp", False, t_first_touch, max(first_lp, first_rp), max(first_lp, first_rp), f"contact_sync_dt={sync_dt:.3f}s")
        return _fail("grasp", max(first_lp, first_rp), f"contact_sync_dt={sync_dt:.3f}s", stages, summary)
    if t_grasp_est is None:
        stages["grasp"] = StageResult("grasp", False, t_first_touch, N - 1, N - 1, "insufficient_bilateral_grasp_hold")
        return _fail("grasp", N - 1, "insufficient_bilateral_grasp_hold", stages, summary)

    max_shift_grasp = 0.0
    max_yaw_grasp = 0.0
    max_tilt_grasp = 0.0
    max_mirror_err = 0.0
    max_normal_err = 0.0
    max_gap = 0.0
    max_pen = 0.0
    for t in range(t_first_touch, t_grasp_est + 1):
        max_shift_grasp = max(max_shift_grasp, _norm2(box_pos[t][0] - box_pos[t_first_touch][0], box_pos[t][1] - box_pos[t_first_touch][1]))
        max_yaw_grasp = max(max_yaw_grasp, abs(math.degrees(wrap_angle_rad(box_yaw_rad[t] - box_yaw_rad[t_first_touch]))))
        max_tilt_grasp = max(max_tilt_grasp, abs(box_tilt_deg[t] - box_tilt_deg[t_first_touch]))
        if t >= t_grasp_est - hold_steps_req + 1:
            pL_b, gapL, penL, nerrL = _palm_surface_metrics(
                trace.left_palm_pos_w[t], trace.left_palm_quat_w[t], box_pos[t], box_quat[t], box_spec, "left"
            )
            pR_b, gapR, penR, nerrR = _palm_surface_metrics(
                trace.right_palm_pos_w[t], trace.right_palm_quat_w[t], box_pos[t], box_quat[t], box_spec, "right"
            )
            # ||p_L - diag(1, -1, 1) p_R||
            m_err = math.sqrt((pL_b[0] - pR_b[0]) ** 2 + (pL_b[1] + pR_b[1]) ** 2 + (pL_b[2] - pR_b[2]) ** 2)
            max_mirror_err = max(max_mirror_err, m_err)
            max_normal_err = max(max_normal_err, nerrL, nerrR)
            max_gap = max(max_gap, gapL, gapR)
            max_pen = max(max_pen, penL, penR)

    grasp_metrics = {
        "sync_dt_s": sync_dt,
        "box_shift_m": max_shift_grasp,
        "box_yaw_delta_deg": max_yaw_grasp,
        "box_tilt_delta_deg": max_tilt_grasp,
        "mirror_err_m": max_mirror_err,
        "palm_normal_err_deg": max_normal_err,
        "max_gap_m": max_gap,
        "max_penetration_m": max_pen,
    }
    summary.update({f"grasp_{k}": v for k, v in grasp_metrics.items()})

    for cond, msg in (
        (max_shift_grasp > th.grasp_box_horiz_shift_max_m, f"grasp_shift={max_shift_grasp:.4f}m"),
        (max_yaw_grasp > th.grasp_box_yaw_delta_max_deg, f"grasp_yaw_delta={max_yaw_grasp:.2f}deg"),
        (max_tilt_grasp > th.grasp_box_tilt_delta_max_deg, f"grasp_tilt_delta={max_tilt_grasp:.2f}deg"),
        (max_mirror_err > th.grasp_mirror_err_max_m, f"grasp_mirror_err={max_mirror_err:.4f}m"),
        (max_normal_err > th.grasp_palm_normal_err_max_deg, f"grasp_normal_err={max_normal_err:.2f}deg"),
        (max_gap > th.grasp_gap_max_m, f"grasp_gap={max_gap:.4f}m"),
        (max_pen > th.grasp_penetration_max_m, f"grasp_penetration={max_pen:.4f}m"),
    ):
        if cond:
            stages["grasp"] = StageResult("grasp", False, t_first_touch, t_grasp_est, t_grasp_est, msg, grasp_metrics)
            return _fail("grasp", t_grasp_est, msg, stages, summary)

    stages["grasp"] = StageResult("grasp", True, t_first_touch, t_grasp_est, None, "", grasp_metrics)

    # ------------------------------------------------------------------
    # Stage 3: Level lift
    # ------------------------------------------------------------------
    lift_hold_req = max(1, int(round(th.lift_clearance_hold_min_s / dt)))
    consec_lift = 0
    t_lift_done = None
    for t in range(t_grasp_est, N):
        airborne = (box_clearance[t] >= th.lift_clearance_min_m) and (box_floor_z[t] <= th.box_floor_contact_thresh_n)
        if airborne:
            consec_lift += 1
            if consec_lift >= lift_hold_req:
                t_lift_done = t
                break
        else:
            consec_lift = 0

    if t_lift_done is None:
        stages["lift"] = StageResult("lift", False, t_grasp_est, N - 1, N - 1, "failed_to_reach_sustained_lift_clearance")
        return _fail("lift", N - 1, "failed_to_reach_sustained_lift_clearance", stages, summary)

    max_lift_tilt = max(box_tilt_deg[t_grasp_est : t_lift_done + 1])
    max_palm_dz = max(
        abs(trace.left_palm_pos_w[t][2] - trace.right_palm_pos_w[t][2]) for t in range(t_grasp_est, t_lift_done + 1)
    )
    lift_metrics = {
        "max_clearance_m": max(box_clearance[t_grasp_est : t_lift_done + 1]),
        "max_tilt_deg": max_lift_tilt,
        "max_palm_height_diff_m": max_palm_dz,
    }
    summary.update({f"lift_{k}": v for k, v in lift_metrics.items()})

    for t in range(t_grasp_est, t_lift_done + 1):
        if lp_inward[t] < th.grasp_min_inward_force_n * 0.5 or rp_inward[t] < th.grasp_min_inward_force_n * 0.5:
            stages["lift"] = StageResult("lift", False, t_grasp_est, t, t, "lost_bilateral_contact_during_lift", lift_metrics)
            return _fail("lift", t, "lost_bilateral_contact_during_lift", stages, summary)
    if max_lift_tilt > th.lift_tilt_max_deg:
        stages["lift"] = StageResult("lift", False, t_grasp_est, t_lift_done, t_lift_done, f"lift_tilt={max_lift_tilt:.2f}deg", lift_metrics)
        return _fail("lift", t_lift_done, f"lift_tilt={max_lift_tilt:.2f}deg", stages, summary)
    if max_palm_dz > th.lift_palm_height_diff_max_m:
        stages["lift"] = StageResult("lift", False, t_grasp_est, t_lift_done, t_lift_done, f"lift_palm_dz={max_palm_dz:.4f}m", lift_metrics)
        return _fail("lift", t_lift_done, f"lift_palm_dz={max_palm_dz:.4f}m", stages, summary)

    stages["lift"] = StageResult("lift", True, t_grasp_est, t_lift_done, None, "", lift_metrics)

    # ------------------------------------------------------------------
    # Stage 4: Level loaded carry -> first floor touchdown
    # ------------------------------------------------------------------
    t_touchdown = next((t for t in range(t_lift_done + 1, N) if box_floor_z[t] > th.box_floor_contact_thresh_n), None)
    if t_touchdown is None:
        stages["carry"] = StageResult("carry", False, t_lift_done, N - 1, N - 1, "box_never_placed_back_on_ground")
        return _fail("carry", N - 1, "box_never_placed_back_on_ground", stages, summary)

    carry_tilts: list[float] = []
    max_carry_omega_xy = 0.0
    carry_stepped = False
    for t in range(t_lift_done, t_touchdown):
        if lp_inward[t] < th.grasp_min_inward_force_n * 0.5 or rp_inward[t] < th.grasp_min_inward_force_n * 0.5:
            stages["carry"] = StageResult("carry", False, t_lift_done, t, t, "lost_bilateral_contact_during_carry")
            return _fail("carry", t, "lost_bilateral_contact_during_carry", stages, summary)
        carry_tilts.append(box_tilt_deg[t])
        omega_xy = _norm2(box_ang_vel_b[t][0], box_ang_vel_b[t][1])
        if omega_xy > max_carry_omega_xy:
            max_carry_omega_xy = omega_xy
        lf_on = lf_force[t] >= th.foot_contact_force_thresh_n
        rf_on = rf_force[t] >= th.foot_contact_force_thresh_n
        if lf_on ^ rf_on:
            carry_stepped = True

    carry_net_disp = _norm2(box_pos[t_touchdown][0] - box_pos[0][0], box_pos[t_touchdown][1] - box_pos[0][1])
    carry_tilt_max = max(carry_tilts) if carry_tilts else 0.0
    carry_tilt_p95 = _percentile(carry_tilts, 0.95)
    carry_metrics = {
        "net_disp_m": carry_net_disp,
        "max_tilt_deg": carry_tilt_max,
        "p95_tilt_deg": carry_tilt_p95,
        "max_horiz_ang_vel_rad_s": max_carry_omega_xy,
    }
    summary.update({f"carry_{k}": v for k, v in carry_metrics.items()})

    for cond, msg in (
        (not carry_stepped, "no_stepping_during_carry"),
        (carry_net_disp < th.carry_min_net_disp_m, f"carry_disp={carry_net_disp:.3f}m"),
        (carry_tilt_max > th.carry_tilt_max_deg, f"carry_tilt_max={carry_tilt_max:.2f}deg"),
        (carry_tilt_p95 > th.carry_tilt_p95_max_deg, f"carry_tilt_p95={carry_tilt_p95:.2f}deg"),
        (max_carry_omega_xy > th.carry_horiz_ang_vel_max_rad_s, f"carry_omega_xy={max_carry_omega_xy:.3f}rad/s"),
    ):
        if cond:
            stages["carry"] = StageResult("carry", False, t_lift_done, t_touchdown, t_touchdown, msg, carry_metrics)
            return _fail("carry", t_touchdown, msg, stages, summary)

    stages["carry"] = StageResult("carry", True, t_lift_done, t_touchdown, None, "", carry_metrics)

    # ------------------------------------------------------------------
    # Stage 5: Gentle placement, palm retreat & post-release stability
    # ------------------------------------------------------------------
    t_pre = max(0, t_touchdown - 1)
    # Pre-touchdown contact-point downward velocity: v_COM + omega x r at lowest corner
    omega_w = quat_apply_py(box_quat[t_pre], box_ang_vel_b[t_pre])
    lowest_corner_r_w = min(
        (quat_apply_py(box_quat[t_pre], c) for c in box_spec.local_corners()),
        key=lambda r: box_pos[t_pre][2] + r[2],
    )
    wx_r = _cross3(omega_w, lowest_corner_r_w)
    touchdown_down_vel = -(box_lin_vel[t_pre][2] + wx_r[2])
    landing_tilt_deg = box_tilt_deg[t_touchdown]

    win_end = min(N, t_touchdown + th.place_impact_window_substeps)
    peak_floor_f = max(box_floor_z[t_touchdown:win_end])
    excess_impulse = sum(max(box_floor_z[t] - mg, 0.0) * dt for t in range(t_touchdown, win_end))
    peak_ratio = peak_floor_f / max(mg, 1e-6)
    impulse_ratio = excess_impulse / max(mg * (th.place_impact_window_substeps * dt), 1e-6)

    # Check bounce after touchdown
    bounced = any(box_floor_z[t] <= th.box_floor_contact_thresh_n for t in range(t_touchdown + 1, N))

    # Find when both palms have retreated >= 3 cm from the box sides
    t_retreat = None
    for t in range(t_touchdown, N):
        _, gapL, _, _ = _palm_surface_metrics(
            trace.left_palm_pos_w[t], trace.left_palm_quat_w[t], box_pos[t], box_quat[t], box_spec, "left"
        )
        _, gapR, _, _ = _palm_surface_metrics(
            trace.right_palm_pos_w[t], trace.right_palm_quat_w[t], box_pos[t], box_quat[t], box_spec, "right"
        )
        if gapL >= th.release_palm_retreat_min_m and gapR >= th.release_palm_retreat_min_m:
            t_retreat = t
            break

    rest_steps_req = max(1, int(round(th.rest_window_min_s / dt)))
    final_planar_err = _norm2(
        box_pos[-1][0] - trace.fixed_target_pos_w[0],
        box_pos[-1][1] - trace.fixed_target_pos_w[1],
    )
    final_yaw_err_deg = 0.0
    if trace.fixed_target_quat_w is not None:
        final_yaw_err_deg = abs(math.degrees(wrap_angle_rad(box_yaw_rad[-1] - box_yaw_rad_py(trace.fixed_target_quat_w))))

    place_metrics: dict[str, float] = {
        "touchdown_down_vel_m_s": touchdown_down_vel,
        "landing_tilt_deg": landing_tilt_deg,
        "impact_peak_force_ratio": peak_ratio,
        "impact_excess_impulse_ratio": impulse_ratio,
        "final_planar_err_m": final_planar_err,
        "final_yaw_err_deg": final_yaw_err_deg,
    }
    summary.update({f"place_{k}": v for k, v in place_metrics.items()})

    for cond, msg in (
        (touchdown_down_vel > th.place_touchdown_down_vel_max_m_s, f"hard_landing_vel={touchdown_down_vel:.3f}m/s"),
        (landing_tilt_deg > th.place_landing_tilt_max_deg, f"landing_tilt={landing_tilt_deg:.2f}deg"),
        (peak_ratio > th.place_peak_force_ratio_max, f"impact_peak_ratio={peak_ratio:.2f}"),
        (impulse_ratio > th.place_excess_impulse_ratio_max, f"impact_impulse_ratio={impulse_ratio:.3f}"),
        (bounced, "box_bounced_after_touchdown"),
        (t_retreat is None, "palms_never_retreated_3cm"),
    ):
        if cond:
            stages["place_release"] = StageResult("place_release", False, t_touchdown, N - 1, t_touchdown, msg, place_metrics)
            return _fail("place_release", t_touchdown, msg, stages, summary)

    assert t_retreat is not None
    if N - t_retreat < rest_steps_req:
        stages["place_release"] = StageResult("place_release", False, t_touchdown, N - 1, N - 1, "rest_window_too_short", place_metrics)
        return _fail("place_release", N - 1, "rest_window_too_short", stages, summary)

    max_rest_tilt = 0.0
    max_rest_slip = 0.0
    max_rest_lin = 0.0
    max_rest_ang = 0.0
    for t in range(t_retreat, t_retreat + rest_steps_req):
        if lp_inward[t] > 0.1 or rp_inward[t] > 0.1:
            stages["place_release"] = StageResult("place_release", False, t_touchdown, t, t, "recontacted_box_during_rest", place_metrics)
            return _fail("place_release", t, "recontacted_box_during_rest", stages, summary)
        max_rest_tilt = max(max_rest_tilt, box_tilt_deg[t])
        max_rest_slip = max(max_rest_slip, _norm2(box_pos[t][0] - box_pos[t_retreat][0], box_pos[t][1] - box_pos[t_retreat][1]))
        max_rest_lin = max(max_rest_lin, _norm3(box_lin_vel[t]))
        max_rest_ang = max(max_rest_ang, _norm3(box_ang_vel_b[t]))

    place_metrics.update(
        {
            "rest_max_tilt_deg": max_rest_tilt,
            "rest_max_slip_m": max_rest_slip,
            "rest_max_lin_vel_m_s": max_rest_lin,
            "rest_max_ang_vel_rad_s": max_rest_ang,
        }
    )
    summary.update({f"place_{k}": v for k, v in place_metrics.items()})

    for cond, msg in (
        (max_rest_tilt > th.rest_tilt_max_deg, f"rest_tilt={max_rest_tilt:.2f}deg"),
        (max_rest_slip > th.rest_slip_max_m, f"rest_slip={max_rest_slip:.4f}m"),
        (max_rest_lin > th.rest_lin_vel_max_m_s, f"rest_lin_vel={max_rest_lin:.4f}m/s"),
        (max_rest_ang > th.rest_ang_vel_max_rad_s, f"rest_ang_vel={max_rest_ang:.4f}rad/s"),
        (final_planar_err > th.final_planar_err_max_m, f"final_planar_err={final_planar_err:.4f}m"),
        (th.check_final_yaw and trace.fixed_target_quat_w is not None and final_yaw_err_deg > th.final_yaw_err_max_deg, f"final_yaw_err={final_yaw_err_deg:.2f}deg"),
    ):
        if cond:
            stages["place_release"] = StageResult("place_release", False, t_touchdown, N - 1, N - 1, msg, place_metrics)
            return _fail("place_release", N - 1, msg, stages, summary)

    stages["place_release"] = StageResult("place_release", True, t_touchdown, N - 1, None, "", place_metrics)
    return QualificationReport(
        passed=True,
        measurement_valid=True,
        invalid_reason="",
        reached_stage="place_release",
        failure_stage=None,
        failure_substep=None,
        failure_time_s=None,
        failure_reason="",
        backend=trace.backend,
        scenario_id=trace.scenario_id,
        parent_id=trace.parent_id,
        num_substeps=N,
        stages=stages,
        summary_metrics=summary,
    )


# ---------------------------------------------------------------------------
# Differentiable PyTorch phase-gated control rewards (Design Section 4)
# ---------------------------------------------------------------------------
def compute_carrybox_phase_rewards(
    state: Any,
    ref_state: Any,
    contact_forces: Any,
    phase_id: Any,
    box_spec: BoxSpec,
    tilt_std_rad: float = 0.12,
) -> dict[str, Any]:
    """Compute dimensionless phase-gated rewards on PyTorch tensors.

    Args:
        state: ``(..., 84)`` coupled state tensor.
        ref_state: ``(..., 84)`` reference coupled state tensor.
        contact_forces: ``(..., 5, 3)`` world-frame paired contact forces.
        phase_id: ``(...,)`` integer phase index in ``0..5`` (``PHASE_NAMES``).
        box_spec: Unified box specification.
    """
    import torch

    q_r = state[..., 0:36]
    ref_q_r = ref_state[..., 0:36]
    box_pos = state[..., 71:74]
    box_quat = state[..., 74:78]
    ref_box_pos = ref_state[..., 71:74]
    ref_box_quat = ref_state[..., 74:78]
    box_vel = state[..., 78:81]
    box_ang_b = state[..., 81:84]

    # Uprightness reward 1 - e_z . (R e_z): distinguishes upright (0) from inverted (2)
    w, x, y, z = box_quat[..., 0], box_quat[..., 1], box_quat[..., 2], box_quat[..., 3]
    r22 = 1.0 - 2.0 * (x * x + y * y)  # e_z . (R e_z)
    tilt_cost = (1.0 - r22).clamp(min=0.0)
    r_level = torch.exp(-tilt_cost / max(tilt_std_rad * tilt_std_rad, 1e-6))

    # Joint & box tracking
    joint_err = torch.sum((q_r[..., 7:36] - ref_q_r[..., 7:36]) ** 2, dim=-1)
    r_joint = torch.exp(-joint_err / (0.6**2))
    box_pos_err = torch.sum((box_pos - ref_box_pos) ** 2, dim=-1)
    r_box_pos = torch.exp(-box_pos_err / (0.25**2))

    # Quaternion alignment (sign invariant)
    q_dot = torch.sum(box_quat * ref_box_quat, dim=-1).abs().clamp(max=1.0)
    ori_err = 2.0 * torch.acos(q_dot.clamp(max=1.0 - 1e-6))
    r_box_ori = torch.exp(-(ori_err**2) / (0.4**2))

    # Phase masks: 0=approach, 1=grasp, 2=lift, 3=carry, 4=place, 5=release
    m_approach = (phase_id == 0).float()
    m_hold = ((phase_id >= 1) & (phase_id <= 3)).float()
    m_place_rel = (phase_id >= 4).float()

    lp_norm = torch.linalg.norm(contact_forces[..., 2, :], dim=-1)
    rp_norm = torch.linalg.norm(contact_forces[..., 3, :], dim=-1)
    mg = box_spec.mass_kg * abs(GRAVITY_Z)
    bilateral_ok = torch.sigmoid((lp_norm - 0.8 * mg) * 0.5) * torch.sigmoid((rp_norm - 0.8 * mg) * 0.5)

    # Approach forbids premature touch; hold rewards bilateral clamping; place/release rewards stillness
    r_no_early_touch = m_approach * torch.exp(-(lp_norm + rp_norm) / max(mg, 1.0))
    r_bilateral = m_hold * bilateral_ok
    r_rest = m_place_rel * torch.exp(-(torch.sum(box_vel**2, dim=-1) + 0.5 * torch.sum(box_ang_b**2, dim=-1)) / 0.02)

    total = (
        0.30 * r_joint
        + 0.35 * r_box_pos
        + 0.25 * r_box_ori
        + 0.30 * r_level
        + 0.25 * r_bilateral
        + 0.15 * r_no_early_touch
        + 0.25 * r_rest
    )
    return {
        "total": total,
        "joint": r_joint,
        "box_pos": r_box_pos,
        "box_ori": r_box_ori,
        "level": r_level,
        "bilateral": r_bilateral,
        "no_early_touch": r_no_early_touch,
        "rest": r_rest,
    }
