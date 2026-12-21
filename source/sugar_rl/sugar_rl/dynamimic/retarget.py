"""Unified CarryBox v3/v4 OmniRetarget ingestion, 5-stage synthesis & 50 Hz export.

Implements Sections 2 and 3 of ``dynamimic_g1_carrybox_optimization_design.md``:
- Subject-disjoint train / val / test split (``sub16/12/3/7`` | ``sub10`` | ``sub8``)
- OmniRetarget ``qpos[T, 43]`` (30 Hz) parsing + candidate screening
- Rigid ``T_{world <- canonical}`` box-on-floor alignment
- Full 5-stage synthesis: approach (1.0-2.5 m) -> bilateral grasp -> level lift ->
  level carry -> soft place + 3 cm palm retreat + 0.50 s rest
- Sign-continuous quaternion SLERP resampling (30 Hz -> 50 Hz) + finite-diff velocities
- Per-frame provenance tagging (``observed`` / ``retargeted`` / ``procedural``)
- SUGAR-compatible export: ``robot_50hz.npz``, ``obj_motion_global_50hz.pkl``,
  ``contact_labels_50hz.npy``, ``phase_meta_50hz.npz``, ``source_motion_name.txt``.
"""

from __future__ import annotations

import json
import math
import pickle
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sugar_rl.dynamimic.names import (
    BoxSpec,
    CTRL_DT,
    DEFAULT_JOINT_POS_LIST,
    NUM_JOINTS,
    NUM_TRACKED_BODIES,
    PHASE_NAME_TO_ID,
    SUBJECT_SPLITS,
    quat_apply_py,
    quat_normalize_py,
)
from sugar_rl.dynamimic.whole_body import (
    WholeBodyIKTargets,
    _qfrom_rpy,
    compute_bilateral_palm_targets,
    g1_forward_kinematics,
    solve_leg_ik,
    solve_whole_body_ik,
)

PROVENANCE_NAME_TO_ID: dict[str, int] = {
    "observed": 0,
    "retargeted": 1,
    "procedural": 2,
}


def slerp_quat_py(
    q0: tuple[float, float, float, float],
    q1: tuple[float, float, float, float],
    t: float,
) -> tuple[float, float, float, float]:
    """Sign-continuous spherical linear interpolation between unit quaternions ``(w, x, y, z)``."""
    a = quat_normalize_py(q0)
    b = quat_normalize_py(q1)
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    if dot < 0.0:
        b = (-b[0], -b[1], -b[2], -b[3])
        dot = -dot
    if dot > 0.9995:
        out = tuple(a[i] + t * (b[i] - a[i]) for i in range(4))
        return quat_normalize_py(out)
    dot = max(-1.0, min(1.0, dot))
    theta0 = math.acos(dot)
    sin_t0 = math.sin(theta0)
    s0 = math.sin((1.0 - t) * theta0) / sin_t0
    s1 = math.sin(t * theta0) / sin_t0
    return quat_normalize_py((s0 * a[0] + s1 * b[0], s0 * a[1] + s1 * b[1], s0 * a[2] + s1 * b[2], s0 * a[3] + s1 * b[3]))


def ensure_quat_continuity(quats: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    if not quats:
        return []
    out = [quat_normalize_py(quats[0])]
    for q in quats[1:]:
        qn = quat_normalize_py(q)
        prev = out[-1]
        dot = prev[0] * qn[0] + prev[1] * qn[1] + prev[2] * qn[2] + prev[3] * qn[3]
        if dot < 0.0:
            qn = (-qn[0], -qn[1], -qn[2], -qn[3])
        out.append(qn)
    return out


def quat_to_rotmat_list(q: tuple[float, float, float, float]) -> list[list[float]]:
    w, x, y, z = quat_normalize_py(q)
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def quat_yaw_py(q: tuple[float, float, float, float]) -> float:
    w, x, y, z = quat_normalize_py(q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw_py(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def infer_subject_split(clip_name: str) -> str:
    """Map clip name to disjoint subject split (``train`` / ``val`` / ``test``)."""
    lower = clip_name.lower()
    for split, subjects in SUBJECT_SPLITS.items():
        for sub in subjects:
            if sub in lower:
                return split
    return "train"


@dataclass
class SynthesizedClip:
    """Complete 50 Hz Unified CarryBox trajectory ready for SUGAR export."""

    clip_name: str
    split: str
    parent_id: str
    box_spec: BoxSpec
    joint_pos: list[list[float]]                                # [T, 29]
    joint_vel: list[list[float]]                                # [T, 29]
    body_pos_w: list[list[tuple[float, float, float]]]          # [T, 14, 3]
    body_quat_w: list[list[tuple[float, float, float, float]]]  # [T, 14, 4]
    body_lin_vel_w: list[list[tuple[float, float, float]]]      # [T, 14, 3]
    body_ang_vel_w: list[list[tuple[float, float, float]]]      # [T, 14, 3]
    obj_pos_w: list[tuple[float, float, float]]                 # [T, 3]
    obj_quat_w: list[tuple[float, float, float, float]]         # [T, 4]
    obj_lin_vel_w: list[tuple[float, float, float]]             # [T, 3]
    obj_ang_vel_w: list[tuple[float, float, float]]             # [T, 3]
    contact_labels: list[bool]                                  # [T]
    phase_ids: list[int]                                        # [T]
    provenance_ids: list[int]                                   # [T]
    fixed_target_pos: tuple[float, float, float]
    fixed_target_quat: tuple[float, float, float, float]
    source_start_frame: int = 0
    feasible_ratio: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


def _finite_diff_vec(seq: list[tuple[float, float, float]], dt: float) -> list[tuple[float, float, float]]:
    n = len(seq)
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0, 0.0)]
    out: list[tuple[float, float, float]] = []
    for i in range(n):
        if i == 0:
            a, b, h = seq[0], seq[1], dt
        elif i == n - 1:
            a, b, h = seq[-2], seq[-1], dt
        else:
            a, b, h = seq[i - 1], seq[i + 1], 2.0 * dt
        out.append(((b[0] - a[0]) / h, (b[1] - a[1]) / h, (b[2] - a[2]) / h))
    return out


def _finite_diff_angvel(
    quats: list[tuple[float, float, float, float]], dt: float
) -> list[tuple[float, float, float]]:
    n = len(quats)
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0, 0.0)]
    cont = ensure_quat_continuity(quats)
    out: list[tuple[float, float, float]] = []
    for i in range(n):
        q0 = cont[max(0, i - 1)]
        q1 = cont[min(n - 1, i + 1)]
        h = dt if (i == 0 or i == n - 1) else 2.0 * dt
        # World angular velocity from dq = q1 * conj(q0)
        q0c = (q0[0], -q0[1], -q0[2], -q0[3])
        dw = q1[0] * q0c[0] - q1[1] * q0c[1] - q1[2] * q0c[2] - q1[3] * q0c[3]
        dx = q1[0] * q0c[1] + q1[1] * q0c[0] + q1[2] * q0c[3] - q1[3] * q0c[2]
        dy = q1[0] * q0c[2] - q1[1] * q0c[3] + q1[2] * q0c[0] + q1[3] * q0c[1]
        dz = q1[0] * q0c[3] + q1[1] * q0c[2] - q1[2] * q0c[1] + q1[3] * q0c[0]
        vnorm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if vnorm < 1e-8:
            out.append((0.0, 0.0, 0.0))
        else:
            angle = 2.0 * math.atan2(vnorm, max(-1.0, min(1.0, abs(dw))))
            scale = (angle / h) / vnorm
            if dw < 0.0:
                scale = -scale
            out.append((dx * scale, dy * scale, dz * scale))
    return out


def resample_sequence_30_to_50hz(
    root_pos_30: list[tuple[float, float, float]],
    root_quat_30: list[tuple[float, float, float, float]],
    joint_pos_30: list[list[float]],
    obj_pos_30: list[tuple[float, float, float]],
    obj_quat_30: list[tuple[float, float, float, float]],
    src_hz: float = 30.0,
    dst_hz: float = 50.0,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[float, float, float, float]],
    list[list[float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float, float]],
]:
    """Sign-continuous SLERP + linear resampling from 30 Hz OmniRetarget to 50 Hz SUGAR."""
    n_src = len(joint_pos_30)
    if n_src <= 1:
        return root_pos_30, root_quat_30, joint_pos_30, obj_pos_30, obj_quat_30
    rq_cont = ensure_quat_continuity(root_quat_30)
    oq_cont = ensure_quat_continuity(obj_quat_30)
    duration = (n_src - 1) / src_hz
    n_dst = max(2, int(round(duration * dst_hz)) + 1)

    out_rp, out_rq, out_jp, out_op, out_oq = [], [], [], [], []
    for k in range(n_dst):
        t_src = min(n_src - 1.0, (k / dst_hz) * src_hz)
        i0 = int(math.floor(t_src))
        i1 = min(n_src - 1, i0 + 1)
        alpha = t_src - i0
        out_rp.append(tuple(root_pos_30[i0][d] * (1.0 - alpha) + root_pos_30[i1][d] * alpha for d in range(3)))
        out_rq.append(slerp_quat_py(rq_cont[i0], rq_cont[i1], alpha))
        out_jp.append([joint_pos_30[i0][j] * (1.0 - alpha) + joint_pos_30[i1][j] * alpha for j in range(NUM_JOINTS)])
        out_op.append(tuple(obj_pos_30[i0][d] * (1.0 - alpha) + obj_pos_30[i1][d] * alpha for d in range(3)))
        out_oq.append(slerp_quat_py(oq_cont[i0], oq_cont[i1], alpha))
    return out_rp, out_rq, out_jp, out_op, out_oq


def _smoothstep(u: float) -> float:
    """C2-continuous quintic Hermite step: s(0)=0, s(1)=1, s'(0)=s'(1)=0, s''(0)=s''(1)=0."""
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _c2_swing_arch(tau: float) -> float:
    """C2-continuous minimum-peak-acceleration symmetric arch on [0, 1].

    Satisfies a(0)=a'(0)=a''(0)=0, a(1)=a'(1)=a''(1)=0, and a(0.5)=1,
    eliminating toe-off and touchdown knee acceleration spikes.
    """
    tau = max(0.0, min(1.0, float(tau)))
    u = tau if tau <= 0.5 else (1.0 - tau)
    d = 0.06
    c = 0.25 - 0.75 * d

    def _integrate(x: float) -> float:
        v = 0.0
        p = 0.0
        for s0, s1, a0, sl in (
            (0.0, d, 0.0, 1.0 / d),
            (d, c, 1.0, 0.0),
            (c, c + 2.0 * d, 1.0, -1.0 / d),
            (c + 2.0 * d, 0.5, -1.0, 0.0),
        ):
            if x <= s0:
                break
            dx = min(x, s1) - s0
            p += v * dx + 0.5 * a0 * dx * dx + (1.0 / 6.0) * sl * dx * dx * dx
            v += a0 * dx + 0.5 * sl * dx * dx
        return p

    return _integrate(u) / _integrate(0.5)


def _solve_clamped_cubic_spline_1d(
    ts: list[float],
    ys: list[float],
    v0: float = 0.0,
    vn: float = 0.0,
) -> Any:
    """Exact C2-continuous clamped cubic spline through ``(ts[i], ys[i])``."""
    n = len(ts) - 1
    if n <= 0:
        y_const = float(ys[0]) if ys else 0.0
        return lambda _t: y_const
    h = [ts[i + 1] - ts[i] for i in range(n)]
    size = n + 1
    a = [0.0] * size
    b = [0.0] * size
    c = [0.0] * size
    d = [0.0] * size

    b[0] = 2.0 * h[0]
    c[0] = h[0]
    d[0] = 6.0 * ((ys[1] - ys[0]) / h[0] - v0)
    for i in range(1, n):
        a[i] = h[i - 1]
        b[i] = 2.0 * (h[i - 1] + h[i])
        c[i] = h[i]
        d[i] = 6.0 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
    a[n] = h[n - 1]
    b[n] = 2.0 * h[n - 1]
    d[n] = 6.0 * (vn - (ys[n] - ys[n - 1]) / h[n - 1])

    for i in range(1, size):
        w = a[i] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    m = [0.0] * size
    m[n] = d[n] / b[n]
    for i in range(n - 1, -1, -1):
        m[i] = (d[i] - c[i] * m[i + 1]) / b[i]

    def _eval(t: float) -> float:
        if t <= ts[0]:
            return ys[0]
        if t >= ts[-1]:
            return ys[-1]
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if ts[mid + 1] < t:
                lo = mid + 1
            else:
                hi = mid
        i = lo
        hi_len = h[i]
        dt_l = t - ts[i]
        dt_r = ts[i + 1] - t
        return (
            m[i] * (dt_r ** 3) / (6.0 * hi_len)
            + m[i + 1] * (dt_l ** 3) / (6.0 * hi_len)
            + (ys[i] - m[i] * hi_len * hi_len / 6.0) * (dt_r / hi_len)
            + (ys[i + 1] - m[i + 1] * hi_len * hi_len / 6.0) * (dt_l / hi_len)
        )

    return _eval


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp3(
    a: tuple[float, float, float], b: tuple[float, float, float], t: float
) -> tuple[float, float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _lerp_angle(a: float, b: float, u: float) -> float:
    return a + _wrap_angle(b - a) * u


def _foot_pose_from_center(
    cx: float,
    cy: float,
    yaw: float,
    side_sign: float,
    half_width: float,
    toe_out: float,
    z: float = 0.035,
) -> tuple[tuple[float, float, float], float]:
    """Compute world ``(ankle_roll_pos, foot_yaw)`` offset laterally from path center."""
    lat_x = -math.sin(yaw) * (side_sign * half_width)
    lat_y = math.cos(yaw) * (side_sign * half_width)
    return (cx + lat_x, cy + lat_y, z), yaw + side_sign * toe_out


def _build_steered_walk_path(
    x0: float,
    y0: float,
    yaw0: float,
    x1: float,
    y1: float,
    yaw1: float,
    *,
    max_turn_before_walk_rad: float = 0.42,
    max_tangent_len: float | None = None,
) -> tuple[Any, float, float]:
    """Build a loop-free omnidirectional walk path ``path_fn(s) -> (x, y, yaw)``.

    Decomposes large start/end heading misalignments (> ~32 deg) into:
    1. Smooth in-place turn at ``(x0, y0)`` toward the travel chord,
    2. Adaptive-tangent cubic Hermite translation curve,
    3. Smooth in-place alignment turn at ``(x1, y1)`` to ``yaw1``.
    Reparameterizes the combined path by ``hypot(ds_xy, 0.85 * ds_yaw)`` so footsteps
    distribute evenly over both turning and translation with zero hairpin cusps.
    """
    chord = math.hypot(x1 - x0, y1 - y0)
    if chord < 0.12:
        dyaw = _wrap_angle(yaw1 - yaw0)
        prog_len = math.hypot(chord, 0.85 * abs(dyaw))

        def _inplace_path(s: float) -> tuple[float, float, float]:
            u = _smoothstep(max(0.0, min(1.0, float(s))))
            return (_lerp(x0, x1, u), _lerp(y0, y1, u), _lerp_angle(yaw0, yaw1, u))

        return _inplace_path, max(0.15, prog_len), abs(dyaw)

    chord_yaw = math.atan2(y1 - y0, x1 - x0)
    err0 = _wrap_angle(yaw0 - chord_yaw)
    err1 = _wrap_angle(yaw1 - chord_yaw)
    yaw0_walk = (
        chord_yaw + max(-max_turn_before_walk_rad, min(max_turn_before_walk_rad, err0))
        if abs(err0) > 0.55
        else yaw0
    )
    yaw1_walk = (
        chord_yaw + max(-max_turn_before_walk_rad, min(max_turn_before_walk_rad, err1))
        if abs(err1) > 0.55
        else yaw1
    )

    misalign0 = abs(_wrap_angle(yaw0_walk - chord_yaw))
    misalign1 = abs(_wrap_angle(yaw1_walk - chord_yaw))
    scale0 = max(0.24, 0.56 - 0.38 * misalign0)
    scale1 = max(0.24, 0.56 - 0.38 * misalign1)
    t_len0 = max(0.14, scale0 * chord)
    t_len1 = max(0.16, scale1 * chord)
    if max_tangent_len is not None:
        cap = max(0.20, float(max_tangent_len))
        t_len0 = min(t_len0, cap)
        t_len1 = min(t_len1, cap)
    dx0, dy0 = t_len0 * math.cos(yaw0_walk), t_len0 * math.sin(yaw0_walk)
    dx1, dy1 = t_len1 * math.cos(yaw1_walk), t_len1 * math.sin(yaw1_walk)
    tan_blend = min(1.0, chord / 0.55)

    def _hermite(s: float) -> tuple[float, float, float]:
        s = max(0.0, min(1.0, float(s)))
        s2 = s * s
        s3 = s2 * s
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2
        x = h00 * x0 + h10 * dx0 + h01 * x1 + h11 * dx1
        y = h00 * y0 + h10 * dy0 + h01 * y1 + h11 * dy1

        dh00 = 6.0 * s2 - 6.0 * s
        dh10 = 3.0 * s2 - 4.0 * s + 1.0
        dh01 = -6.0 * s2 + 6.0 * s
        dh11 = 3.0 * s2 - 2.0 * s
        vx = dh00 * x0 + dh10 * dx0 + dh01 * x1 + dh11 * dx1
        vy = dh00 * y0 + dh10 * dy0 + dh01 * y1 + dh11 * dy1

        base_yaw = _lerp_angle(yaw0_walk, yaw1_walk, _smoothstep(s))
        spd = math.hypot(vx, vy)
        w_spd = max(0.0, min(1.0, (spd - 0.10) / 0.25))
        w_tan = tan_blend * w_spd
        if w_tan > 1e-4:
            tyaw = math.atan2(vy, vx)
            yaw = _lerp_angle(base_yaw, tyaw, w_tan)
        else:
            yaw = base_yaw
        return (x, y, yaw)

    raw_pts: list[tuple[float, float, float]] = []
    if abs(_wrap_angle(yaw0_walk - yaw0)) > 1e-3:
        n_pre = 28
        for k in range(n_pre):
            u = _smoothstep(k / float(n_pre))
            raw_pts.append((x0, y0, _lerp_angle(yaw0, yaw0_walk, u)))

    n_mid = 128
    end_mid = n_mid if abs(_wrap_angle(yaw1 - yaw1_walk)) > 1e-3 else (n_mid + 1)
    for k in range(end_mid):
        raw_pts.append(_hermite(k / float(n_mid)))

    if abs(_wrap_angle(yaw1 - yaw1_walk)) > 1e-3:
        n_post = 28
        for k in range(n_post + 1):
            u = _smoothstep(k / float(n_post))
            raw_pts.append((x1, y1, _lerp_angle(yaw1_walk, yaw1, u)))

    cum_prog = [0.0]
    yaw_travel = 0.0
    for k in range(len(raw_pts) - 1):
        ds_xy = math.hypot(raw_pts[k + 1][0] - raw_pts[k][0], raw_pts[k + 1][1] - raw_pts[k][1])
        ds_yaw = abs(_wrap_angle(raw_pts[k + 1][2] - raw_pts[k][2]))
        cum_prog.append(cum_prog[-1] + math.hypot(ds_xy, 0.85 * ds_yaw))
        yaw_travel += ds_yaw
    prog_len = cum_prog[-1]
    n_pts = len(raw_pts) - 1

    if prog_len > 1e-4 and n_pts >= 1:
        def _uniform_path(s_arc: float) -> tuple[float, float, float]:
            s_arc = max(0.0, min(1.0, float(s_arc)))
            target_d = s_arc * prog_len
            lo, hi = 0, n_pts
            while lo < hi:
                mid = (lo + hi) // 2
                if cum_prog[mid] < target_d:
                    lo = mid + 1
                else:
                    hi = mid
            idx = max(1, lo)
            d0, d1 = cum_prog[idx - 1], cum_prog[idx]
            frac = (target_d - d0) / max(1e-9, d1 - d0)
            p0, p1 = raw_pts[idx - 1], raw_pts[idx]
            return (_lerp(p0[0], p1[0], frac), _lerp(p0[1], p1[1], frac), _lerp_angle(p0[2], p1[2], frac))

        return _uniform_path, prog_len, yaw_travel

    return _hermite, chord, yaw_travel


def _guard_foot_separation(
    swing_pos: tuple[float, float, float],
    stance_pos: tuple[float, float, float],
    yaw_ref: float,
    side: str,
    min_lat_sep: float = 0.19,
) -> tuple[float, float, float]:
    """Prevent stance/swing crossover by enforcing minimum signed lateral foot clearance."""
    sign = 1.0 if side == "left" else -1.0
    lat_x, lat_y = -math.sin(yaw_ref), math.cos(yaw_ref)
    dx = swing_pos[0] - stance_pos[0]
    dy = swing_pos[1] - stance_pos[1]
    signed_lat = dx * lat_x + dy * lat_y
    if sign * signed_lat < min_lat_sep:
        corr = sign * min_lat_sep - signed_lat
        return (swing_pos[0] + corr * lat_x, swing_pos[1] + corr * lat_y, swing_pos[2])
    return swing_pos


def _plan_bipedal_walk(
    path_fn: Any,
    total_len: float,
    *,
    step_len: float = 0.215,
    step_height: float = 0.050,
    frames_per_step: int = 24,
    start_half_width: float = 0.1185,
    mid_half_width: float = 0.125,
    end_half_width: float = 0.148,
    start_toe_out: float = 0.0,
    end_toe_out: float = 0.10,
    stand_z: float = 0.728,
    sway_amp: float = 0.020,
    bob_amp: float = 0.005,
    min_steps: int = 4,
    ds_frac: float = 0.12,
) -> list[dict[str, Any]]:
    """Generate a C2-smooth, zero-slip, anti-crossover bipedal walk along ``path_fn(s)``."""
    n_steps = max(int(min_steps), int(round(max(0.30, total_len) / max(0.14, step_len))))
    sole_z = 0.035

    c0x, c0y, yaw0 = path_fn(0.0)
    l_pos, l_yaw = _foot_pose_from_center(c0x, c0y, yaw0, +1.0, start_half_width, start_toe_out, sole_z)
    r_pos, r_yaw = _foot_pose_from_center(c0x, c0y, yaw0, -1.0, start_half_width, start_toe_out, sole_z)

    # Choose leading foot matching initial turn/lateral direction to prevent crossover
    c1_chk, c2_chk, yaw_chk = path_fn(min(1.0, 1.0 / float(n_steps)))
    d_yaw0 = _wrap_angle(yaw_chk - yaw0)
    local_dy0 = -math.sin(yaw0) * (c1_chk - c0x) + math.cos(yaw0) * (c2_chk - c0y)
    lead_right = (d_yaw0 < -0.04) or (abs(d_yaw0) <= 0.04 and local_dy0 < -0.02)

    steps: list[tuple[str, tuple[float, float, float], float, float]] = []
    cur_sim_l, cur_sim_r = l_pos, r_pos
    for i in range(n_steps):
        if lead_right:
            side = "right" if (i % 2 == 0) else "left"
        else:
            side = "left" if (i % 2 == 0) else "right"
        sign = 1.0 if side == "left" else -1.0
        s_target = min(1.0, (i + 1) / float(n_steps))
        is_final = i == n_steps - 1
        hw = end_half_width if is_final else mid_half_width
        to = end_toe_out if is_final else 0.0
        cx, cy, cyaw = path_fn(s_target)
        fpos, fyaw = _foot_pose_from_center(cx, cy, cyaw, sign, hw, to, sole_z)
        stance_p = cur_sim_r if side == "left" else cur_sim_l
        fpos = _guard_foot_separation(fpos, stance_p, cyaw, side, min_lat_sep=max(0.19, 1.5 * mid_half_width))
        if side == "left":
            cur_sim_l = fpos
        else:
            cur_sim_r = fpos
        steps.append((side, fpos, fyaw, s_target))

    # Closing step: bring trailing foot cleanly beside the leading foot at s = 1.0
    close_side = "right" if (steps[-1][0] == "left") else "left"
    close_sign = 1.0 if close_side == "left" else -1.0
    c1x, c1y, yaw1 = path_fn(1.0)
    close_pos, close_yaw = _foot_pose_from_center(c1x, c1y, yaw1, close_sign, end_half_width, end_toe_out, sole_z)
    steps.append((close_side, close_pos, close_yaw, 1.0))

    # Build global C2 knot schedules across all footsteps (zero velocity at start/end)
    cur_l_pos, cur_l_yaw = l_pos, l_yaw
    cur_r_pos, cur_r_yaw = r_pos, r_yaw
    t_knots = [0.0]
    px_knots = [c0x]
    py_knots = [c0y]
    yaw_knots = [yaw0]
    arm_knots = [0.0]
    sway_ts = [0.0]
    sway_ys = [0.0]
    step_specs: list[dict[str, Any]] = []

    n_total_steps = len(steps)
    t_cur = 0.0
    for step_idx, (swing_side, tgt_pos, tgt_yaw, _s_tgt) in enumerate(steps):
        is_closing = step_idx == n_total_steps - 1
        fps = max(18, int(round(frames_per_step * (0.90 if is_closing else 1.0))))
        ds_frames = max(3, int(round(ds_frac * fps)))
        sw_frames = max(1, fps - ds_frames)

        next_l_pos = tgt_pos if swing_side == "left" else cur_l_pos
        next_r_pos = tgt_pos if swing_side == "right" else cur_r_pos
        next_px = 0.5 * (next_l_pos[0] + next_r_pos[0])
        next_py = 0.5 * (next_l_pos[1] + next_r_pos[1])
        next_l_yaw = tgt_yaw if swing_side == "left" else cur_l_yaw
        next_r_yaw = tgt_yaw if swing_side == "right" else cur_r_yaw
        next_pyaw_raw = yaw1 if is_closing else _lerp_angle(next_l_yaw, next_r_yaw, 0.5)
        next_pyaw = yaw_knots[-1] + _wrap_angle(next_pyaw_raw - yaw_knots[-1])

        stance_sign = -1.0 if swing_side == "left" else +1.0
        target_arm_sig = 0.0 if is_closing else (1.0 if swing_side == "right" else -1.0)
        eff_sway = sway_amp * (0.65 if is_closing else 1.0)

        sway_ts.append(t_cur + ds_frames + 0.5 * sw_frames)
        sway_ys.append(eff_sway * stance_sign)

        t_start = t_cur
        t_cur += float(fps)
        t_knots.append(t_cur)
        px_knots.append(next_px)
        py_knots.append(next_py)
        yaw_knots.append(next_pyaw)
        arm_knots.append(target_arm_sig)

        step_specs.append(
            {
                "swing_side": swing_side,
                "cur_l_pos": cur_l_pos,
                "cur_l_yaw": cur_l_yaw,
                "cur_r_pos": cur_r_pos,
                "cur_r_yaw": cur_r_yaw,
                "tgt_pos": tgt_pos,
                "tgt_yaw": tgt_yaw,
                "fps": fps,
                "ds_frames": ds_frames,
                "sw_frames": sw_frames,
                "is_closing": is_closing,
                "t_start": t_start,
            }
        )
        cur_l_pos, cur_l_yaw = next_l_pos, next_l_yaw
        cur_r_pos, cur_r_yaw = next_r_pos, next_r_yaw

    sway_ts.append(t_cur)
    sway_ys.append(0.0)

    px_fn = _solve_clamped_cubic_spline_1d(t_knots, px_knots, 0.0, 0.0)
    py_fn = _solve_clamped_cubic_spline_1d(t_knots, py_knots, 0.0, 0.0)
    yaw_fn = _solve_clamped_cubic_spline_1d(t_knots, yaw_knots, 0.0, 0.0)
    sway_fn = _solve_clamped_cubic_spline_1d(sway_ts, sway_ys, 0.0, 0.0)
    arm_fn = _solve_clamped_cubic_spline_1d(t_knots, arm_knots, 0.0, 0.0)

    frames: list[dict[str, Any]] = []
    sway_norm = max(1e-4, float(sway_amp))
    for sp in step_specs:
        fps = sp["fps"]
        ds_frames = sp["ds_frames"]
        sw_frames = sp["sw_frames"]
        swing_side = sp["swing_side"]
        eff_step_h = step_height * (0.75 if sp["is_closing"] else 1.0)
        t_start = sp["t_start"]

        for k in range(fps):
            t_glob = t_start + float(k + 1)
            px = px_fn(t_glob)
            py = py_fn(t_glob)
            pyaw = yaw_fn(t_glob)
            lat_shift = sway_fn(t_glob)
            arm_sig = arm_fn(t_glob)

            if k < ds_frames:
                swing_env = 0.0
                lf_p, lf_y = sp["cur_l_pos"], sp["cur_l_yaw"]
                rf_p, rf_y = sp["cur_r_pos"], sp["cur_r_yaw"]
            else:
                tau = (k - ds_frames + 1) / float(sw_frames)
                u_sw = _smoothstep(tau)
                swing_env = _c2_swing_arch(tau)
                arc_z = sole_z + eff_step_h * swing_env
                if swing_side == "left":
                    xy = _lerp3(sp["cur_l_pos"], sp["tgt_pos"], u_sw)
                    lf_p = (xy[0], xy[1], arc_z)
                    lf_y = _lerp_angle(sp["cur_l_yaw"], sp["tgt_yaw"], u_sw)
                    rf_p, rf_y = sp["cur_r_pos"], sp["cur_r_yaw"]
                else:
                    xy = _lerp3(sp["cur_r_pos"], sp["tgt_pos"], u_sw)
                    rf_p = (xy[0], xy[1], arc_z)
                    rf_y = _lerp_angle(sp["cur_r_yaw"], sp["tgt_yaw"], u_sw)
                    lf_p, lf_y = sp["cur_l_pos"], sp["cur_l_yaw"]

            rp_x = px - math.sin(pyaw) * lat_shift
            rp_y = py + math.cos(pyaw) * lat_shift
            rp_z = stand_z + bob_amp * swing_env
            rp_roll = -0.014 * (lat_shift / sway_norm)
            rp_pitch = 0.032

            frames.append(
                {
                    "rp": (rp_x, rp_y, rp_z),
                    "rq": _qfrom_rpy(rp_roll, rp_pitch, pyaw),
                    "yaw": pyaw,
                    "lf_pos": lf_p,
                    "lf_quat": _qfrom_rpy(0.0, 0.0, lf_y),
                    "rf_pos": rf_p,
                    "rf_quat": _qfrom_rpy(0.0, 0.0, rf_y),
                    "arm_sig": arm_sig,
                }
            )

    return frames


def synthesize_full_cycle_carrybox_clip(
    clip_name: str,
    box_spec: BoxSpec,
    split: str = "train",
    parent_id: str = "canonical",
    approach_dist_m: float = 1.5,
    carry_dist_m: float = 1.4,
    carry_lateral_m: float = 0.0,
    carry_height_m: float = 0.72,
    box_yaw_rad: float = 0.0,
    seed: int = 0,
    source_joint_prior: list[float] | None = None,
) -> SynthesizedClip:
    """Synthesize a physically grounded, footstep-planned 50 Hz 5-stage CarryBox take.

    Stages (at 50 Hz, ``dt = 0.02 s``):
    0. ``approach``: zero-slip alternating bipedal walk to ergonomic squat stance (box undisturbed)
    1. ``grasp``: planted-foot ergonomic crouch (knees/toes clear of box) + smooth bilateral ±Y palm grasp
    2. ``lift``: level vertical lift to ``carry_height_m`` (tilt == 0 deg) pulling box closer to chest
    3. ``carry``: zero-slip alternating bipedal transport along smooth steered path
    4. ``place``: planted-foot ergonomic crouch lowering box gently to ``z_floor`` (<= 0.04 m/s touchdown)
    5. ``release``: symmetric >= 7 cm palm retreat, smooth stand-up, and >= 0.50 s calm rest
    """
    rng = random.Random(seed)
    dt = CTRL_DT
    z_floor = box_spec.half_extents[2]
    sole_z = 0.035
    stand_z = 0.742
    squat_pelvis_z = 0.432
    squat_hip_back_x = 0.088

    # Foot standoff + ergonomic lifting stance keep toes (+0.142 m), knees, thighs, wrists & elbows 100% clear of box
    foot_standoff_x = box_spec.half_extents[0] + 0.215  # 0.385 m for 0.34 m box
    carry_standoff_x = box_spec.half_extents[0] + 0.215  # 0.385 m chest carry (keeps thighs & wrists clear even at 0.66 m height)
    squat_half_width = 0.178
    squat_toe_out = 0.15
    grasp_z_frac = 0.28
    grasp_x_off = -0.070

    fwd_x = math.cos(box_yaw_rad)
    fwd_y = math.sin(box_yaw_rad)

    # Box placed squarely along robot approach heading so robot faces -X face
    box_start_x = (approach_dist_m + foot_standoff_x) * fwd_x
    box_start_y = (approach_dist_m + foot_standoff_x) * fwd_y
    box_end_x = box_start_x + carry_dist_m * fwd_x - carry_lateral_m * fwd_y
    box_end_y = box_start_y + carry_dist_m * fwd_y + carry_lateral_m * fwd_x
    box_quat = quat_from_yaw_py(box_yaw_rad)

    grasp_rx = approach_dist_m * fwd_x
    grasp_ry = approach_dist_m * fwd_y
    end_rx = box_end_x - foot_standoff_x * fwd_x
    end_ry = box_end_y - foot_standoff_x * fwd_y

    prior_joints = list(DEFAULT_JOINT_POS_LIST) if source_joint_prior is None else list(source_joint_prior)
    cur_joints = list(prior_joints)

    joint_pos_seq: list[list[float]] = []
    body_pos_seq: list[list[tuple[float, float, float]]] = []
    body_quat_seq: list[list[tuple[float, float, float, float]]] = []
    obj_pos_seq: list[tuple[float, float, float]] = []
    obj_quat_seq: list[tuple[float, float, float, float]] = []
    contact_seq: list[bool] = []
    phase_seq: list[int] = []
    prov_seq: list[int] = []

    feasible_count = 0

    def _squat_pose(
        base_x: float, base_y: float, yaw: float, squat_u: float
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float], float]:
        """Compute ergonomically balanced pelvis pose & waist pitch for crouch depth ``squat_u``."""
        s = max(0.0, min(1.0, squat_u))
        fx, fy = math.cos(yaw), math.sin(yaw)
        rp = (
            base_x - squat_hip_back_x * s * fx,
            base_y - squat_hip_back_x * s * fy,
            _lerp(stand_z, squat_pelvis_z, s),
        )
        pelvis_pitch = _lerp(0.032, 0.62, s)
        waist_pitch = _lerp(0.02, 0.50, s)
        return rp, _qfrom_rpy(0.0, pelvis_pitch, yaw), waist_pitch

    def _record_frame(
        rp: tuple[float, float, float],
        rq: tuple[float, float, float, float],
        lf_pos: tuple[float, float, float],
        lf_quat: tuple[float, float, float, float],
        rf_pos: tuple[float, float, float],
        rf_quat: tuple[float, float, float, float],
        op: tuple[float, float, float],
        oq: tuple[float, float, float, float],
        in_contact: bool,
        phase_name: str,
        prov_name: str,
        *,
        l_palm_target: tuple[float, float, float] | None = None,
        r_palm_target: tuple[float, float, float] | None = None,
        palm_ori_quat: tuple[float, float, float, float] | None = None,
        ori_blend: float = 1.0,
        waist_pitch_prior: float = 0.02,
        direct_arm_joints: list[float] | None = None,
        arm_seed_override: list[float] | None = None,
    ) -> Any:
        nonlocal cur_joints, feasible_count
        # Deterministic per-frame seed (NEVER accumulate leg deltas across frames!)
        seed_j = list(prior_joints)
        seed_j[12] = 0.0
        seed_j[13] = 0.0
        seed_j[14] = waist_pitch_prior
        if arm_seed_override is not None:
            seed_j[15:29] = list(arm_seed_override)
        elif l_palm_target is not None or r_palm_target is not None:
            # Warm-start arms smoothly from previous frame for continuous IK trajectories
            seed_j[15:29] = list(cur_joints[15:29])

        frame_prior = list(prior_joints)
        frame_prior[12] = 0.0
        frame_prior[13] = 0.0
        frame_prior[14] = waist_pitch_prior

        if l_palm_target is not None or r_palm_target is not None:
            targets = WholeBodyIKTargets(
                left_palm_pos_w=l_palm_target,
                right_palm_pos_w=r_palm_target,
                left_foot_pos_w=lf_pos,
                right_foot_pos_w=rf_pos,
                left_foot_quat_w=lf_quat,
                right_foot_quat_w=rf_quat,
                box_quat_w=palm_ori_quat,
                ori_blend=ori_blend,
            )
            ik = solve_whole_body_ik(
                init_root_pos_w=rp,
                init_root_quat_w=rq,
                init_joint_pos=seed_j,
                targets=targets,
                source_joint_prior=frame_prior,
                max_iters=10,
                prior_weight=0.015,
                smooth_weight=0.04,
                tol_m=0.003,
                box_spec=box_spec,
            )
            cur_joints = list(ik.joint_pos)
            fk = ik.fk
            if ik.feasible:
                feasible_count += 1
        else:
            # Non-grasp frame: solve exact 6-DoF leg IK for both feet + apply direct smooth arm pose
            seed_j[0:6] = solve_leg_ik(rp, rq, lf_pos, lf_quat, "left")
            seed_j[6:12] = solve_leg_ik(rp, rq, rf_pos, rf_quat, "right")
            if direct_arm_joints is not None:
                seed_j[15:29] = list(direct_arm_joints)
            # Enforce exact ground contact (lowest sole point == 0.000 m) on EVERY frame
            fk0 = g1_forward_kinematics(rp, rq, seed_j)
            min_sole = min(fk0.left_foot_sole_z, fk0.right_foot_sole_z)
            rp_gnd = (rp[0], rp[1], rp[2] - min_sole)
            fk = g1_forward_kinematics(rp_gnd, rq, seed_j)
            cur_joints = list(seed_j)
            feasible_count += 1

        joint_pos_seq.append(list(cur_joints))
        body_pos_seq.append(fk.body_pos_w)
        body_quat_seq.append(fk.body_quat_w)
        obj_pos_seq.append(op)
        obj_quat_seq.append(oq)
        contact_seq.append(in_contact)
        phase_seq.append(PHASE_NAME_TO_ID[phase_name])
        prov_seq.append(PROVENANCE_NAME_TO_ID[prov_name])
        return fk

    # ------------------------------------------------------------------
    # Stage 0: Approach (zero-slip alternating footsteps + natural counter-arm swing)
    # ------------------------------------------------------------------
    def _approach_path(s: float) -> tuple[float, float, float]:
        return (s * grasp_rx, s * grasp_ry, box_yaw_rad)

    approach_frames = _plan_bipedal_walk(
        _approach_path,
        total_len=approach_dist_m,
        step_len=0.25,
        step_height=0.065,
        frames_per_step=22,
        start_half_width=0.1185,
        mid_half_width=0.120,
        end_half_width=squat_half_width,
        start_toe_out=0.0,
        end_toe_out=squat_toe_out,
        stand_z=stand_z,
        sway_amp=0.024,
        bob_amp=0.009,
    )
    # Natural relaxed hanging arm pose for walking & calm standing (avoids stiff outstretched arms)
    relaxed_arms = list(prior_joints[15:29])
    relaxed_arms[0] = 0.16   # left_shoulder_pitch
    relaxed_arms[1] = 0.16   # left_shoulder_roll
    relaxed_arms[3] = 0.98   # left_elbow relaxed downward
    relaxed_arms[7] = 0.16   # right_shoulder_pitch
    relaxed_arms[8] = -0.16  # right_shoulder_roll
    relaxed_arms[10] = 0.98  # right_elbow relaxed downward

    box_start_pos = (box_start_x, box_start_y, z_floor)
    last_fk = None
    for fr in approach_frames:
        arm_j = list(relaxed_arms)
        sig = fr["arm_sig"]
        # Natural opposite-phase walking arm swing (negative shoulder_pitch swings arm forward)
        arm_j[0] = relaxed_arms[0] - 0.28 * sig
        arm_j[3] = relaxed_arms[3] - 0.18 * max(0.0, sig)
        arm_j[7] = relaxed_arms[7] + 0.28 * sig
        arm_j[10] = relaxed_arms[10] - 0.18 * max(0.0, -sig)
        last_fk = _record_frame(
            fr["rp"], fr["rq"],
            fr["lf_pos"], fr["lf_quat"], fr["rf_pos"], fr["rf_quat"],
            box_start_pos, box_quat,
            False, "approach", "procedural",
            waist_pitch_prior=0.02,
            direct_arm_joints=arm_j,
        )

    assert last_fk is not None
    approach_end_lpalm = last_fk.left_palm_pos_w
    approach_end_rpalm = last_fk.right_palm_pos_w

    # Planted squat feet at grasp location (exact match with final approach closing step!)
    grasp_lf_pos, grasp_lf_yaw = _foot_pose_from_center(
        grasp_rx, grasp_ry, box_yaw_rad, +1.0, squat_half_width, squat_toe_out, sole_z
    )
    grasp_rf_pos, grasp_rf_yaw = _foot_pose_from_center(
        grasp_rx, grasp_ry, box_yaw_rad, -1.0, squat_half_width, squat_toe_out, sole_z
    )
    grasp_lf_q = _qfrom_rpy(0.0, 0.0, grasp_lf_yaw)
    grasp_rf_q = _qfrom_rpy(0.0, 0.0, grasp_rf_yaw)

    # ------------------------------------------------------------------
    # Stage 1: Ergonomic Squat & Bilateral ±Y Palm Grasp (feet 100% planted)
    # ------------------------------------------------------------------
    n_grasp_descend = 34
    n_grasp_close = 28
    lat_dir_x = -math.sin(box_yaw_rad)
    lat_dir_y = math.cos(box_yaw_rad)
    lt_pre, rt_pre = compute_bilateral_palm_targets(
        box_start_pos, box_quat, box_spec, retreat_m=0.065, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
    )

    for k in range(n_grasp_descend):
        u = _smoothstep((k + 1) / float(n_grasp_descend))
        rp, rq, wp = _squat_pose(grasp_rx, grasp_ry, box_yaw_rad, u)
        # Arc hands gently outward around front box corners as robot crouches down
        bow = 0.045 * math.sin(math.pi * u)
        lt_raw = _lerp3(approach_end_lpalm, lt_pre, u)
        rt_raw = _lerp3(approach_end_rpalm, rt_pre, u)
        lt = (lt_raw[0] + bow * lat_dir_x, lt_raw[1] + bow * lat_dir_y, lt_raw[2])
        rt = (rt_raw[0] - bow * lat_dir_x, rt_raw[1] - bow * lat_dir_y, rt_raw[2])
        _record_frame(
            rp, rq, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            box_start_pos, box_quat, False, "grasp", "retargeted",
            l_palm_target=lt, r_palm_target=rt,
            palm_ori_quat=box_quat,
            ori_blend=_smoothstep((u - 0.12) / 0.65),
            waist_pitch_prior=wp,
        )

    for k in range(n_grasp_close):
        u_close = _smoothstep(min(1.0, (k + 1) / 10.0))
        retreat = 0.065 * (1.0 - u_close)
        rp, rq, wp = _squat_pose(grasp_rx, grasp_ry, box_yaw_rad, 1.0)
        lt, rt = compute_bilateral_palm_targets(
            box_start_pos, box_quat, box_spec, retreat_m=retreat, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            box_start_pos, box_quat, u_close >= 0.90, "grasp", "retargeted",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=box_quat, waist_pitch_prior=wp,
        )

    # ------------------------------------------------------------------
    # Stage 2: Level Vertical Lift (smooth 1.40 s lift keeping acceleration mild for flat palms)
    # ------------------------------------------------------------------
    n_lift = 70
    for k in range(n_lift):
        u = _smoothstep((k + 1) / float(n_lift))
        rp, rq, wp = _squat_pose(grasp_rx, grasp_ry, box_yaw_rad, 1.0 - u)
        # Keep box completely level while smoothly tucking 3 cm closer to torso once upright
        cur_standoff = _lerp(foot_standoff_x, carry_standoff_x, u)
        ox = grasp_rx + cur_standoff * fwd_x
        oy = grasp_ry + cur_standoff * fwd_y
        oz = _lerp(z_floor, carry_height_m, u)
        op = (ox, oy, oz)
        z_f = _lerp(grasp_z_frac, 0.10, u)
        lt, rt = compute_bilateral_palm_targets(
            op, box_quat, box_spec, retreat_m=0.0, z_frac=z_f, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            op, box_quat, True, "lift", "retargeted",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=box_quat, waist_pitch_prior=wp,
        )

    # ------------------------------------------------------------------
    # Stage 3: Level Loaded Carry (zero-slip alternating footsteps, smooth steered heading)
    # ------------------------------------------------------------------
    carry_len = math.hypot(carry_dist_m, carry_lateral_m)
    # Gentle smooth yaw turn into lateral drift (max +/- 0.25 rad) returning cleanly to box_yaw_rad
    mid_yaw_delta = max(-0.26, min(0.26, 0.55 * math.atan2(carry_lateral_m, max(0.35, carry_dist_m))))

    def _carry_path(s: float) -> tuple[float, float, float]:
        u = _smoothstep(s)
        cx = _lerp(grasp_rx, end_rx, u)
        cy = _lerp(grasp_ry, end_ry, u)
        cyaw = box_yaw_rad + mid_yaw_delta * math.sin(math.pi * s)
        return (cx, cy, cyaw)

    carry_frames = _plan_bipedal_walk(
        _carry_path,
        total_len=carry_len,
        step_len=0.23,
        step_height=0.050,
        frames_per_step=25,
        start_half_width=squat_half_width,
        mid_half_width=0.130,
        end_half_width=squat_half_width,
        start_toe_out=squat_toe_out,
        end_toe_out=squat_toe_out,
        stand_z=stand_z,
        sway_amp=0.022,
        bob_amp=0.007,
    )
    for fr in carry_frames:
        cyaw = fr["yaw"]
        cfx, cfy = math.cos(cyaw), math.sin(cyaw)
        # Keep box rigidly carried level in front of torso with subtle vertical breathing matching pelvis
        bob_dz = 0.5 * (fr["rp"][2] - stand_z)
        op = (fr["rp"][0] + carry_standoff_x * cfx, fr["rp"][1] + carry_standoff_x * cfy, carry_height_m + bob_dz)
        oq = quat_from_yaw_py(cyaw)
        lt, rt = compute_bilateral_palm_targets(
            op, oq, box_spec, retreat_m=0.0, z_frac=0.10, x_offset_m=grasp_x_off
        )
        _record_frame(
            fr["rp"], fr["rq"],
            fr["lf_pos"], fr["lf_quat"], fr["rf_pos"], fr["rf_quat"],
            op, oq, True, "carry", "observed",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=oq, waist_pitch_prior=0.02,
        )

    # Planted squat feet at placement location (exact match with final carry closing step!)
    place_lf_pos, place_lf_yaw = _foot_pose_from_center(
        end_rx, end_ry, box_yaw_rad, +1.0, squat_half_width, squat_toe_out, sole_z
    )
    place_rf_pos, place_rf_yaw = _foot_pose_from_center(
        end_rx, end_ry, box_yaw_rad, -1.0, squat_half_width, squat_toe_out, sole_z
    )
    place_lf_q = _qfrom_rpy(0.0, 0.0, place_lf_yaw)
    place_rf_q = _qfrom_rpy(0.0, 0.0, place_rf_yaw)

    # ------------------------------------------------------------------
    # Stage 4: Controlled Soft Place (ergonomic crouch, <= 0.04 m/s touchdown)
    # ------------------------------------------------------------------
    n_place = 70
    for k in range(n_place):
        u_soft = _smoothstep((k + 1) / float(n_place))
        rp, rq, wp = _squat_pose(end_rx, end_ry, box_yaw_rad, u_soft)
        cur_standoff = _lerp(carry_standoff_x, foot_standoff_x, u_soft)
        ox = end_rx + cur_standoff * fwd_x
        oy = end_ry + cur_standoff * fwd_y
        oz = _lerp(carry_height_m, z_floor, u_soft)
        op = (ox, oy, oz)
        z_f = _lerp(0.10, grasp_z_frac, u_soft)
        lt, rt = compute_bilateral_palm_targets(
            op, box_quat, box_spec, retreat_m=0.0, z_frac=z_f, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            op, box_quat, True, "place", "retargeted",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=box_quat, waist_pitch_prior=wp,
        )

    # ------------------------------------------------------------------
    # Stage 5: Symmetric Palm Retreat (>= 7 cm), Smooth Stand-Up & >= 0.50 s Rest
    # ------------------------------------------------------------------
    box_end_pos = (box_end_x, box_end_y, z_floor)
    n_open = 15
    n_stand = 25
    n_rest = 26  # 0.52 s completely stationary rest window

    # 5a. Open both palms cleanly outward while still crouched
    for k in range(n_open):
        u_open = _smoothstep((k + 1) / float(n_open))
        retreat = 0.075 * u_open
        rp, rq, wp = _squat_pose(end_rx, end_ry, box_yaw_rad, 1.0)
        lt, rt = compute_bilateral_palm_targets(
            box_end_pos, box_quat, box_spec, retreat_m=retreat, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            box_end_pos, box_quat, False, "release", "procedural",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=box_quat, waist_pitch_prior=wp,
        )

    open_arm_joints = list(cur_joints[15:29])
    open_waist_pitch = cur_joints[14]

    # 5b. Smoothly stand back up while blending arms to natural relaxed pose (zero snap!)
    for k in range(n_stand):
        u_st = _smoothstep((k + 1) / float(n_stand))
        rp, rq, _ = _squat_pose(end_rx, end_ry, box_yaw_rad, 1.0 - u_st)
        wp = _lerp(open_waist_pitch, 0.02, u_st)
        arm_blend = [_lerp(a, b, u_st) for a, b in zip(open_arm_joints, relaxed_arms)]
        _record_frame(
            rp, rq, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            box_end_pos, box_quat, False, "release", "procedural",
            waist_pitch_prior=wp,
            direct_arm_joints=arm_blend,
        )

    # 5c. Calm upright stationary rest (>= 0.50 s)
    rp_rest, rq_rest, wp_rest = _squat_pose(end_rx, end_ry, box_yaw_rad, 0.0)
    for _ in range(n_rest):
        _record_frame(
            rp_rest, rq_rest, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            box_end_pos, box_quat, False, "release", "procedural",
            waist_pitch_prior=wp_rest,
            direct_arm_joints=list(relaxed_arms),
        )

    T = len(joint_pos_seq)
    # Compute finite-difference joint velocities & body/object velocities at 50 Hz
    joint_vel_seq: list[list[float]] = []
    for i in range(T):
        i0 = max(0, i - 1)
        i1 = min(T - 1, i + 1)
        h = dt if (i == 0 or i == T - 1) else 2.0 * dt
        joint_vel_seq.append([(joint_pos_seq[i1][j] - joint_pos_seq[i0][j]) / h for j in range(NUM_JOINTS)])

    body_lin_vel_seq: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * NUM_TRACKED_BODIES for _ in range(T)]
    body_ang_vel_seq: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * NUM_TRACKED_BODIES for _ in range(T)]
    for b in range(NUM_TRACKED_BODIES):
        b_pos = [body_pos_seq[t][b] for t in range(T)]
        b_quat = ensure_quat_continuity([body_quat_seq[t][b] for t in range(T)])
        for t in range(T):
            body_quat_seq[t][b] = b_quat[t]
        b_lv = _finite_diff_vec(b_pos, dt)
        b_av = _finite_diff_angvel(b_quat, dt)
        for t in range(T):
            body_lin_vel_seq[t][b] = b_lv[t]
            body_ang_vel_seq[t][b] = b_av[t]

    obj_quat_seq = ensure_quat_continuity(obj_quat_seq)
    obj_lin_vel_seq = _finite_diff_vec(obj_pos_seq, dt)
    obj_ang_vel_seq = _finite_diff_angvel(obj_quat_seq, dt)

    return SynthesizedClip(
        clip_name=clip_name,
        split=split,
        parent_id=parent_id,
        box_spec=box_spec,
        joint_pos=joint_pos_seq,
        joint_vel=joint_vel_seq,
        body_pos_w=body_pos_seq,
        body_quat_w=body_quat_seq,
        body_lin_vel_w=body_lin_vel_seq,
        body_ang_vel_w=body_ang_vel_seq,
        obj_pos_w=obj_pos_seq,
        obj_quat_w=obj_quat_seq,
        obj_lin_vel_w=obj_lin_vel_seq,
        obj_ang_vel_w=obj_ang_vel_seq,
        contact_labels=contact_seq,
        phase_ids=phase_seq,
        provenance_ids=prov_seq,
        fixed_target_pos=(box_end_x, box_end_y, z_floor),
        fixed_target_quat=box_quat,
        source_start_frame=0,
        feasible_ratio=feasible_count / max(1, T),
        metadata={
            "approach_dist_m": approach_dist_m,
            "carry_dist_m": carry_dist_m,
            "carry_lateral_m": carry_lateral_m,
            "carry_height_m": carry_height_m,
            "box_yaw_rad": box_yaw_rad,
            "seed": seed,
            "num_frames": T,
            "rng_check": rng.random(),
        },
    )


def _finalize_clip_velocities(
    joint_pos_seq: list[list[float]],
    body_pos_seq: list[list[tuple[float, float, float]]],
    body_quat_seq: list[list[tuple[float, float, float, float]]],
    obj_pos_seq: list[tuple[float, float, float]],
    obj_quat_seq: list[tuple[float, float, float, float]],
    dt: float,
    *,
    zero_vel_head_frames: int = 0,
    zero_vel_tail_frames: int = 0,
) -> tuple[
    list[list[float]],
    list[list[tuple[float, float, float]]],
    list[list[tuple[float, float, float]]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float, float]],
]:
    """Compute sign-continuous finite-difference velocities and zero static boundary holds."""
    T = len(joint_pos_seq)
    joint_vel_seq: list[list[float]] = []
    for i in range(T):
        i0 = max(0, i - 1)
        i1 = min(T - 1, i + 1)
        h = dt if (i == 0 or i == T - 1) else 2.0 * dt
        joint_vel_seq.append([(joint_pos_seq[i1][j] - joint_pos_seq[i0][j]) / h for j in range(NUM_JOINTS)])

    body_lin_vel_seq: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * NUM_TRACKED_BODIES for _ in range(T)]
    body_ang_vel_seq: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * NUM_TRACKED_BODIES for _ in range(T)]
    for b in range(NUM_TRACKED_BODIES):
        b_pos = [body_pos_seq[t][b] for t in range(T)]
        b_quat = ensure_quat_continuity([body_quat_seq[t][b] for t in range(T)])
        for t in range(T):
            body_quat_seq[t][b] = b_quat[t]
        b_lv = _finite_diff_vec(b_pos, dt)
        b_av = _finite_diff_angvel(b_quat, dt)
        for t in range(T):
            body_lin_vel_seq[t][b] = b_lv[t]
            body_ang_vel_seq[t][b] = b_av[t]

    obj_quat_cont = ensure_quat_continuity(obj_quat_seq)
    obj_lin_vel_seq = _finite_diff_vec(obj_pos_seq, dt)
    obj_ang_vel_seq = _finite_diff_angvel(obj_quat_cont, dt)

    static_indices: list[int] = []
    if zero_vel_head_frames > 0:
        static_indices.extend(range(0, min(T, zero_vel_head_frames)))
    if zero_vel_tail_frames > 0:
        static_indices.extend(range(max(0, T - zero_vel_tail_frames), T))
    for t in static_indices:
        joint_vel_seq[t] = [0.0] * NUM_JOINTS
        body_lin_vel_seq[t] = [(0.0, 0.0, 0.0)] * NUM_TRACKED_BODIES
        body_ang_vel_seq[t] = [(0.0, 0.0, 0.0)] * NUM_TRACKED_BODIES
        obj_lin_vel_seq[t] = (0.0, 0.0, 0.0)
        obj_ang_vel_seq[t] = (0.0, 0.0, 0.0)

    return joint_vel_seq, body_lin_vel_seq, body_ang_vel_seq, obj_lin_vel_seq, obj_ang_vel_seq, obj_quat_cont


def synthesize_sugar_posed_carrybox_clip(
    clip_name: str,
    box_spec: BoxSpec,
    *,
    robot_start_xy: tuple[float, float],
    robot_start_yaw: float,
    box_start_xy: tuple[float, float],
    box_start_yaw: float,
    box_target_xy: tuple[float, float],
    box_target_yaw: float,
    split: str = "train",
    parent_id: str = "sugar_v6",
    carry_height_m: float = 0.72,
    step_cadence_scale: float = 1.0,
    clamp_preload_m: float = 0.0100,
    grasp_x_off_m: float = 0.0,
    grasp_z_frac: float = 0.0,
    palm_toe_in_rad: float = 0.160,
    palm_pitch_rad: float = 0.26,
    n_init_stand: int = 12,
    n_rest: int = 28,
    n_stand: int = 42,
    regime_name: str = "sugar_v6",
    seed: int = 0,
    source_joint_prior: list[float] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> SynthesizedClip:
    """Synthesize a 50 Hz 6-stage CarryBoxUnified motion anchored to arbitrary 2D start/target poses.

    Uses the full calibrated ``CarryBoxUnified`` carry process (zero-slip C2 walk, ergonomic
    knee-clearing squat, bilateral ±Y preload grasp, level lift, C2 steered carry,
    soft placement, >=7.5 cm retreat & exact zero-velocity rest) while honoring arbitrary
    ``(robot_start, box_start, box_target)`` world coordinates and headings extracted from SUGAR.
    """
    rng = random.Random(seed)
    preload = max(0.0, float(clamp_preload_m))
    n_init_stand = max(2, int(n_init_stand))
    n_rest = max(4, int(n_rest))
    n_stand = max(20, int(n_stand))
    contact_retreat_thresh = -min(0.001, 0.5 * preload) if preload > 0.0 else 0.0
    dt = CTRL_DT
    z_floor = box_spec.half_extents[2]
    sole_z = 0.035
    stand_z = 0.728
    squat_pelvis_z = 0.424
    squat_hip_back_x = 0.048

    foot_standoff_x = box_spec.half_extents[0] + 0.215
    carry_standoff_x = box_spec.half_extents[0] + 0.168
    squat_half_width = max(0.178, box_spec.half_extents[1] + 0.030)
    squat_toe_out = 0.15
    grasp_z_frac = float(grasp_z_frac)
    grasp_x_off = float(grasp_x_off_m)
    palm_toe_in = float(palm_toe_in_rad)
    palm_pitch = float(palm_pitch_rad)

    r0_x, r0_y = float(robot_start_xy[0]), float(robot_start_xy[1])
    init_yaw = _wrap_angle(float(robot_start_yaw))
    b0_x, b0_y = float(box_start_xy[0]), float(box_start_xy[1])
    start_yaw = _wrap_angle(float(box_start_yaw))
    b1_x, b1_y = float(box_target_xy[0]), float(box_target_xy[1])
    end_yaw = _wrap_angle(float(box_target_yaw))

    fwd_x, fwd_y = math.cos(start_yaw), math.sin(start_yaw)
    end_fwd_x, end_fwd_y = math.cos(end_yaw), math.sin(end_yaw)

    grasp_rx = b0_x - foot_standoff_x * fwd_x
    grasp_ry = b0_y - foot_standoff_x * fwd_y
    end_rx = b1_x - foot_standoff_x * end_fwd_x
    end_ry = b1_y - foot_standoff_x * end_fwd_y

    box_start_pos = (b0_x, b0_y, z_floor)
    box_end_pos = (b1_x, b1_y, z_floor)
    box_quat = quat_from_yaw_py(start_yaw)
    end_box_quat = quat_from_yaw_py(end_yaw)

    prior_joints = list(DEFAULT_JOINT_POS_LIST) if source_joint_prior is None else list(source_joint_prior)
    cur_joints = list(prior_joints)

    joint_pos_seq: list[list[float]] = []
    body_pos_seq: list[list[tuple[float, float, float]]] = []
    body_quat_seq: list[list[tuple[float, float, float, float]]] = []
    obj_pos_seq: list[tuple[float, float, float]] = []
    obj_quat_seq: list[tuple[float, float, float, float]] = []
    contact_seq: list[bool] = []
    phase_seq: list[int] = []
    prov_seq: list[int] = []
    feasible_count = 0

    def _squat_pose(
        base_x: float, base_y: float, yaw: float, squat_u: float
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float], float]:
        s = max(0.0, min(1.0, squat_u))
        fx, fy = math.cos(yaw), math.sin(yaw)
        rp = (
            base_x - squat_hip_back_x * s * fx,
            base_y - squat_hip_back_x * s * fy,
            _lerp(stand_z, squat_pelvis_z, s),
        )
        return rp, _qfrom_rpy(0.0, _lerp(0.032, 0.66, s), yaw), _lerp(0.02, 0.51, s)

    def _record_frame(
        rp: tuple[float, float, float],
        rq: tuple[float, float, float, float],
        lf_pos: tuple[float, float, float],
        lf_quat: tuple[float, float, float, float],
        rf_pos: tuple[float, float, float],
        rf_quat: tuple[float, float, float, float],
        op: tuple[float, float, float],
        oq: tuple[float, float, float, float],
        in_contact: bool,
        phase_name: str,
        prov_name: str,
        *,
        l_palm_target: tuple[float, float, float] | None = None,
        r_palm_target: tuple[float, float, float] | None = None,
        palm_ori_quat: tuple[float, float, float, float] | None = None,
        ori_blend: float = 1.0,
        waist_pitch_prior: float = 0.02,
        direct_arm_joints: list[float] | None = None,
        arm_prior_override: list[float] | None = None,
    ) -> Any:
        nonlocal cur_joints, feasible_count
        seed_j = list(prior_joints)
        seed_j[12] = 0.0
        seed_j[13] = 0.0
        seed_j[14] = waist_pitch_prior
        if l_palm_target is not None or r_palm_target is not None:
            seed_j[15:29] = list(cur_joints[15:29])

        frame_prior = list(prior_joints)
        frame_prior[12] = 0.0
        frame_prior[13] = 0.0
        frame_prior[14] = waist_pitch_prior
        if arm_prior_override is not None:
            frame_prior[15:29] = list(arm_prior_override)

        if l_palm_target is not None or r_palm_target is not None:
            targets = WholeBodyIKTargets(
                left_palm_pos_w=l_palm_target,
                right_palm_pos_w=r_palm_target,
                left_foot_pos_w=lf_pos,
                right_foot_pos_w=rf_pos,
                left_foot_quat_w=lf_quat,
                right_foot_quat_w=rf_quat,
                box_quat_w=palm_ori_quat,
                ori_blend=ori_blend,
                palm_toe_in_rad=palm_toe_in,
                palm_pitch_rad=palm_pitch,
                palm_fwd_ori_weight=0.14,
                forearm_clearance_weight=0.40,
                elbow_lat_clearance_m=box_spec.half_extents[1] + 0.088,
                wrist_roll_lat_clearance_m=box_spec.half_extents[1] + 0.054,
                wrist_pitch_lat_clearance_m=box_spec.half_extents[1] + 0.042,
            )
            ik = solve_whole_body_ik(
                init_root_pos_w=rp,
                init_root_quat_w=rq,
                init_joint_pos=seed_j,
                targets=targets,
                source_joint_prior=frame_prior,
                max_iters=14,
                prior_weight=0.015,
                smooth_weight=0.04,
                tol_m=0.003,
                box_spec=box_spec,
            )
            cur_joints = list(ik.joint_pos)
            fk = ik.fk
            if ik.feasible:
                feasible_count += 1
        else:
            seed_j[0:6] = solve_leg_ik(rp, rq, lf_pos, lf_quat, "left")
            seed_j[6:12] = solve_leg_ik(rp, rq, rf_pos, rf_quat, "right")
            if direct_arm_joints is not None:
                seed_j[15:29] = list(direct_arm_joints)
            fk = g1_forward_kinematics(rp, rq, seed_j)
            cur_joints = list(seed_j)
            feasible_count += 1

        joint_pos_seq.append(list(cur_joints))
        body_pos_seq.append(fk.body_pos_w)
        body_quat_seq.append(fk.body_quat_w)
        obj_pos_seq.append(op)
        obj_quat_seq.append(oq)
        contact_seq.append(in_contact)
        phase_seq.append(PHASE_NAME_TO_ID[phase_name])
        prov_seq.append(PROVENANCE_NAME_TO_ID[prov_name])
        return fk

    # Natural relaxed hanging arm pose for walking & calm standing (0.27 rad roll clears thighs on turns)
    relaxed_arms = list(prior_joints[15:29])
    relaxed_arms[0] = 0.16
    relaxed_arms[1] = 0.27
    relaxed_arms[3] = 0.98
    relaxed_arms[7] = 0.16
    relaxed_arms[8] = -0.27
    relaxed_arms[10] = 0.98

    # Stage 0: Approach (calm initial stand + omnidirectional walk + planted settle)
    init_lf_pos, init_lf_yaw = _foot_pose_from_center(r0_x, r0_y, init_yaw, +1.0, 0.1185, 0.0, sole_z)
    init_rf_pos, init_rf_yaw = _foot_pose_from_center(r0_x, r0_y, init_yaw, -1.0, 0.1185, 0.0, sole_z)
    init_lf_q = _qfrom_rpy(0.0, 0.0, init_lf_yaw)
    init_rf_q = _qfrom_rpy(0.0, 0.0, init_rf_yaw)
    init_rp, init_rq, init_wp = _squat_pose(r0_x, r0_y, init_yaw, 0.0)
    for _ in range(n_init_stand):
        _record_frame(
            init_rp, init_rq, init_lf_pos, init_lf_q, init_rf_pos, init_rf_q,
            box_start_pos, box_quat, False, "approach", "procedural",
            waist_pitch_prior=init_wp, direct_arm_joints=list(relaxed_arms),
        )

    cadence = max(0.80, min(1.25, float(step_cadence_scale)))
    app_fps = max(24, int(round(26 * cadence)))
    dx_b = r0_x - b0_x
    dy_b = r0_y - b0_y
    rel_x = dx_b * fwd_x + dy_b * fwd_y
    rel_y = -dx_b * fwd_y + dy_b * fwd_x
    yaw_misalign = abs(_wrap_angle(init_yaw - start_yaw))
    app_chord = math.hypot(grasp_rx - r0_x, grasp_ry - r0_y)

    if yaw_misalign > 0.18 or abs(rel_y) > 0.06 or rel_x > -0.35:
        stage_dist_x = max(0.62, foot_standoff_x + 0.235)
        stage_rx = b0_x - stage_dist_x * fwd_x
        stage_ry = b0_y - stage_dist_x * fwd_y

        seg_x, seg_y = stage_rx - r0_x, stage_ry - r0_y
        seg_l2 = seg_x * seg_x + seg_y * seg_y
        t_proj = max(0.0, min(1.0, ((b0_x - r0_x) * seg_x + (b0_y - r0_y) * seg_y) / max(1e-8, seg_l2)))
        d_seg = math.hypot((r0_x + t_proj * seg_x) - b0_x, (r0_y + t_proj * seg_y) - b0_y)

        if d_seg < 0.56 and math.hypot(r0_x - b0_x, r0_y - b0_y) >= 0.48:
            ang_r = math.atan2(r0_y - b0_y, r0_x - b0_x)
            ang_s = math.atan2(stage_ry - b0_y, stage_rx - b0_x)
            ang_mid = _lerp_angle(ang_r, ang_s, 0.5)
            mid_rx = b0_x + 0.66 * math.cos(ang_mid)
            mid_ry = b0_y + 0.66 * math.sin(ang_mid)
            mid_yaw = _lerp_angle(init_yaw, start_yaw, 0.5)
            path_0a1, len_0a1, yaw_0a1 = _build_steered_walk_path(
                r0_x, r0_y, init_yaw, mid_rx, mid_ry, mid_yaw,
                max_tangent_len=1.00 * max(0.35, math.hypot(mid_rx - r0_x, mid_ry - r0_y)),
            )
            path_0a2, len_0a2, yaw_0a2 = _build_steered_walk_path(
                mid_rx, mid_ry, mid_yaw, stage_rx, stage_ry, start_yaw,
                max_tangent_len=1.00 * max(0.35, math.hypot(stage_rx - mid_rx, stage_ry - mid_ry)),
            )
            frames_0a = _plan_bipedal_walk(
                path_0a1,
                total_len=len_0a1,
                step_len=0.21,
                step_height=0.042,
                frames_per_step=app_fps,
                start_half_width=0.1185,
                mid_half_width=0.125,
                end_half_width=0.135,
                start_toe_out=0.0,
                end_toe_out=0.04,
                stand_z=stand_z,
                sway_amp=0.020,
                bob_amp=0.005,
                min_steps=max(3, int(math.ceil(yaw_0a1 / 0.20))),
            ) + _plan_bipedal_walk(
                path_0a2,
                total_len=len_0a2,
                step_len=0.21,
                step_height=0.042,
                frames_per_step=app_fps,
                start_half_width=0.135,
                mid_half_width=0.135,
                end_half_width=0.135,
                start_toe_out=0.04,
                end_toe_out=0.04,
                stand_z=stand_z,
                sway_amp=0.020,
                bob_amp=0.005,
                min_steps=max(3, int(math.ceil(yaw_0a2 / 0.20))),
            )
        else:
            path_0a, len_0a, yaw_0a = _build_steered_walk_path(
                r0_x, r0_y, init_yaw, stage_rx, stage_ry, start_yaw,
                max_tangent_len=1.00 * max(0.35, math.hypot(stage_rx - r0_x, stage_ry - r0_y)),
            )
            frames_0a = _plan_bipedal_walk(
                path_0a,
                total_len=len_0a,
                step_len=0.21,
                step_height=0.042,
                frames_per_step=app_fps,
                start_half_width=0.1185,
                mid_half_width=0.125,
                end_half_width=0.135,
                start_toe_out=0.0,
                end_toe_out=0.04,
                stand_z=stand_z,
                sway_amp=0.020,
                bob_amp=0.005,
                min_steps=max(4, int(math.ceil(yaw_0a / 0.20))),
            )

        path_0b, len_0b, _ = _build_steered_walk_path(
            stage_rx, stage_ry, start_yaw, grasp_rx, grasp_ry, start_yaw,
            max_tangent_len=0.35,
        )
        frames_0b = _plan_bipedal_walk(
            path_0b,
            total_len=len_0b,
            step_len=0.20,
            step_height=0.042,
            frames_per_step=app_fps,
            start_half_width=0.135,
            mid_half_width=0.150,
            end_half_width=squat_half_width,
            start_toe_out=0.04,
            end_toe_out=squat_toe_out,
            stand_z=stand_z,
            sway_amp=0.015,
            bob_amp=0.004,
            min_steps=2,
        )
        approach_frames = frames_0a + frames_0b
    else:
        _app_path, app_prog_len, app_yaw_travel = _build_steered_walk_path(
            r0_x, r0_y, init_yaw, grasp_rx, grasp_ry, start_yaw,
            max_tangent_len=1.00 * max(0.35, app_chord),
        )
        app_min_steps = max(4, int(math.ceil(app_yaw_travel / 0.20)))
        approach_frames = _plan_bipedal_walk(
            _app_path,
            total_len=app_prog_len,
            step_len=0.21,
            step_height=0.042,
            frames_per_step=app_fps,
            start_half_width=0.1185,
            mid_half_width=0.125,
            end_half_width=squat_half_width,
            start_toe_out=0.0,
            end_toe_out=squat_toe_out,
            stand_z=stand_z,
            sway_amp=0.020,
            bob_amp=0.005,
            min_steps=app_min_steps,
        )
    swing_scale = min(1.0, app_chord / 0.75)
    _sp_eps = math.sqrt(0.08)
    for fr in approach_frames:
        arm_j = list(relaxed_arms)
        sig = fr["arm_sig"] * swing_scale
        s_pos = 0.5 * (math.sqrt(sig * sig + 0.08) + sig - _sp_eps)
        s_neg = 0.5 * (math.sqrt(sig * sig + 0.08) - sig - _sp_eps)
        arm_j[0] = relaxed_arms[0] - 0.28 * sig
        arm_j[3] = relaxed_arms[3] - 0.18 * s_pos
        arm_j[7] = relaxed_arms[7] + 0.28 * sig
        arm_j[10] = relaxed_arms[10] - 0.18 * s_neg
        _record_frame(
            fr["rp"], fr["rq"],
            fr["lf_pos"], fr["lf_quat"], fr["rf_pos"], fr["rf_quat"],
            box_start_pos, box_quat, False, "approach", "procedural",
            waist_pitch_prior=0.02, direct_arm_joints=arm_j,
        )

    grasp_lf_pos, grasp_lf_yaw = _foot_pose_from_center(
        grasp_rx, grasp_ry, start_yaw, +1.0, squat_half_width, squat_toe_out, sole_z
    )
    grasp_rf_pos, grasp_rf_yaw = _foot_pose_from_center(
        grasp_rx, grasp_ry, start_yaw, -1.0, squat_half_width, squat_toe_out, sole_z
    )
    grasp_lf_q = _qfrom_rpy(0.0, 0.0, grasp_lf_yaw)
    grasp_rf_q = _qfrom_rpy(0.0, 0.0, grasp_rf_yaw)

    # Planted double-support settle before squatting
    n_pre_squat_settle = 6
    rp_grasp0, rq_grasp0, wp_grasp0 = _squat_pose(grasp_rx, grasp_ry, start_yaw, 0.0)
    last_fk = None
    for _ in range(n_pre_squat_settle):
        last_fk = _record_frame(
            rp_grasp0, rq_grasp0, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            box_start_pos, box_quat, False, "approach", "procedural",
            waist_pitch_prior=wp_grasp0, direct_arm_joints=list(relaxed_arms),
        )
    assert last_fk is not None
    approach_end_lpalm = last_fk.left_palm_pos_w
    approach_end_rpalm = last_fk.right_palm_pos_w

    # Stage 1: Ergonomic Squat & Bilateral ±Y Palm Grasp with inward preload
    n_grasp_descend = 42
    n_grasp_close = 28
    lat_dir_x = -math.sin(start_yaw)
    lat_dir_y = math.cos(start_yaw)
    lt_pre, rt_pre = compute_bilateral_palm_targets(
        box_start_pos, box_quat, box_spec, retreat_m=0.065, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
    )
    for k in range(n_grasp_descend):
        u_lin = (k + 1) / float(n_grasp_descend)
        u = _smoothstep(u_lin)
        rp, rq, wp = _squat_pose(grasp_rx, grasp_ry, start_yaw, u)
        arc_env = _c2_swing_arch(u_lin)
        bow_lat = 0.120 * arc_env
        bow_fwd = 0.030 * arc_env
        lt_raw = _lerp3(approach_end_lpalm, lt_pre, u)
        rt_raw = _lerp3(approach_end_rpalm, rt_pre, u)
        lt = (lt_raw[0] + bow_lat * lat_dir_x + bow_fwd * fwd_x, lt_raw[1] + bow_lat * lat_dir_y + bow_fwd * fwd_y, lt_raw[2])
        rt = (rt_raw[0] - bow_lat * lat_dir_x + bow_fwd * fwd_x, rt_raw[1] - bow_lat * lat_dir_y + bow_fwd * fwd_y, rt_raw[2])
        arm_prior_k = [_lerp(a, b, u) for a, b in zip(relaxed_arms, prior_joints[15:29])]
        _record_frame(
            rp, rq, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            box_start_pos, box_quat, False, "grasp", "retargeted",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=box_quat,
            ori_blend=_smoothstep((u_lin - 0.08) / 0.78), waist_pitch_prior=wp,
            arm_prior_override=arm_prior_k,
        )

    for k in range(n_grasp_close):
        u_close = _smoothstep(min(1.0, (k + 1) / 16.0))
        retreat = 0.065 * (1.0 - u_close) - preload * u_close
        rp, rq, wp = _squat_pose(grasp_rx, grasp_ry, start_yaw, 1.0)
        lt, rt = compute_bilateral_palm_targets(
            box_start_pos, box_quat, box_spec, retreat_m=retreat, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            box_start_pos, box_quat, retreat <= contact_retreat_thresh, "grasp", "retargeted",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=box_quat, waist_pitch_prior=wp,
        )

    # Stage 2: Level Vertical Lift + brief static post-lift hold
    n_lift = 64
    for k in range(n_lift):
        u = _smoothstep((k + 1) / float(n_lift))
        rp, rq, wp = _squat_pose(grasp_rx, grasp_ry, start_yaw, 1.0 - u)
        cur_standoff = _lerp(foot_standoff_x, carry_standoff_x, u)
        op = (grasp_rx + cur_standoff * fwd_x, grasp_ry + cur_standoff * fwd_y, _lerp(z_floor, carry_height_m, u))
        lt, rt = compute_bilateral_palm_targets(
            op, box_quat, box_spec, retreat_m=-preload, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            op, box_quat, True, "lift", "retargeted",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=box_quat, waist_pitch_prior=wp,
        )

    op_lifted = (grasp_rx + carry_standoff_x * fwd_x, grasp_ry + carry_standoff_x * fwd_y, carry_height_m)
    lt_lifted, rt_lifted = compute_bilateral_palm_targets(
        op_lifted, box_quat, box_spec, retreat_m=-preload, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
    )
    for _ in range(8):
        _record_frame(
            rp_grasp0, rq_grasp0, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            op_lifted, box_quat, True, "lift", "retargeted",
            l_palm_target=lt_lifted, r_palm_target=rt_lifted, palm_ori_quat=box_quat, waist_pitch_prior=wp_grasp0,
        )

    # Stage 3: Omnidirectional Level Loaded Carry
    carry_fps = max(24, int(round(26 * cadence)))
    carry_chord = math.hypot(end_rx - grasp_rx, end_ry - grasp_ry)
    _carry_path, carry_prog_len, carry_yaw_travel = _build_steered_walk_path(
        grasp_rx, grasp_ry, start_yaw, end_rx, end_ry, end_yaw,
        max_tangent_len=1.00 * max(0.35, carry_chord),
    )
    carry_min_steps = max(4, int(math.ceil(carry_yaw_travel / 0.19)))
    carry_frames = _plan_bipedal_walk(
        _carry_path,
        total_len=carry_prog_len,
        step_len=0.20,
        step_height=0.042,
        frames_per_step=carry_fps,
        start_half_width=squat_half_width,
        mid_half_width=0.134,
        end_half_width=squat_half_width,
        start_toe_out=squat_toe_out,
        end_toe_out=squat_toe_out,
        stand_z=stand_z,
        sway_amp=0.018,
        bob_amp=0.004,
        min_steps=carry_min_steps,
    )
    for fr in carry_frames:
        cyaw = fr["yaw"]
        cfx, cfy = math.cos(cyaw), math.sin(cyaw)
        bob_dz = 0.5 * (fr["rp"][2] - stand_z)
        op = (fr["rp"][0] + carry_standoff_x * cfx, fr["rp"][1] + carry_standoff_x * cfy, carry_height_m + bob_dz)
        oq = quat_from_yaw_py(cyaw)
        lt, rt = compute_bilateral_palm_targets(
            op, oq, box_spec, retreat_m=-preload, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
        )
        _record_frame(
            fr["rp"], fr["rq"],
            fr["lf_pos"], fr["lf_quat"], fr["rf_pos"], fr["rf_quat"],
            op, oq, True, "carry", "observed",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=oq, waist_pitch_prior=0.02,
        )

    place_lf_pos, place_lf_yaw = _foot_pose_from_center(
        end_rx, end_ry, end_yaw, +1.0, squat_half_width, squat_toe_out, sole_z
    )
    place_rf_pos, place_rf_yaw = _foot_pose_from_center(
        end_rx, end_ry, end_yaw, -1.0, squat_half_width, squat_toe_out, sole_z
    )
    place_lf_q = _qfrom_rpy(0.0, 0.0, place_lf_yaw)
    place_rf_q = _qfrom_rpy(0.0, 0.0, place_rf_yaw)

    rp_place0, rq_place0, wp_place0 = _squat_pose(end_rx, end_ry, end_yaw, 0.0)
    op_pre_place = (end_rx + carry_standoff_x * end_fwd_x, end_ry + carry_standoff_x * end_fwd_y, carry_height_m)
    lt_pre_place, rt_pre_place = compute_bilateral_palm_targets(
        op_pre_place, end_box_quat, box_spec, retreat_m=-preload, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
    )
    for _ in range(8):
        _record_frame(
            rp_place0, rq_place0, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            op_pre_place, end_box_quat, True, "carry", "observed",
            l_palm_target=lt_pre_place, r_palm_target=rt_pre_place, palm_ori_quat=end_box_quat, waist_pitch_prior=wp_place0,
        )

    # Stage 4: Controlled Soft Place (touchdown <= 0.025 m/s) + 4 frames settled hold
    n_place = 68
    for k in range(n_place):
        u_soft = _smoothstep((k + 1) / float(n_place))
        rp, rq, wp = _squat_pose(end_rx, end_ry, end_yaw, u_soft)
        cur_standoff = _lerp(carry_standoff_x, foot_standoff_x, u_soft)
        op = (end_rx + cur_standoff * end_fwd_x, end_ry + cur_standoff * end_fwd_y, _lerp(carry_height_m, z_floor, u_soft))
        lt, rt = compute_bilateral_palm_targets(
            op, end_box_quat, box_spec, retreat_m=-preload, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            op, end_box_quat, True, "place", "retargeted",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=end_box_quat, waist_pitch_prior=wp,
        )

    rp_squat_end, rq_squat_end, wp_squat_end = _squat_pose(end_rx, end_ry, end_yaw, 1.0)
    lt_placed, rt_placed = compute_bilateral_palm_targets(
        box_end_pos, end_box_quat, box_spec, retreat_m=-preload, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
    )
    for _ in range(4):
        _record_frame(
            rp_squat_end, rq_squat_end, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            box_end_pos, end_box_quat, True, "place", "retargeted",
            l_palm_target=lt_placed, r_palm_target=rt_placed, palm_ori_quat=end_box_quat, waist_pitch_prior=wp_squat_end,
        )

    # Stage 5: Symmetric Palm Retreat (>= 7.5 cm), Smooth Stand-Up & Calm Zero-Vel Rest
    n_open = 18
    for k in range(n_open):
        u_open = _smoothstep((k + 1) / float(n_open))
        retreat = -preload + (0.075 + preload) * u_open
        lt, rt = compute_bilateral_palm_targets(
            box_end_pos, end_box_quat, box_spec, retreat_m=retreat, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp_squat_end, rq_squat_end, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            box_end_pos, end_box_quat, False, "release", "procedural",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=end_box_quat, waist_pitch_prior=wp_squat_end,
        )

    open_arm_joints = list(cur_joints[15:29])
    open_waist_pitch = cur_joints[14]
    for k in range(n_stand):
        u_lin = (k + 1) / float(n_stand)
        u_st = _smoothstep(u_lin)
        rp, rq, _ = _squat_pose(end_rx, end_ry, end_yaw, 1.0 - u_st)
        wp = _lerp(open_waist_pitch, 0.02, u_st)
        arm_blend = [_lerp(a, b, u_st) for a, b in zip(open_arm_joints, relaxed_arms)]
        clear_roll = 0.16 * _c2_swing_arch(u_lin)
        arm_blend[1] += clear_roll
        arm_blend[8] -= clear_roll
        _record_frame(
            rp, rq, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            box_end_pos, end_box_quat, False, "release", "procedural",
            waist_pitch_prior=wp, direct_arm_joints=arm_blend,
        )

    rp_rest, rq_rest, wp_rest = _squat_pose(end_rx, end_ry, end_yaw, 0.0)
    for _ in range(n_rest):
        _record_frame(
            rp_rest, rq_rest, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            box_end_pos, end_box_quat, False, "release", "procedural",
            waist_pitch_prior=wp_rest, direct_arm_joints=list(relaxed_arms),
        )

    joint_vel_seq, body_lin_vel_seq, body_ang_vel_seq, obj_lin_vel_seq, obj_ang_vel_seq, obj_quat_seq = (
        _finalize_clip_velocities(
            joint_pos_seq,
            body_pos_seq,
            body_quat_seq,
            obj_pos_seq,
            obj_quat_seq,
            dt,
            zero_vel_head_frames=n_init_stand - 1,
            zero_vel_tail_frames=n_rest - 1,
        )
    )
    T = len(joint_pos_seq)
    meta: dict[str, Any] = {
        "regime": str(regime_name),
        "n_init_stand": n_init_stand,
        "n_rest": n_rest,
        "n_stand": n_stand,
        "robot_start_xy": [r0_x, r0_y],
        "robot_start_yaw_rad": init_yaw,
        "box_start_xy": [b0_x, b0_y],
        "box_start_yaw_rad": start_yaw,
        "box_target_xy": [b1_x, b1_y],
        "box_target_yaw_rad": end_yaw,
        "approach_dist_m": float(math.hypot(b0_x - r0_x, b0_y - r0_y)),
        "carry_dist_m": float(math.hypot(b1_x - b0_x, b1_y - b0_y)),
        "carry_yaw_delta_rad": _wrap_angle(end_yaw - start_yaw),
        "carry_height_m": float(carry_height_m),
        "step_cadence_scale": float(step_cadence_scale),
        "clamp_preload_m": preload,
        "grasp_x_off_m": grasp_x_off,
        "grasp_z_frac": grasp_z_frac,
        "palm_toe_in_rad": palm_toe_in,
        "palm_pitch_rad": palm_pitch,
        "carry_standoff_x_m": carry_standoff_x,
        "seed": seed,
        "num_frames": T,
        "rng_check": rng.random(),
    }
    if extra_metadata:
        meta.update(extra_metadata)

    return SynthesizedClip(
        clip_name=clip_name,
        split=split,
        parent_id=parent_id,
        box_spec=box_spec,
        joint_pos=joint_pos_seq,
        joint_vel=joint_vel_seq,
        body_pos_w=body_pos_seq,
        body_quat_w=body_quat_seq,
        body_lin_vel_w=body_lin_vel_seq,
        body_ang_vel_w=body_ang_vel_seq,
        obj_pos_w=obj_pos_seq,
        obj_quat_w=obj_quat_seq,
        obj_lin_vel_w=obj_lin_vel_seq,
        obj_ang_vel_w=obj_ang_vel_seq,
        contact_labels=contact_seq,
        phase_ids=phase_seq,
        provenance_ids=prov_seq,
        fixed_target_pos=(b1_x, b1_y, z_floor),
        fixed_target_quat=end_box_quat,
        source_start_frame=0,
        feasible_ratio=feasible_count / max(1, T),
        metadata=meta,
    )


def parse_omniretarget_qpos(path: Path | str) -> dict[str, Any]:
    """Load an OmniRetarget 30 Hz ``qpos[T, 43]`` clip (``.npz`` or ``.pkl``)."""
    import numpy as np

    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=True) as data:
            qpos = data["qpos"] if "qpos" in data else data[list(data.keys())[0]]
    else:
        with p.open("rb") as f:
            raw = pickle.load(f)
        qpos = raw["qpos"] if isinstance(raw, dict) and "qpos" in raw else raw
    arr = np.asarray(qpos, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 43:
        raise ValueError(f"Expected OmniRetarget qpos shape [T, >=43], got {arr.shape} in {p}")
    return {
        "obj_quat": arr[:, 0:4],
        "obj_pos": arr[:, 4:7],
        "root_quat": arr[:, 7:11],
        "root_pos": arr[:, 11:14],
        "joint_pos": arr[:, 14:43],
        "num_frames": int(arr.shape[0]),
    }


def export_motion_clip(clip: SynthesizedClip, clip_dir: Path | str, *, compressed: bool = False) -> Path:
    """Export a ``SynthesizedClip`` into SUGAR's exact per-motion folder layout."""
    import numpy as np

    out_dir = Path(clip_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    savez_fn = np.savez_compressed if compressed else np.savez

    savez_fn(
        out_dir / "robot_50hz.npz",
        joint_pos=np.asarray(clip.joint_pos, dtype=np.float32),
        joint_vel=np.asarray(clip.joint_vel, dtype=np.float32),
        body_pos_w=np.asarray(clip.body_pos_w, dtype=np.float32),
        body_quat_w=np.asarray(clip.body_quat_w, dtype=np.float32),
        body_lin_vel_w=np.asarray(clip.body_lin_vel_w, dtype=np.float32),
        body_ang_vel_w=np.asarray(clip.body_ang_vel_w, dtype=np.float32),
        source_start_frame=np.int64(clip.source_start_frame),
        joint_order=np.asarray("sdk"),
    )

    obj_rot_mats = np.asarray([quat_to_rotmat_list(q) for q in clip.obj_quat_w], dtype=np.float32)
    obj_payload = {
        "obj_trans": np.asarray(clip.obj_pos_w, dtype=np.float32),
        "obj_rot": obj_rot_mats,
        "obj_lin_vel": np.asarray(clip.obj_lin_vel_w, dtype=np.float32),
        "obj_ang_vel": np.asarray(clip.obj_ang_vel_w, dtype=np.float32),
    }
    with (out_dir / "obj_motion_global_50hz.pkl").open("wb") as f:
        pickle.dump(obj_payload, f)

    np.save(out_dir / "contact_labels_50hz.npy", np.asarray(clip.contact_labels, dtype=np.bool_))

    np.savez(
        out_dir / "phase_meta_50hz.npz",
        phase_id=np.asarray(clip.phase_ids, dtype=np.int32),
        provenance_id=np.asarray(clip.provenance_ids, dtype=np.int32),
        fixed_target_pos=np.asarray(clip.fixed_target_pos, dtype=np.float32),
        fixed_target_quat=np.asarray(clip.fixed_target_quat, dtype=np.float32),
        source_start_frame=np.int64(clip.source_start_frame),
        source_motion_name=np.asarray(clip.clip_name),
        split=np.asarray(clip.split),
        parent_id=np.asarray(clip.parent_id),
        box_spec_sha256=np.asarray(clip.box_spec.sha256()),
        mirrored=np.bool_(bool(clip.metadata.get("mirrored", False))),
        mirror_source_clip=np.asarray(str(clip.metadata.get("mirror_source_clip", ""))),
    )

    (out_dir / "source_motion_name.txt").write_text(f"{clip.clip_name}\n", encoding="utf-8")
    (out_dir / "clip_meta.json").write_text(
        json.dumps(
            {
                "clip_name": clip.clip_name,
                "split": clip.split,
                "parent_id": clip.parent_id,
                "num_frames": len(clip.joint_pos),
                "feasible_ratio": clip.feasible_ratio,
                "fixed_target_pos": list(clip.fixed_target_pos),
                "fixed_target_quat": list(clip.fixed_target_quat),
                "source_start_frame": clip.source_start_frame,
                "box_spec_sha256": clip.box_spec.sha256(),
                **clip.metadata,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return out_dir
