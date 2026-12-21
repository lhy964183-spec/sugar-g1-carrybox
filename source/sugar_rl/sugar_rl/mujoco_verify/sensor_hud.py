"""Low-overhead live 2x2 quad-sensor dashboard for MuJoCo ``--sim2real-onboard``.

Visualizes all four Unitree ``G1_edu_u2`` onboard sensor modalities:
  1) Intel RealSense D435i RGB color camera (head camera / YOLOE pickup)
  2) Intel RealSense D435i Depth camera (424x240 pseudo-color + 3D fused box overlay)
  3) Livox Mid-360 3D LiDAR + FAST-LIO2 top-down map (0.65m blind ring, point hits, LIO trail)
  4) 500Hz Pelvis IMU + 29-DoF Encoders / Rubber-Palm & Leg FK proprioception

Pure NumPy + OpenCV (zero ``torch``, ``isaaclab``, or ``omni`` imports).
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import subprocess
import sys
import threading
from typing import Any, Sequence

if "--tk-viewer" not in sys.argv:
    import cv2
    import numpy as np
else:
    def _run_tk_viewer_subprocess(title: str, refresh_ms: int) -> None:
        """Child process entrypoint: owns ``tk.Tk()`` strictly on its main thread."""
        import tkinter as tk

        root = tk.Tk()
        root.title(str(title))
        root.resizable(False, False)
        root.configure(bg="#121418")
        label = tk.Label(root, bg="#121418", borderwidth=0, highlightthickness=0)
        label.pack()

        lock = threading.Lock()
        state: dict[str, Any] = {"frame": None, "seq": 0, "shown": -1, "eof": False, "photo": None, "closed": False}

        def _read_exact(stream: Any, n: int) -> bytes | None:
            buf = bytearray()
            while len(buf) < n:
                chunk = stream.read(n - len(buf))
                if not chunk:
                    return None
                buf.extend(chunk)
            return bytes(buf)

        def _reader_loop() -> None:
            stdin_b = sys.stdin.buffer
            while True:
                hdr = _read_exact(stdin_b, 12)
                if hdr is None:
                    break
                w, h, nbytes = struct.unpack("<III", hdr)
                payload = _read_exact(stdin_b, nbytes)
                if payload is None:
                    break
                with lock:
                    state["frame"] = (int(w), int(h), payload)
                    state["seq"] += 1
            with lock:
                state["eof"] = True

        def _shutdown() -> None:
            if state["closed"]:
                return
            state["closed"] = True
            try:
                label.configure(image="")
            except Exception:
                pass
            state["photo"] = None
            try:
                root.destroy()
            except Exception:
                pass

        root.protocol("WM_DELETE_WINDOW", _shutdown)
        reader = threading.Thread(target=_reader_loop, name="SensorHUDReader", daemon=True)
        reader.start()

        def _refresh() -> None:
            frame = None
            seq_now = -1
            eof_now = False
            with lock:
                eof_now = bool(state["eof"])
                if state["frame"] is not None and state["seq"] != state["shown"]:
                    frame = state["frame"]
                    seq_now = state["seq"]
            if frame is not None:
                w, h, rgb_bytes = frame
                try:
                    ppm_hdr = f"P6 {w} {h} 255\n".encode("ascii")
                    img = tk.PhotoImage(data=ppm_hdr + rgb_bytes, format="PPM")
                    label.configure(image=img)
                    state["photo"] = img
                    state["shown"] = seq_now
                except Exception:
                    pass
            if eof_now or state["closed"]:
                _shutdown()
                return
            root.after(max(16, int(refresh_ms)), _refresh)

        sys.stdout.write("READY\n")
        sys.stdout.flush()
        root.after(max(16, int(refresh_ms)), _refresh)
        root.mainloop()

    _idx = sys.argv.index("--tk-viewer")
    _title = sys.argv[_idx + 1] if len(sys.argv) > _idx + 1 else "G1 Onboard Quad-Sensor View"
    _ms = int(sys.argv[_idx + 2]) if len(sys.argv) > _idx + 2 else 33
    _run_tk_viewer_subprocess(_title, _ms)
    raise SystemExit(0)

# 12 box edges connecting 8 corners in local box frame:
#   0:(-,-,-), 1:(+,-,-), 2:(+,+,-), 3:(-,+,-),
#   4:(-,-,+), 5:(+,-,+), 6:(+,+,+), 7:(-,+,+)
_BOX_CORNERS_SIGN = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

_FSM_COLORS_BGR = {
    "VISION_TRACK": (90, 235, 100),
    "NEAR_APPROACH_HOLD": (255, 110, 210),
    "BLIND_FK_LOCK": (35, 195, 255),
    "RELEASE_HOLD": (255, 200, 70),
}


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    qn = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(qn))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = qn / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _roll_pitch_deg_from_proj_grav(proj_grav: np.ndarray) -> tuple[float, float]:
    gx, gy, gz = float(proj_grav[0]), float(proj_grav[1]), float(proj_grav[2])
    pitch_rad = math.atan2(gx, -gz)
    roll_rad = math.atan2(-gy, math.hypot(gx, gz))
    return math.degrees(roll_rad), math.degrees(pitch_rad)


def _colorize_depth(depth_m: np.ndarray | None, width: int = 424, height: int = 240) -> np.ndarray:
    if depth_m is None or depth_m.size == 0:
        img = np.full((height, width, 3), 24, dtype=np.uint8)
        cv2.putText(img, "NO DEPTH FRAME", (118, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1, cv2.LINE_AA)
        return img
    d = np.asarray(depth_m, dtype=np.float32)
    if d.shape[:2] != (height, width):
        d = cv2.resize(d, (width, height), interpolation=cv2.INTER_NEAREST)
    valid = np.isfinite(d) & (d >= 0.25) & (d <= 2.40)
    norm = np.clip((d - 0.25) / (2.40 - 0.25), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    cmap = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    cmap[~valid] = (24, 24, 24)
    return cmap


def _draw_projected_box(
    panel_bgr: np.ndarray,
    *,
    box_pos_b: np.ndarray,
    box_quat_b: np.ndarray,
    box_dims_xyz: tuple[float, float, float],
    T_torso_from_opt: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    color_bgr: tuple[int, int, int],
) -> None:
    R_to = np.asarray(T_torso_from_opt[:3, :3], dtype=np.float64)
    p_to = np.asarray(T_torso_from_opt[:3, 3], dtype=np.float64)
    R_ot = R_to.T

    half = 0.5 * np.asarray(box_dims_xyz, dtype=np.float64).reshape(3)
    R_tb = _quat_wxyz_to_rotmat(box_quat_b)
    p_tb = np.asarray(box_pos_b, dtype=np.float64).reshape(3)

    corners_b = (_BOX_CORNERS_SIGN * half.reshape(1, 3)) @ R_tb.T + p_tb.reshape(1, 3)
    pts_b = np.vstack([corners_b, p_tb.reshape(1, 3)])
    pts_opt = (pts_b - p_to.reshape(1, 3)) @ R_ot.T

    h, w = panel_bgr.shape[:2]

    def _proj(p: np.ndarray) -> tuple[int, int] | None:
        z = float(p[2])
        if z <= 0.08 or not math.isfinite(z):
            return None
        u = int(round(fx * float(p[0]) / z + cx))
        v = int(round(fy * float(p[1]) / z + cy))
        if abs(u) > w * 4 or abs(v) > h * 4:
            return None
        return u, v

    uv = [_proj(pts_opt[i]) for i in range(9)]
    for i0, i1 in _BOX_EDGES:
        p0, p1 = uv[i0], uv[i1]
        if p0 is not None and p1 is not None:
            cv2.line(panel_bgr, p0, p1, color_bgr, 2, cv2.LINE_AA)
    c_uv = uv[8]
    if c_uv is not None:
        cu, cv_ = c_uv
        if 0 <= cu < w and 0 <= cv_ < h:
            cv2.drawMarker(panel_bgr, (cu, cv_), (255, 255, 255), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)


def _format_rgb_panel(rgb_frame: np.ndarray | None, width: int = 424, height: int = 240) -> np.ndarray:
    if rgb_frame is None or rgb_frame.size == 0:
        img = np.full((height, width, 3), 24, dtype=np.uint8)
        cv2.putText(img, "NO RGB FRAME", (130, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (125, 130, 140), 1, cv2.LINE_AA)
        return img
    arr = np.asarray(rgb_frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        img = np.full((height, width, 3), 24, dtype=np.uint8)
        cv2.putText(img, "INVALID RGB", (136, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (125, 130, 140), 1, cv2.LINE_AA)
        return img
    bgr = arr[:, :, :3][:, :, ::-1]
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    if bgr.shape[:2] != (height, width):
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(bgr)


def _draw_dashed_circle(
    canvas: np.ndarray,
    center: tuple[int, int],
    radius: int,
    color_bgr: tuple[int, int, int],
    *,
    num_segments: int = 24,
    thickness: int = 1,
    clip_rect: tuple[int, int, int, int] | None = None,
) -> None:
    if radius <= 1:
        return
    cx, cy = int(center[0]), int(center[1])
    step_deg = 360.0 / float(num_segments)
    for i in range(num_segments):
        a0 = math.radians(i * step_deg)
        a1 = math.radians(i * step_deg + 0.55 * step_deg)
        p0 = (int(round(cx + radius * math.cos(a0))), int(round(cy + radius * math.sin(a0))))
        p1 = (int(round(cx + radius * math.cos(a1))), int(round(cy + radius * math.sin(a1))))
        if clip_rect is not None:
            x0, y0, x1, y1 = clip_rect
            if not (x0 <= p0[0] <= x1 and y0 <= p0[1] <= y1 and x0 <= p1[0] <= x1 and y0 <= p1[1] <= y1):
                continue
        cv2.line(canvas, p0, p1, color_bgr, thickness, cv2.LINE_AA)


def _draw_imu_horizon(
    canvas: np.ndarray,
    *,
    cx: int,
    cy: int,
    radius: int,
    roll_deg: float,
    pitch_deg: float,
) -> None:
    sz = radius * 2
    dial = np.full((sz, sz, 3), 26, dtype=np.uint8)
    r = float(radius)

    # Rotate sky/ground plane by roll, shift vertically by pitch (2 px per deg, clamped)
    pitch_px = max(-0.85 * r, min(0.85 * r, pitch_deg * 2.0))
    roll_rad = math.radians(roll_deg)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    # Normal pointing "down" in screen coordinates when roll=0
    nx, ny = -sr, cr
    tx, ty = cr, sr
    hx, hy = r + nx * pitch_px, r + ny * pitch_px

    span = r * 3.0
    sky_poly = np.array(
        [
            [hx - tx * span, hy - ty * span],
            [hx + tx * span, hy + ty * span],
            [hx + tx * span - nx * span, hy + ty * span - ny * span],
            [hx - tx * span - nx * span, hy - ty * span - ny * span],
        ],
        dtype=np.int32,
    )
    gnd_poly = np.array(
        [
            [hx - tx * span, hy - ty * span],
            [hx + tx * span, hy + ty * span],
            [hx + tx * span + nx * span, hy + ty * span + ny * span],
            [hx - tx * span + nx * span, hy - ty * span + ny * span],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(dial, sky_poly, (132, 92, 52), cv2.LINE_AA)
    cv2.fillConvexPoly(dial, gnd_poly, (58, 76, 98), cv2.LINE_AA)
    cv2.line(
        dial,
        (int(round(hx - tx * span)), int(round(hy - ty * span))),
        (int(round(hx + tx * span)), int(round(hy + ty * span))),
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    # Pitch ladder ticks (+/-10, +/-20 deg)
    for deg in (-20, -10, 10, 20):
        off = pitch_px - deg * 2.0
        px = r + nx * off
        py = r + ny * off
        tw = 12.0 if abs(deg) == 10 else 18.0
        p0 = (int(round(px - tx * tw)), int(round(py - ty * tw)))
        p1 = (int(round(px + tx * tw)), int(round(py + ty * tw)))
        cv2.line(dial, p0, p1, (215, 225, 235), 1, cv2.LINE_AA)

    # Circular mask
    yy, xx = np.ogrid[:sz, :sz]
    mask = ((xx - radius) ** 2 + (yy - radius) ** 2) <= (radius - 1) ** 2
    x0, y0 = cx - radius, cy - radius
    roi = canvas[y0 : y0 + sz, x0 : x0 + sz]
    roi[mask] = dial[mask]

    # Fixed aircraft reference wings & center dot
    cv2.line(canvas, (cx - 22, cy), (cx - 6, cy), (50, 195, 255), 2, cv2.LINE_AA)
    cv2.line(canvas, (cx + 6, cy), (cx + 22, cy), (50, 195, 255), 2, cv2.LINE_AA)
    cv2.line(canvas, (cx - 6, cy), (cx - 6, cy + 4), (50, 195, 255), 2, cv2.LINE_AA)
    cv2.line(canvas, (cx + 6, cy), (cx + 6, cy + 4), (50, 195, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 2, (50, 195, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), radius, (110, 125, 145), 1, cv2.LINE_AA)


def render_onboard_sensor_hud(
    *,
    depth_m: np.ndarray | None,
    intr: Any,
    T_torso_from_opt: np.ndarray,
    box_dims_xyz: tuple[float, float, float],
    vis_det: Any | None,
    fused: Any,
    kin: Any,
    proj_grav_pelvis: np.ndarray,
    T_W_torso: np.ndarray,
    target_pos_w: np.ndarray,
    contact_intent: float,
    safety_mode: str,
    safety_fault_reason: str = "",
    step_idx: int = 0,
    last_step_ms: float = 0.0,
    p95_step_ms: float = 0.0,
    gen_infer_ms: float = 0.0,
    async_planner: bool = False,
    has_lifted: bool = False,
    task_latched: bool = False,
    map_center_xy: tuple[float, float] | None = None,
    rgb_frame: np.ndarray | None = None,
    lidar_pts_w: np.ndarray | None = None,
    lidar_is_box: np.ndarray | None = None,
    lio_trail_xy: Sequence[tuple[float, float]] | np.ndarray | None = None,
    base_ang_vel: np.ndarray | None = None,
    recarry_wakeups: int = 0,
    camera_label: str = "D435i",
) -> np.ndarray:
    """Render a `(520, 848, 3)` uint8 BGR 2x2 quad-sensor dashboard for all G1 EDU sensors."""
    hud = np.full((520, 848, 3), 18, dtype=np.uint8)

    fsm_state = str(getattr(fused, "state", "VISION_TRACK"))
    fsm_col = _FSM_COLORS_BGR.get(fsm_state, (200, 200, 200))
    mode_lbl = "ASYNC" if async_planner else "SYNC"

    intr_w = max(1.0, float(getattr(intr, "width", 424)))
    intr_h = max(1.0, float(getattr(intr, "height", 240)))
    sx = 424.0 / intr_w
    sy = 240.0 / intr_h
    fx_hud = float(intr.fx) * sx
    fy_hud = float(intr.fy) * sy
    cx_hud = float(intr.cx) * sx
    cy_hud = float(intr.cy) * sy
    res_tag = f"{int(round(intr_w))}x{int(round(intr_h))}"

    # =========================================================================
    # Panel 1 (Top-Left, 0:240, 0:424): Head RGB Color Camera
    # =========================================================================
    rgb_panel = _format_rgb_panel(rgb_frame, width=424, height=240)
    _draw_projected_box(
        rgb_panel,
        box_pos_b=fused.tracker_obj_pos_b,
        box_quat_b=fused.tracker_obj_quat_b,
        box_dims_xyz=box_dims_xyz,
        T_torso_from_opt=T_torso_from_opt,
        fx=fx_hud,
        fy=fy_hud,
        cx=cx_hud,
        cy=cy_hud,
        color_bgr=fsm_col,
    )
    cv2.rectangle(rgb_panel, (0, 0), (424, 24), (16, 18, 22), -1)
    cv2.putText(
        rgb_panel,
        f"1) {camera_label} RGB {res_tag} (Head Camera / YOLOE Pickup)",
        (8, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (225, 235, 245),
        1,
        cv2.LINE_AA,
    )
    hud[0:240, 0:424] = rgb_panel

    # =========================================================================
    # Panel 2 (Top-Right, 0:240, 424:848): Head Depth Camera
    # =========================================================================
    dep_panel = _colorize_depth(depth_m, width=424, height=240)
    _draw_projected_box(
        dep_panel,
        box_pos_b=fused.tracker_obj_pos_b,
        box_quat_b=fused.tracker_obj_quat_b,
        box_dims_xyz=box_dims_xyz,
        T_torso_from_opt=T_torso_from_opt,
        fx=fx_hud,
        fy=fy_hud,
        cx=cx_hud,
        cy=cy_hud,
        color_bgr=fsm_col,
    )
    det_mode = str(getattr(vis_det, "mode", "none")) if vis_det is not None else "none"
    det_conf = float(getattr(vis_det, "confidence", 0.0)) if (vis_det is not None and vis_det.valid) else 0.0
    det_pts = int(getattr(vis_det, "num_cluster_points", 0)) if (vis_det is not None and vis_det.valid) else 0

    cv2.rectangle(dep_panel, (0, 0), (424, 24), (16, 18, 22), -1)
    cv2.putText(
        dep_panel,
        f"2) {camera_label} Depth {res_tag} @ 25Hz | {det_mode} conf={det_conf:.2f} pts={det_pts}",
        (8, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (225, 235, 245),
        1,
        cv2.LINE_AA,
    )
    grad = np.linspace(0, 255, 120, dtype=np.uint8).reshape(1, 120)
    bar = cv2.applyColorMap(grad, cv2.COLORMAP_TURBO)
    dep_panel[226:234, 8:128] = bar
    cv2.putText(dep_panel, "0.25m", (8, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(dep_panel, "2.40m", (102, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 220, 220), 1, cv2.LINE_AA)
    hud[0:240, 424:848] = dep_panel

    # =========================================================================
    # Panel 3 (Bottom-Left, 240:480, 0:424): Livox Mid-360 LiDAR + FAST-LIO2
    # =========================================================================
    cv2.rectangle(hud, (0, 240), (424, 262), (24, 28, 34), -1)
    cv2.putText(
        hud,
        "3) Livox Mid-360 3D LiDAR + FAST-LIO2 (10Hz)",
        (8, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (215, 230, 245),
        1,
        cv2.LINE_AA,
    )

    mx0, my0, msz = 8, 266, 208
    mx1, my1 = mx0 + msz, my0 + msz
    cv2.rectangle(hud, (mx0, my0), (mx1, my1), (26, 30, 36), -1)

    rob_xy = np.asarray(T_W_torso[:2, 3], dtype=np.float64)
    rob_yaw = math.atan2(float(T_W_torso[1, 0]), float(T_W_torso[0, 0]))
    box_w = T_W_torso[:3, :3] @ np.asarray(fused.gen_obj_pos_b, dtype=np.float64) + T_W_torso[:3, 3]
    tgt_xy = np.asarray(target_pos_w[:2], dtype=np.float64)
    goal_dist = float(np.linalg.norm(box_w[:2] - tgt_xy))

    if map_center_xy is None:
        cx_w, cy_w = float(0.5 * (rob_xy[0] + tgt_xy[0])), float(0.5 * (rob_xy[1] + tgt_xy[1]))
    else:
        cx_w, cy_w = float(map_center_xy[0]), float(map_center_xy[1])
    world_span = 3.6
    px_per_m = msz / world_span

    def _w2m(wx: float, wy: float) -> tuple[int, int]:
        u = int(round(mx0 + 0.5 * msz + (wx - cx_w) * px_per_m))
        v = int(round(my0 + 0.5 * msz - (wy - cy_w) * px_per_m))
        return u, v

    # 0.5m world grid
    gx = math.floor((cx_w - 0.5 * world_span) * 2.0) * 0.5
    while gx <= cx_w + 0.5 * world_span:
        u, _ = _w2m(gx, cy_w)
        if mx0 <= u <= mx1:
            cv2.line(hud, (u, my0), (u, my1), (42, 47, 56), 1)
        gx += 0.5
    gy = math.floor((cy_w - 0.5 * world_span) * 2.0) * 0.5
    while gy <= cy_w + 0.5 * world_span:
        _, v = _w2m(cx_w, gy)
        if my0 <= v <= my1:
            cv2.line(hud, (mx0, v), (mx1, v), (42, 47, 56), 1)
        gy += 0.5

    # Dashed 0.65m Mid-360 blind radius centered at robot
    ru, rv = _w2m(float(rob_xy[0]), float(rob_xy[1]))
    blind_r_px = int(round(0.65 * px_per_m))
    _draw_dashed_circle(hud, (ru, rv), blind_r_px, (110, 125, 195), num_segments=24, thickness=1, clip_rect=(mx0, my0, mx1, my1))

    # LiDAR hit points (teal = floor/env, orange-yellow = box)
    n_hits = 0
    n_box_hits = 0
    if lidar_pts_w is not None:
        pts_arr = np.asarray(lidar_pts_w, dtype=np.float64)
        if pts_arr.ndim == 2 and pts_arr.shape[0] > 0 and pts_arr.shape[1] >= 2:
            n_hits = int(pts_arr.shape[0])
            if lidar_is_box is not None and len(lidar_is_box) == n_hits:
                is_box_arr = np.asarray(lidar_is_box, dtype=bool)
            else:
                is_box_arr = np.zeros(n_hits, dtype=bool)
            n_box_hits = int(np.count_nonzero(is_box_arr))
            for i in range(n_hits):
                pu, pv = _w2m(float(pts_arr[i, 0]), float(pts_arr[i, 1]))
                if mx0 + 1 <= pu <= mx1 - 1 and my0 + 1 <= pv <= my1 - 1:
                    if is_box_arr[i]:
                        cv2.circle(hud, (pu, pv), 2, (35, 200, 255), -1)
                    else:
                        cv2.circle(hud, (pu, pv), 1, (165, 195, 70), -1)

    # FAST-LIO2 trajectory trail
    trail_len = 0
    if lio_trail_xy is not None:
        trail_arr = np.asarray(lio_trail_xy, dtype=np.float64)
        if trail_arr.ndim == 2 and trail_arr.shape[0] > 0 and trail_arr.shape[1] >= 2:
            trail_len = int(trail_arr.shape[0])
            pts_px = []
            for i in range(trail_len):
                tu_, tv_ = _w2m(float(trail_arr[i, 0]), float(trail_arr[i, 1]))
                if mx0 <= tu_ <= mx1 and my0 <= tv_ <= my1:
                    pts_px.append([tu_, tv_])
            if len(pts_px) >= 2:
                cv2.polylines(
                    hud,
                    [np.asarray(pts_px, dtype=np.int32)],
                    False,
                    (235, 210, 75),
                    1,
                    cv2.LINE_AA,
                )

    # Target circle
    tu, tv = _w2m(float(tgt_xy[0]), float(tgt_xy[1]))
    if mx0 + 2 <= tu <= mx1 - 2 and my0 + 2 <= tv <= my1 - 2:
        cv2.circle(hud, (tu, tv), 8, (80, 215, 95), 2, cv2.LINE_AA)
        cv2.circle(hud, (tu, tv), 2, (80, 215, 95), -1)

    # Box marker
    bu, bv = _w2m(float(box_w[0]), float(box_w[1]))
    if mx0 + 4 <= bu <= mx1 - 4 and my0 + 4 <= bv <= my1 - 4:
        cv2.rectangle(hud, (bu - 5, bv - 5), (bu + 5, bv + 5), fsm_col, -1)

    # Robot dot + heading arrow
    if mx0 + 2 <= ru <= mx1 - 2 and my0 + 2 <= rv <= my1 - 2:
        cv2.circle(hud, (ru, rv), 4, (245, 245, 245), -1, cv2.LINE_AA)
        hu, hv = _w2m(float(rob_xy[0] + 0.30 * math.cos(rob_yaw)), float(rob_xy[1] + 0.30 * math.sin(rob_yaw)))
        hu = max(mx0 + 2, min(mx1 - 2, hu))
        hv = max(my0 + 2, min(my1 - 2, hv))
        cv2.arrowedLine(hud, (ru, rv), (hu, hv), (255, 220, 120), 2, cv2.LINE_AA, tipLength=0.35)

    cv2.rectangle(hud, (mx0, my0), (mx1, my1), (72, 82, 96), 1)

    # Right telemetry column for Panel 3 (x=226..416)
    lx = 226
    yaw_deg = math.degrees(rob_yaw)
    cv2.putText(hud, "Rate:   10 Hz (FAST-LIO2)", (lx, 286), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (205, 215, 228), 1, cv2.LINE_AA)
    cv2.putText(hud, "Blind:  0.65 m (dashed)", (lx, 306), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (145, 160, 220), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Hits:   {n_hits:3d} (box: {n_box_hits:2d})", (lx, 328), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (225, 235, 245), 1, cv2.LINE_AA)
    cv2.putText(hud, f"X:   {rob_xy[0]:+6.2f} m", (lx, 354), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Y:   {rob_xy[1]:+6.2f} m", (lx, 374), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Yaw: {yaw_deg:+6.1f} deg", (lx, 394), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(hud, f"goal_xy: {goal_dist:.2f} m", (lx, 418), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (135, 235, 145), 1, cv2.LINE_AA)
    cv2.putText(hud, f"LIO Trail: {trail_len:3d} pts", (lx, 438), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (230, 205, 90), 1, cv2.LINE_AA)
    # Compact legend
    cv2.circle(hud, (lx + 5, 456), 3, (165, 195, 70), -1)
    cv2.putText(hud, "Env/Floor", (lx + 13, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (185, 195, 205), 1, cv2.LINE_AA)
    cv2.circle(hud, (lx + 84, 456), 3, (35, 200, 255), -1)
    cv2.putText(hud, "Box", (lx + 92, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (185, 195, 205), 1, cv2.LINE_AA)
    cv2.circle(hud, (lx + 128, 456), 4, (80, 215, 95), 1)
    cv2.putText(hud, "Goal", (lx + 136, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (185, 195, 205), 1, cv2.LINE_AA)

    # =========================================================================
    # Panel 4 (Bottom-Right, 240:480, 424:848): Proprioception (IMU + 29-DoF FK)
    # =========================================================================
    cv2.rectangle(hud, (424, 240), (848, 262), (24, 28, 34), -1)
    cv2.putText(
        hud,
        "4) Proprioception: 500Hz Pelvis IMU + 29-DoF FK",
        (434, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (215, 230, 245),
        1,
        cv2.LINE_AA,
    )

    roll_deg, pitch_deg = _roll_pitch_deg_from_proj_grav(proj_grav_pelvis)
    _draw_imu_horizon(hud, cx=498, cy=322, radius=46, roll_deg=roll_deg, pitch_deg=pitch_deg)
    cv2.putText(
        hud,
        f"r={roll_deg:+.1f}  p={pitch_deg:+.1f}",
        (442, 386),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (225, 235, 245),
        1,
        cv2.LINE_AA,
    )

    # 3-axis gyroscope bars (+/-3.0 rad/s)
    if base_ang_vel is not None and len(base_ang_vel) >= 3:
        gvec = (float(base_ang_vel[0]), float(base_ang_vel[1]), float(base_ang_vel[2]))
    else:
        gvec = (0.0, 0.0, 0.0)
    gyro_specs = (("gx", gvec[0], (100, 180, 255)), ("gy", gvec[1], (105, 230, 145)), ("gz", gvec[2], (80, 195, 255)))
    for i, (glbl, gval, gcol) in enumerate(gyro_specs):
        gy_row = 408 + i * 20
        cv2.putText(hud, glbl, (434, gy_row + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (185, 195, 210), 1, cv2.LINE_AA)
        bx0, bw = 456, 78
        cv2.rectangle(hud, (bx0, gy_row - 4), (bx0 + bw, gy_row + 4), (44, 48, 56), -1)
        mid_x = bx0 + bw // 2
        frac = max(-1.0, min(1.0, gval / 3.0))
        end_x = int(round(mid_x + frac * (bw // 2)))
        cv2.rectangle(hud, (min(mid_x, end_x), gy_row - 4), (max(mid_x, end_x), gy_row + 4), gcol, -1)
        cv2.line(hud, (mid_x, gy_row - 6), (mid_x, gy_row + 6), (160, 170, 185), 1)
        cv2.putText(hud, f"{gval:+.2f}", (538, gy_row + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (215, 225, 235), 1, cv2.LINE_AA)

    # Right column of Panel 4 (x=586..838): FSM, Box FK, PalmFK, LegFK, Safety, Timing
    rx = 586
    cv2.line(hud, (578, 266), (578, 474), (48, 54, 64), 1)

    cv2.rectangle(hud, (rx, 272), (838, 296), (36, 40, 48), -1)
    cv2.rectangle(hud, (rx, 272), (rx + 6, 296), fsm_col, -1)
    cv2.putText(hud, f"FSM: {fsm_state}", (rx + 12, 289), cv2.FONT_HERSHEY_SIMPLEX, 0.45, fsm_col, 1, cv2.LINE_AA)

    pos_b = np.asarray(fused.tracker_obj_pos_b, dtype=np.float64)
    dist_b = float(np.linalg.norm(pos_b))
    cv2.putText(
        hud,
        f"Box(torso) d={dist_b:.2f}m ({pos_b[0]:+.2f},{pos_b[1]:+.2f},{pos_b[2]:+.2f})",
        (rx, 314),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (210, 220, 232),
        1,
        cv2.LINE_AA,
    )
    bar_x, bar_y, bar_w, bar_h = rx, 322, 248, 8
    cv2.rectangle(hud, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (48, 52, 60), -1)
    fill_w = int(round(max(0.0, min(1.0, dist_b / 1.80)) * bar_w))
    cv2.rectangle(hud, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), fsm_col, -1)
    blind_x = bar_x + int(round((0.36 / 1.80) * bar_w))
    cv2.line(hud, (blind_x, bar_y - 2), (blind_x, bar_y + bar_h + 2), (80, 90, 255), 2)
    cv2.putText(hud, "blind 0.36m", (blind_x - 16, bar_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (140, 150, 255), 1, cv2.LINE_AA)

    # PalmFK span with 0.26..0.41m clamp band
    palm_span = float(getattr(kin, "palm_span_m", 0.0))
    cv2.putText(
        hud,
        f"PalmFK span={palm_span:.3f}m  contact={contact_intent:.2f}",
        (rx, 360),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (230, 238, 246),
        1,
        cv2.LINE_AA,
    )
    px0, py0, pw, ph = rx, 368, 248, 8
    cv2.rectangle(hud, (px0, py0), (px0 + pw, py0 + ph), (48, 52, 60), -1)
    c0 = px0 + int(round((0.26 / 0.70) * pw))
    c1 = px0 + int(round((0.41 / 0.70) * pw))
    cv2.rectangle(hud, (c0, py0), (c1, py0 + ph), (62, 108, 72), -1)
    sp_x = px0 + int(round(max(0.0, min(1.0, palm_span / 0.70)) * pw))
    in_clamp = 0.26 <= palm_span <= 0.41
    cv2.rectangle(hud, (max(px0, sp_x - 3), py0 - 2), (min(px0 + pw, sp_x + 3), py0 + ph + 2), (90, 235, 110) if in_clamp else (235, 210, 100), -1)
    cv2.putText(hud, "clamp 0.26-0.41m", (c0 - 8, py0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (140, 215, 155), 1, cv2.LINE_AA)

    pel_z_fk = float(getattr(kin, "pelvis_height_above_floor_m", 0.0))
    z_col = (95, 235, 115) if pel_z_fk >= 0.36 else (80, 90, 255)
    cv2.putText(hud, f"LegFK pelvis_z={pel_z_fk:.2f}m (safe >0.36m)", (rx, 408), cv2.FONT_HERSHEY_SIMPLEX, 0.37, z_col, 1, cv2.LINE_AA)

    safe_col = (90, 235, 100) if safety_mode == "ACTIVE" else ((40, 200, 255) if safety_mode == "STARTUP_RAMP" else (70, 70, 255))
    safe_txt = safety_mode if not safety_fault_reason else f"{safety_mode}: {safety_fault_reason}"
    cv2.rectangle(hud, (rx, 418), (838, 438), (32, 36, 44), -1)
    cv2.rectangle(hud, (rx, 418), (rx + 5, 438), safe_col, -1)
    cv2.putText(hud, f"SafetyGuard: {safe_txt[:22]}", (rx + 10, 432), cv2.FONT_HERSHEY_SIMPLEX, 0.38, safe_col, 1, cv2.LINE_AA)

    cv2.putText(
        hud,
        f"Step {last_step_ms:.0f}ms | P95 {p95_step_ms:.0f}ms | Gen({mode_lbl}) {gen_infer_ms:.0f}ms",
        (rx, 462),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.33,
        (175, 215, 245) if async_planner else (205, 212, 222),
        1,
        cv2.LINE_AA,
    )

    # Dividers between 2x2 quadrants
    cv2.line(hud, (424, 0), (424, 480), (62, 68, 78), 2)
    cv2.line(hud, (0, 240), (848, 240), (62, 68, 78), 2)

    # =========================================================================
    # Bottom Status Bar (480:520, 0:848)
    # =========================================================================
    cv2.rectangle(hud, (0, 480), (848, 520), (26, 30, 36), -1)
    cv2.line(hud, (0, 480), (848, 480), (68, 74, 86), 1)
    status_line = (
        f"Step {step_idx:04d} | {mode_lbl} | lifted={has_lifted} | latched={task_latched} | "
        f"recarry={int(recarry_wakeups)} | Space:Pause  Arrows:PushBox  I/K/J/L:Target  R:Reset"
    )
    cv2.putText(hud, status_line, (12, 505), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 238), 1, cv2.LINE_AA)
    return hud


def overlay_sensor_pip_rgb(
    frame_rgb: np.ndarray,
    hud_bgr: np.ndarray | None,
    *,
    width: int = 440,
    margin: int = 14,
) -> np.ndarray:
    """Paste ``hud_bgr`` as a top-right picture-in-picture overlay onto an RGB video frame."""
    if hud_bgr is None or frame_rgb is None or frame_rgb.ndim != 3:
        return frame_rgb
    fh, fw = frame_rgb.shape[:2]
    pip_w = min(int(width), max(64, fw - 2 * int(margin)))
    pip_h = int(round(pip_w * float(hud_bgr.shape[0]) / float(hud_bgr.shape[1])))
    if pip_h + 2 * margin > fh:
        return frame_rgb
    hud_rgb = cv2.resize(hud_bgr, (pip_w, pip_h), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    x1 = fw - int(margin)
    x0 = x1 - pip_w
    y0 = int(margin)
    y1 = y0 + pip_h
    cv2.rectangle(frame_rgb, (max(0, x0 - 2), max(0, y0 - 2)), (min(fw - 1, x1 + 1), min(fh - 1, y1 + 1)), (30, 34, 42), 2)
    frame_rgb[y0:y1, x0:x1] = hud_rgb
    return frame_rgb


def prepare_viewer_overlay_rgb(
    hud_bgr: np.ndarray | None,
    vp_left: int,
    vp_bottom: int,
    vp_width: int,
    vp_height: int,
    *,
    max_width_frac: float = 0.44,
    max_height_frac: float = 0.52,
    margin: int = 12,
) -> tuple[int, int, int, int, np.ndarray] | None:
    """Resize/place ``hud_bgr`` for native MuJoCo ``Handle.set_images(...)`` top-right overlay.

    Returns ``(left, bottom, width, height, rgb_uint8)`` in MuJoCo's bottom-left viewport
    coordinates without flipping ``axis=0`` (``Handle.set_images`` flips vertically internally).
    """
    if hud_bgr is None or hud_bgr.ndim != 3 or int(vp_width) < 280 or int(vp_height) < 180:
        return None
    hud_h, hud_w = int(hud_bgr.shape[0]), int(hud_bgr.shape[1])
    if hud_h <= 0 or hud_w <= 0:
        return None
    vp_w = int(vp_width)
    vp_h = int(vp_height)
    m = max(0, int(margin))
    max_w = min(hud_w, max(200, int(round(vp_w * float(max_width_frac)))), vp_w - 2 * m)
    max_h = min(hud_h, max(120, int(round(vp_h * float(max_height_frac)))), vp_h - 2 * m)
    if max_w < 64 or max_h < 40:
        return None
    scale = min(max_w / float(hud_w), max_h / float(hud_h), 1.0)
    ov_w = max(1, int(round(hud_w * scale)))
    ov_h = max(1, int(round(hud_h * scale)))
    if (ov_w, ov_h) != (hud_w, hud_h):
        resized = cv2.resize(hud_bgr, (ov_w, ov_h), interpolation=cv2.INTER_AREA)
    else:
        resized = hud_bgr
    rgb = np.ascontiguousarray(resized[:, :, ::-1])
    cv2.rectangle(rgb, (0, 0), (ov_w - 1, ov_h - 1), (40, 46, 56), 2)
    left = int(vp_left) + vp_w - ov_w - m
    bottom = int(vp_bottom) + vp_h - ov_h - m
    return left, bottom, ov_w, ov_h, rgb


class LiveSensorWindow:
    """Thread-safe live sensor HUD window in an isolated ``tkinter`` subprocess.

    Works with headless OpenCV (``GUI: NONE``), keeps ``tk.Tk()`` strictly on the child
    process's main thread (zero ``Tcl_AsyncDelete`` errors), and avoids GIL/OpenGL contention
    with the 50 Hz MuJoCo simulation loop.
    """

    def __init__(self, title: str = "G1 Onboard Quad-Sensor View", refresh_ms: int = 33) -> None:
        self.title = str(title)
        self.refresh_ms = max(16, int(refresh_ms))
        self._lock = threading.Lock()
        self._latest_frame: tuple[int, int, bytes] | None = None
        self._seq = 0
        self._sent_seq = -1
        self._frame_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._closed = False
        self.opened = False
        self.error = ""
        self.frames_displayed = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._writer_thread: threading.Thread | None = None

        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--tk-viewer",
            self.title,
            str(self.refresh_ms),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            ready_evt = threading.Event()
            ready_line: list[str] = []

            def _wait_ready() -> None:
                assert self._proc is not None and self._proc.stdout is not None
                line = self._proc.stdout.readline().decode("utf-8", errors="replace").strip()
                ready_line.append(line)
                ready_evt.set()

            rt = threading.Thread(target=_wait_ready, name="SensorHUDReady", daemon=True)
            rt.start()
            if ready_evt.wait(timeout=3.0) and ready_line and ready_line[0] == "READY":
                self.opened = True
                self._writer_thread = threading.Thread(target=self._writer_loop, name="SensorHUDWriter", daemon=True)
                self._writer_thread.start()
            else:
                err_txt = ""
                if self._proc.poll() is not None and self._proc.stderr is not None:
                    err_txt = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
                self.error = err_txt or f"child_not_ready(line={ready_line!r})"
                self.close()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.close()

    def update(self, hud_bgr: np.ndarray) -> None:
        """Queue a new BGR HUD frame for the child viewer subprocess (< 0.2 ms)."""
        if self._closed or self._stop_evt.is_set() or self._proc is None or hud_bgr is None:
            return
        if self._proc.poll() is not None:
            self._closed = True
            return
        h, w = hud_bgr.shape[:2]
        rgb_bytes = np.ascontiguousarray(hud_bgr[:, :, ::-1]).tobytes()
        with self._lock:
            self._latest_frame = (int(w), int(h), rgb_bytes)
            self._seq += 1
        self._frame_evt.set()

    def _writer_loop(self) -> None:
        while not self._stop_evt.is_set() and not self._closed:
            if not self._frame_evt.wait(timeout=0.05):
                if self._proc is not None and self._proc.poll() is not None:
                    self._closed = True
                    break
                continue
            self._frame_evt.clear()
            frame = None
            seq_now = -1
            with self._lock:
                if self._latest_frame is not None and self._seq != self._sent_seq:
                    frame = self._latest_frame
                    seq_now = self._seq
            if frame is None or self._proc is None or self._proc.stdin is None:
                continue
            w, h, rgb_bytes = frame
            try:
                header = struct.pack("<III", int(w), int(h), len(rgb_bytes))
                self._proc.stdin.write(header)
                self._proc.stdin.write(rgb_bytes)
                self._proc.stdin.flush()
                self._sent_seq = seq_now
                self.frames_displayed += 1
            except Exception:
                self._closed = True
                break

    def close(self) -> None:
        self._stop_evt.set()
        self._closed = True
        self._frame_evt.set()
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=1.0)
        proc = self._proc
        self._proc = None
        if proc is not None:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass

