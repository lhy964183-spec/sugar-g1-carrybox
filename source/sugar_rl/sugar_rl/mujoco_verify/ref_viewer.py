"""Interactive real-time MuJoCo viewer for Unified CarryBox 50 Hz reference trajectories.

STRICT ISOLATION: Requires ONLY ``mujoco`` + ``numpy`` (zero ``torch``, ``isaaclab``, or
``omni`` dependencies!). Compatible with Python 3.9+ and MuJoCo 3.x.

Features:
- Real-time 3D interactive viewer (``mujoco.viewer.launch_passive``) at 50 Hz
- Instant hotkeys inside the MuJoCo window:
  - ``Space``: pause / resume
  - ``R``: restart current clip from frame 0
  - ``,`` / ``.`` (or Left/Right arrows): step backward / forward 1 frame while paused
  - ``N`` / ``P``: next / previous clip in directory
  - ``[`` / ``]``: decrease / increase playback speed (0.25x .. 2.0x)
  - ``M``: toggle ``kinematic`` vs ``pd_track`` physics playback live
  - ``L``: toggle loop mode
- 3D ``user_scn`` overlays:
  - Cyan trajectory trail of the box center
  - Palm contact indicator spheres (green when contacting, slate when free)
- Supports loading a single clip dir, a dataset split dir (multiple ``data_*``),
  or synthesizing an instant built-in 5-stage demo clip (``demo=True``) when no
  dataset exists on disk yet.
- Also supports headless offscreen MP4 recording (``record_mp4``).
"""

from __future__ import annotations

import math
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sugar_rl.dynamimic.names import (
    BoxSpec,
    CTRL_DT,
    DEFAULT_ACTION_SCALE_LIST,
    DEFAULT_EFFORT_LIMIT_LIST,
    DEFAULT_JOINT_POS_LIST,
    DEFAULT_KD_LIST,
    DEFAULT_KP_LIST,
    JOINT_SDK_NAMES,
    NUM_JOINTS,
    PHASE_NAMES,
    SUBSTEPS_PER_CTRL,
    box_tilt_rad_py,
    quat_apply_py,
)
from sugar_rl.dynamimic.retarget import synthesize_full_cycle_carrybox_clip
from sugar_rl.mujoco_verify.scene_builder import build_carrybox_mjcf_xml


SPEED_PRESETS: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0)


@dataclass
class ReferenceClipData:
    """In-memory 50 Hz reference clip normalized for instant MuJoCo playback."""

    name: str
    joint_pos: Any               # (T, 29) float64
    root_pos_w: Any              # (T, 3) float64
    root_quat_w: Any             # (T, 4) float64 (w, x, y, z)
    obj_pos_w: Any               # (T, 3) float64
    obj_quat_w: Any              # (T, 4) float64 (w, x, y, z)
    contact_labels: Any          # (T,) bool
    phase_ids: Any               # (T,) int32
    fixed_target_pos: tuple[float, float, float]
    fixed_target_quat: tuple[float, float, float, float]
    left_hand_pos_w: Any = None  # (T, 3) float64
    right_hand_pos_w: Any = None # (T, 3) float64
    left_foot_pos_w: Any = None  # (T, 3) float64
    right_foot_pos_w: Any = None # (T, 3) float64

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos.shape[0])


def _extract_ee_trajectories(body_pos_w: Any, body_quat_w: Any) -> tuple[Any, Any, Any, Any]:
    """Vectorized world-frame 50 Hz trajectories for left/right palms and left/right feet."""
    import numpy as np

    T = int(body_pos_w.shape[0])
    l_foot = np.asarray(body_pos_w[:T, 3], dtype=np.float64)
    r_foot = np.asarray(body_pos_w[:T, 6], dtype=np.float64)

    def _quat_apply_batch(q: Any, v: tuple[float, float, float]) -> Any:
        # Vectorized q * (0, v) * q^-1 for unit quaternions (T, 4) [w, x, y, z]
        w = q[:, 0:1]
        xyz = q[:, 1:4]
        v_arr = np.broadcast_to(np.asarray(v, dtype=np.float64), (T, 3))
        t = 2.0 * np.cross(xyz, v_arr)
        return v_arr + w * t + np.cross(xyz, t)

    lq = np.asarray(body_quat_w[:T, 10], dtype=np.float64)
    rq = np.asarray(body_quat_w[:T, 13], dtype=np.float64)
    l_hand = np.asarray(body_pos_w[:T, 10], dtype=np.float64) + _quat_apply_batch(lq, (0.0765, 0.003, 0.0))
    r_hand = np.asarray(body_pos_w[:T, 13], dtype=np.float64) + _quat_apply_batch(rq, (0.0765, -0.003, 0.0))
    return l_hand, r_hand, l_foot, r_foot


def _rotmat_to_quat_wxyz(R: Any) -> Any:
    import numpy as np

    m = np.asarray(R, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-8)


def load_reference_clip_from_dir(clip_dir: Path) -> ReferenceClipData:
    """Load one SUGAR ``data_*`` clip folder into ``ReferenceClipData``."""
    import numpy as np

    with np.load(clip_dir / "robot_50hz.npz", allow_pickle=True) as f:
        joint_pos = np.asarray(f["joint_pos"], dtype=np.float64)
        body_pos_w = np.asarray(f["body_pos_w"], dtype=np.float64)
        body_quat_w = np.asarray(f["body_quat_w"], dtype=np.float64)

    with (clip_dir / "obj_motion_global_50hz.pkl").open("rb") as f:
        obj = pickle.load(f)

    obj_pos_w = np.asarray(obj["obj_trans"], dtype=np.float64)
    obj_rot = np.asarray(obj["obj_rot"], dtype=np.float64)
    obj_quat_w = np.stack([_rotmat_to_quat_wxyz(obj_rot[i]) for i in range(len(obj_rot))], axis=0)
    contact_labels = np.asarray(np.load(clip_dir / "contact_labels_50hz.npy"), dtype=bool)

    T = min(len(joint_pos), len(body_pos_w), len(obj_pos_w), len(contact_labels))
    joint_pos = joint_pos[:T]
    root_pos_w = body_pos_w[:T, 0]
    root_quat_w = body_quat_w[:T, 0]
    obj_pos_w = obj_pos_w[:T]
    obj_quat_w = obj_quat_w[:T]
    contact_labels = contact_labels[:T]

    phase_ids = np.zeros(T, dtype=np.int32)
    fixed_target_pos = tuple(float(x) for x in obj_pos_w[-1])
    fixed_target_quat = tuple(float(x) for x in obj_quat_w[-1])
    pm_path = clip_dir / "phase_meta_50hz.npz"
    if pm_path.is_file():
        with np.load(pm_path, allow_pickle=True) as pm:
            if "phase_id" in pm:
                p = np.asarray(pm["phase_id"], dtype=np.int32)
                n = min(T, len(p))
                phase_ids[:n] = p[:n]
            if "fixed_target_pos" in pm:
                fixed_target_pos = tuple(float(x) for x in np.asarray(pm["fixed_target_pos"]).reshape(3))
            if "fixed_target_quat" in pm:
                fixed_target_quat = tuple(float(x) for x in np.asarray(pm["fixed_target_quat"]).reshape(4))

    l_hand, r_hand, l_foot, r_foot = _extract_ee_trajectories(body_pos_w[:T], body_quat_w[:T])

    return ReferenceClipData(
        name=clip_dir.name,
        joint_pos=joint_pos,
        root_pos_w=root_pos_w,
        root_quat_w=root_quat_w,
        obj_pos_w=obj_pos_w,
        obj_quat_w=obj_quat_w,
        contact_labels=contact_labels,
        phase_ids=phase_ids,
        fixed_target_pos=fixed_target_pos,
        fixed_target_quat=fixed_target_quat,
        left_hand_pos_w=l_hand,
        right_hand_pos_w=r_hand,
        left_foot_pos_w=l_foot,
        right_foot_pos_w=r_foot,
    )


def build_demo_reference_clips(box_spec: BoxSpec, count: int = 2) -> list[ReferenceClipData]:
    """Synthesize built-in 5-stage 50 Hz CarryBox clips in memory for instant zero-setup preview."""
    import numpy as np

    presets = [
        ("demo_000_straight_carry", 1.35, 1.30, 0.00, 0.72, 0.00, 42),
        ("demo_001_angled_lateral_carry", 1.60, 1.45, 0.35, 0.74, 0.18, 99),
    ]
    clips: list[ReferenceClipData] = []
    for name, app_d, car_d, car_lat, car_h, yaw, seed in presets[: max(1, count)]:
        sc = synthesize_full_cycle_carrybox_clip(
            clip_name=name,
            box_spec=box_spec,
            split="demo",
            approach_dist_m=app_d,
            carry_dist_m=car_d,
            carry_lateral_m=car_lat,
            carry_height_m=car_h,
            box_yaw_rad=yaw,
            seed=seed,
        )
        bp_arr = np.asarray(sc.body_pos_w, dtype=np.float64)
        bq_arr = np.asarray(sc.body_quat_w, dtype=np.float64)
        l_hand, r_hand, l_foot, r_foot = _extract_ee_trajectories(bp_arr, bq_arr)
        clips.append(
            ReferenceClipData(
                name=sc.clip_name,
                joint_pos=np.asarray(sc.joint_pos, dtype=np.float64),
                root_pos_w=bp_arr[:, 0],
                root_quat_w=bq_arr[:, 0],
                obj_pos_w=np.asarray(sc.obj_pos_w, dtype=np.float64),
                obj_quat_w=np.asarray(sc.obj_quat_w, dtype=np.float64),
                contact_labels=np.asarray(sc.contact_labels, dtype=bool),
                phase_ids=np.asarray(sc.phase_ids, dtype=np.int32),
                fixed_target_pos=sc.fixed_target_pos,
                fixed_target_quat=sc.fixed_target_quat,
                left_hand_pos_w=l_hand,
                right_hand_pos_w=r_hand,
                left_foot_pos_w=l_foot,
                right_foot_pos_w=r_foot,
            )
        )
    return clips


def discover_reference_clips(
    ref_path: str | Path | None,
    box_spec: BoxSpec,
    *,
    clip_filter: str | None = None,
    auto_demo: bool = True,
) -> tuple[list[ReferenceClipData], BoxSpec]:
    """Load all matching clips from ``ref_path`` (bundle, split dir, or clip dir) or build demo clips."""
    if ref_path is None:
        return build_demo_reference_clips(box_spec), box_spec

    p = Path(ref_path).expanduser().resolve()
    if not p.exists():
        if auto_demo:
            print(f"[RefViewer] Path not found ({p}); synthesizing built-in 5-stage demo clips.")
            return build_demo_reference_clips(box_spec), box_spec
        raise FileNotFoundError(f"Reference path does not exist: {p}")

    # Auto-resolve bundle_manifest.json if user points at a verification bundle dir
    if (p / "bundle_manifest.json").is_file():
        from sugar_rl.dynamimic.bundle import resolve_model_input

        resolved = resolve_model_input(p, strict_integrity=False, require_tracker_for_generator=False)
        if resolved.box_spec_path and resolved.box_spec_path.is_file():
            box_spec = BoxSpec.load(resolved.box_spec_path)
        if resolved.reference_dir is None:
            if auto_demo:
                return build_demo_reference_clips(box_spec), box_spec
            raise FileNotFoundError(f"Bundle {p} has no references/ folder.")
        p = resolved.reference_dir

    # Load companion box_spec.json if present next to dataset
    for cand in (p / "box_spec.json", p.parent / "box_spec.json"):
        if cand.is_file():
            box_spec = BoxSpec.load(cand)
            break

    clip_dirs: list[Path] = []
    if (p / "robot_50hz.npz").is_file():
        clip_dirs = [p]
    else:
        clip_dirs = sorted(c for c in p.glob("data_*") if (c / "robot_50hz.npz").is_file())
        if not clip_dirs:
            # Also check one level deeper (e.g., data/CarryBoxUnified/v4 -> val/data_*)
            for sub in ("val", "train", "test"):
                if (p / sub).is_dir():
                    clip_dirs.extend(sorted(c for c in (p / sub).glob("data_*") if (c / "robot_50hz.npz").is_file()))

    if clip_filter:
        clip_dirs = [c for c in clip_dirs if clip_filter in c.name]

    if not clip_dirs:
        if auto_demo:
            print(f"[RefViewer] No robot_50hz.npz found under {p}; synthesizing built-in 5-stage demo clips.")
            return build_demo_reference_clips(box_spec), box_spec
        raise FileNotFoundError(f"No reference clips (robot_50hz.npz) found under {p}")

    return [load_reference_clip_from_dir(c) for c in clip_dirs], box_spec


def append_video_style_overlays(
    scn: Any,
    *,
    left_hand_pts: Any = None,
    right_hand_pts: Any = None,
    left_foot_pts: Any = None,
    right_foot_pts: Any = None,
    box_pts: Any = None,
    waypoint_pos: Any = None,
    box_force_arrow: tuple[Any, Any] | None = None,
    reset_scene: bool = True,
) -> None:
    """Render video-matched 3D future-trajectory ribbons into a MuJoCo ``MjvScene``.

    Color convention (exact match to G1 CarryBox MuJoCo visualization):
    - Left hand:  Red    ``(0.95, 0.18, 0.14)``
    - Right hand: Green  ``(0.14, 0.90, 0.24)``
    - Left foot:  Blue   ``(0.20, 0.48, 0.98)``
    - Right foot: Magenta ``(0.92, 0.22, 0.84)``
    - Moving box: Red vector + end bead
    - Waypoint:   Yellow floating anchor sphere
    """
    import mujoco
    import numpy as np

    if scn is None:
        return

    ident = np.eye(3, dtype=np.float64).reshape(9)
    n_geom = 0 if reset_scene else int(scn.ngeom)
    max_geoms = int(getattr(scn, "maxgeom", 100))

    def _add_sphere(pos: Any, radius: float, rgba_vals: tuple[float, float, float, float]) -> None:
        nonlocal n_geom
        if n_geom >= max_geoms:
            return
        mujoco.mjv_initGeom(
            scn.geoms[n_geom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0.0, 0.0], dtype=np.float64),
            np.asarray(pos, dtype=np.float64).reshape(3),
            ident,
            np.array(rgba_vals, dtype=np.float32),
        )
        n_geom += 1

    def _add_capsule(p0: Any, p1: Any, width: float, rgba_vals: tuple[float, float, float, float]) -> None:
        nonlocal n_geom
        if n_geom >= max_geoms:
            return
        a = np.asarray(p0, dtype=np.float64).reshape(3)
        b = np.asarray(p1, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(b - a)) < 1e-4:
            return
        mujoco.mjv_initGeom(
            scn.geoms[n_geom],
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            ident,
            np.array(rgba_vals, dtype=np.float32),
        )
        mujoco.mjv_connector(scn.geoms[n_geom], mujoco.mjtGeom.mjGEOM_CAPSULE, float(width), a, b)
        n_geom += 1

    def _add_ribbon(
        pts: Any,
        rgba_vals: tuple[float, float, float, float],
        bead_r: float = 0.011,
        tube_w: float = 0.0048,
        min_disp_m: float = 0.018,
    ) -> None:
        if pts is None or len(pts) == 0:
            return
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return
        # Always draw subtle start bead; only extend full beaded ribbon when moving noticeably
        if arr.shape[0] == 1 or float(np.linalg.norm(arr[-1] - arr[0])) < min_disp_m:
            _add_sphere(arr[0], bead_r * 0.9, rgba_vals)
            return
        for idx_p in range(arr.shape[0]):
            r_cur = bead_r * (1.20 if idx_p == arr.shape[0] - 1 else 0.95)
            _add_sphere(arr[idx_p], r_cur, rgba_vals)
            if idx_p + 1 < arr.shape[0]:
                _add_capsule(arr[idx_p], arr[idx_p + 1], tube_w, rgba_vals)

    # 1. Four color-coded limb future-trajectory ribbons
    _add_ribbon(left_hand_pts, (0.95, 0.18, 0.14, 0.95), bead_r=0.011, tube_w=0.0050)
    _add_ribbon(right_hand_pts, (0.14, 0.90, 0.24, 0.95), bead_r=0.011, tube_w=0.0050)
    _add_ribbon(left_foot_pts, (0.20, 0.48, 0.98, 0.95), bead_r=0.010, tube_w=0.0045)
    _add_ribbon(right_foot_pts, (0.92, 0.22, 0.84, 0.95), bead_r=0.010, tube_w=0.0045)

    # 2. Red future motion vector on the box whenever the box is moving
    if box_pts is not None:
        barr = np.asarray(box_pts, dtype=np.float64)
        if barr.ndim == 2 and barr.shape[0] >= 2 and float(np.linalg.norm(barr[-1] - barr[0])) >= 0.025:
            box_rgba = (0.94, 0.16, 0.14, 0.95)
            for idx_b in range(barr.shape[0] - 1):
                _add_capsule(barr[idx_b], barr[idx_b + 1], 0.0065, box_rgba)
            _add_sphere(barr[-1], 0.017, box_rgba)

    # 3. Yellow floating waypoint/sub-goal sphere near ground
    if waypoint_pos is not None:
        _add_sphere(waypoint_pos, 0.022, (0.96, 0.86, 0.12, 0.95))

    # 4. Bright orange 3D force arrow on box when external push force is active
    if box_force_arrow is not None and n_geom < max_geoms:
        origin, force_vec = box_force_arrow
        orig_arr = np.asarray(origin, dtype=np.float64).reshape(3)
        f_arr = np.asarray(force_vec, dtype=np.float64).reshape(3)
        fmag = float(np.linalg.norm(f_arr))
        if fmag > 0.1:
            p0 = orig_arr + np.array([0.0, 0.0, 0.02], dtype=np.float64)
            arrow_len = min(0.75, 0.18 + 0.025 * fmag)
            p1 = p0 + (f_arr / fmag) * arrow_len
            mujoco.mjv_initGeom(
                scn.geoms[n_geom],
                mujoco.mjtGeom.mjGEOM_ARROW,
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                ident,
                np.array([1.0, 0.42, 0.05, 0.98], dtype=np.float32),
            )
            mujoco.mjv_connector(scn.geoms[n_geom], mujoco.mjtGeom.mjGEOM_ARROW, 0.014, p0, p1)
            n_geom += 1

    scn.ngeom = n_geom


def _slice_future_pts(traj: Any, frame_idx: int, horizon_frames: int = 24, num_samples: int = 7) -> Any:
    import numpy as np

    if traj is None or len(traj) == 0:
        return None
    T = len(traj)
    i0 = max(0, min(T - 1, int(frame_idx)))
    i1 = min(T - 1, i0 + horizon_frames)
    if i1 <= i0:
        return traj[i0 : i0 + 1]
    idxs = np.unique(np.round(np.linspace(i0, i1, num_samples)).astype(int))
    return traj[idxs]


def _render_clip_overlays(
    scn: Any,
    clip: ReferenceClipData,
    frame_idx: int,
    *,
    reset_scene: bool = True,
) -> None:
    import numpy as np

    lh_pts = _slice_future_pts(clip.left_hand_pos_w, frame_idx, horizon_frames=22, num_samples=7)
    rh_pts = _slice_future_pts(clip.right_hand_pos_w, frame_idx, horizon_frames=22, num_samples=7)
    lf_pts = _slice_future_pts(clip.left_foot_pos_w, frame_idx, horizon_frames=24, num_samples=7)
    rf_pts = _slice_future_pts(clip.right_foot_pos_w, frame_idx, horizon_frames=24, num_samples=7)
    bx_pts = _slice_future_pts(clip.obj_pos_w, frame_idx, horizon_frames=24, num_samples=5)

    # Yellow floating waypoint sphere placed slightly outside the green target ring toward the robot
    tx, ty = float(clip.fixed_target_pos[0]), float(clip.fixed_target_pos[1])
    rx, ry = float(clip.root_pos_w[frame_idx, 0]), float(clip.root_pos_w[frame_idx, 1])
    vx, vy = rx - tx, ry - ty
    vnorm = math.hypot(vx, vy)
    if vnorm > 0.15:
        wx, wy = tx + 0.48 * (vx / vnorm), ty + 0.48 * (vy / vnorm)
    else:
        wx, wy = tx - 0.48, ty
    waypoint = np.array([wx, wy, 0.055], dtype=np.float64)

    append_video_style_overlays(
        scn,
        left_hand_pts=lh_pts,
        right_hand_pts=rh_pts,
        left_foot_pts=lf_pts,
        right_foot_pts=rf_pts,
        box_pts=bx_pts,
        waypoint_pos=waypoint,
        reset_scene=reset_scene,
    )


def run_reference_viewer(
    ref_path: str | Path | None = None,
    *,
    box_spec_path: str | Path | None = None,
    mode: str = "kinematic",
    speed: float = 1.0,
    loop: bool = True,
    clip_filter: str | None = None,
    auto_demo: bool = True,
    headless: bool = False,
    record_mp4: str | None = None,
    max_frames: int | None = None,
    width: int = 1280,
    height: int = 720,
    quality: str = "balanced",
) -> dict[str, Any]:
    """Launch real-time interactive MuJoCo viewer (or headless MP4 recorder) for reference clips."""
    import mujoco
    import numpy as np

    box_spec = BoxSpec.load(box_spec_path) if box_spec_path else BoxSpec.default_carrybox()
    clips, box_spec = discover_reference_clips(ref_path, box_spec, clip_filter=clip_filter, auto_demo=auto_demo)

    if mode not in ("kinematic", "pd_track"):
        raise ValueError(f"Unsupported mode '{mode}'; expected 'kinematic' or 'pd_track'.")

    kp = np.asarray(DEFAULT_KP_LIST, dtype=np.float64)
    kd = np.asarray(DEFAULT_KD_LIST, dtype=np.float64)
    eff_lim = np.asarray(DEFAULT_EFFORT_LIMIT_LIST, dtype=np.float64)

    quality_presets = ("balanced", "high", "fast")
    q_init = quality_presets.index(quality) if quality in quality_presets else 0

    state = {
        "clip_idx": 0,
        "frame_idx": 0,
        "play_t": 0.0,
        "paused": False,
        "loop": bool(loop),
        "mode": mode,
        "speed_idx": min(range(len(SPEED_PRESETS)), key=lambda i: abs(SPEED_PRESETS[i] - speed)),
        "need_reset": True,
        "step_delta": 0,
        "show_trails": True,
        "reset_cam": False,
        "quality_idx": q_init,
        "quality_dirty": True,
    }

    def _compile_for_clip(clip: ReferenceClipData):
        xml = build_carrybox_mjcf_xml(
            box_spec,
            box_start_pos=tuple(float(x) for x in clip.obj_pos_w[0]),
            target_pos=clip.fixed_target_pos,
            target_quat=clip.fixed_target_quat,
            robot_start_pos=tuple(float(x) for x in clip.root_pos_w[0]),
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        rob_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
        if rob_jnt < 0:
            rob_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot_root_free")
        ids = {
            "box_qpos": int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "carry_box_free")]),
            "rob_qpos": int(m.jnt_qposadr[rob_jnt]),
            "j_qpos": np.array(
                [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in JOINT_SDK_NAMES],
                dtype=np.intp,
            ),
            "j_qvel": np.array(
                [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in JOINT_SDK_NAMES],
                dtype=np.intp,
            ),
            "pelvis_bid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis"),
            "lpalm_bid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_rubber_hand"),
            "rpalm_bid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_rubber_hand"),
            "lpalm_gid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_palm_geom"),
            "rpalm_gid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "right_palm_geom"),
            "target_sid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "target_site"),
            "target_ring_bid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target_ring_body"),
            "floor_mid": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "floor_mat"),
        }
        return m, d, ids

    def _apply_quality_preset(m: Any, ids: dict[str, Any], preset: str) -> None:
        # balanced (default): glossy reflection + crisp smooth LOD (~60 FPS, zero shadow acne)
        # high: adds real-time directional shadows (~30-35 FPS)
        # fast: reflection & shadows off (~120+ FPS)
        if m.nlight > 0:
            m.light_castshadow[0] = 1 if preset == "high" else 0
        if ids["floor_mid"] >= 0:
            m.mat_reflectance[ids["floor_mid"]] = 0.0 if preset == "fast" else 0.35
            # Compensate MuJoCo's additive shadow-pass luminance boost on floor plane so all 3 presets match tone
            rgb_scale = 0.72 if preset == "high" else 1.0
            m.mat_rgba[ids["floor_mid"], :3] = (rgb_scale, rgb_scale, rgb_scale)

    def _nlerp_quat(q0: Any, q1: Any, alpha: float) -> Any:
        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1
        q = q0 * (1.0 - alpha) + q1 * alpha
        n = float(np.linalg.norm(q))
        return q / n if n > 1e-8 else q0

    def _sync_target_markers(m: Any, ids: dict[str, Any], clip: ReferenceClipData) -> None:
        if ids["target_sid"] >= 0:
            m.site_pos[ids["target_sid"]] = clip.fixed_target_pos
            m.site_quat[ids["target_sid"]] = clip.fixed_target_quat
        if ids["target_ring_bid"] >= 0:
            m.body_pos[ids["target_ring_bid"]] = [clip.fixed_target_pos[0], clip.fixed_target_pos[1], 0.0]

    def _set_pose_from_frame(
        m: Any, d: Any, ids: dict[str, Any], clip: ReferenceClipData, idx: int, *, full_forward: bool = False
    ) -> None:
        i = max(0, min(clip.num_frames - 1, idx))
        rq = ids["rob_qpos"]
        bq = ids["box_qpos"]
        d.qpos[rq : rq + 3] = clip.root_pos_w[i]
        d.qpos[rq + 3 : rq + 7] = clip.root_quat_w[i]
        d.qpos[ids["j_qpos"]] = clip.joint_pos[i]
        d.qpos[bq : bq + 3] = clip.obj_pos_w[i]
        d.qpos[bq + 3 : bq + 7] = clip.obj_quat_w[i]
        d.qvel[:] = 0.0
        _sync_target_markers(m, ids, clip)
        if full_forward:
            mujoco.mj_forward(m, d)
        else:
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_camlight(m, d)

    def _set_pose_interpolated(m: Any, d: Any, ids: dict[str, Any], clip: ReferenceClipData, f_pos: float) -> int:
        """Smooth sub-frame kinematic interpolation (eliminates 50Hz-on-60Hz judder!)."""
        max_i = clip.num_frames - 1
        f_clamped = max(0.0, min(float(max_i), f_pos))
        i0 = int(f_clamped)
        i1 = min(max_i, i0 + 1)
        alpha = f_clamped - i0
        rq = ids["rob_qpos"]
        bq = ids["box_qpos"]
        if alpha <= 1e-4 or i0 == i1:
            d.qpos[rq : rq + 3] = clip.root_pos_w[i0]
            d.qpos[rq + 3 : rq + 7] = clip.root_quat_w[i0]
            d.qpos[ids["j_qpos"]] = clip.joint_pos[i0]
            d.qpos[bq : bq + 3] = clip.obj_pos_w[i0]
            d.qpos[bq + 3 : bq + 7] = clip.obj_quat_w[i0]
        else:
            w0 = 1.0 - alpha
            d.qpos[rq : rq + 3] = clip.root_pos_w[i0] * w0 + clip.root_pos_w[i1] * alpha
            d.qpos[rq + 3 : rq + 7] = _nlerp_quat(clip.root_quat_w[i0], clip.root_quat_w[i1], alpha)
            d.qpos[ids["j_qpos"]] = clip.joint_pos[i0] * w0 + clip.joint_pos[i1] * alpha
            d.qpos[bq : bq + 3] = clip.obj_pos_w[i0] * w0 + clip.obj_pos_w[i1] * alpha
            d.qpos[bq + 3 : bq + 7] = _nlerp_quat(clip.obj_quat_w[i0], clip.obj_quat_w[i1], alpha)
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        return i0

    def _step_pd_toward_frame(m: Any, d: Any, ids: dict[str, Any], clip: ReferenceClipData, idx: int) -> None:
        i = max(0, min(clip.num_frames - 1, idx))
        q_des = clip.joint_pos[i]
        jq = ids["j_qpos"]
        jv = ids["j_qvel"]
        for _ in range(SUBSTEPS_PER_CTRL):
            q_cur = d.qpos[jq]
            qd_cur = d.qvel[jv]
            d.ctrl[:NUM_JOINTS] = np.clip(kp * (q_des - q_cur) - kd * qd_cur, -eff_lim, eff_lim)
            mujoco.mj_step(m, d)

    clip = clips[0]
    model, data, ids = _compile_for_clip(clip)
    _apply_quality_preset(model, ids, quality_presets[state["quality_idx"]])
    _set_pose_from_frame(model, data, ids, clip, 0, full_forward=True)

    # Headless / offscreen verification & MP4 recording path
    if headless:
        total_frames = clip.num_frames if max_frames is None else min(clip.num_frames, int(max_frames))
        renderer = mujoco.Renderer(model, height=height, width=width) if record_mp4 else None
        recorded: list[Any] = []
        try:
            for fidx in range(total_frames):
                if state["mode"] == "kinematic":
                    _set_pose_from_frame(model, data, ids, clip, fidx)
                else:
                    if fidx == 0:
                        _set_pose_from_frame(model, data, ids, clip, 0, full_forward=True)
                    else:
                        _step_pd_toward_frame(model, data, ids, clip, fidx)
                if renderer is not None:
                    renderer.update_scene(data, camera="track_cam")
                    if state["show_trails"]:
                        _render_clip_overlays(renderer.scene, clip, fidx, reset_scene=False)
                    recorded.append(renderer.render().copy())
        finally:
            if renderer is not None:
                renderer.close()

        if record_mp4 and recorded:
            import imageio

            out_p = Path(record_mp4)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with imageio.get_writer(str(out_p), fps=50, codec="libx264") as writer:
                for fr in recorded:
                    writer.append_data(fr)

        box_q = tuple(float(x) for x in data.qpos[ids["box_qpos"] + 3 : ids["box_qpos"] + 7])
        return {
            "clip_name": clip.name,
            "num_clips": len(clips),
            "mode": state["mode"],
            "rendered_frames": total_frames,
            "recorded_mp4": record_mp4 if recorded else None,
            "final_box_pos": [float(x) for x in data.qpos[ids["box_qpos"] : ids["box_qpos"] + 3]],
            "final_box_tilt_deg": round(math.degrees(box_tilt_rad_py(box_q)), 3),
        }

    # Interactive 3D desktop viewer path
    import mujoco.viewer

    # Raise Windows OS timer resolution to 1 ms (prevents default 15.6 ms sleep micro-stutter)
    winmm = None
    if sys.platform == "win32":
        try:
            import ctypes

            winmm = ctypes.windll.winmm
            winmm.timeBeginPeriod(1)
        except Exception:
            winmm = None

    def _apply_tracking_camera(viewer: Any) -> None:
        if ids["pelvis_bid"] >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = ids["pelvis_bid"]
        else:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [clip.root_pos_w[0][0] + 0.3, clip.root_pos_w[0][1], 0.45]
        viewer.cam.distance = 2.75
        viewer.cam.azimuth = 124.0
        viewer.cam.elevation = -41.0

    def _on_key(keycode: int) -> None:
        # GLFW keycodes: Space=32, R=82, N=78, P=80, M=77, L=76, T=84, C=67, F=70, ,=44, .=46, [=91, ]=93
        if keycode == 32:
            state["paused"] = not state["paused"]
        elif keycode in (82, 114):  # R
            state["frame_idx"] = 0
            state["play_t"] = 0.0
            state["need_reset"] = True
        elif keycode in (78, 110):  # N -> next clip
            state["clip_idx"] = (state["clip_idx"] + 1) % len(clips)
            state["frame_idx"] = 0
            state["play_t"] = 0.0
            state["need_reset"] = True
        elif keycode in (80, 112):  # P -> prev clip
            state["clip_idx"] = (state["clip_idx"] - 1) % len(clips)
            state["frame_idx"] = 0
            state["play_t"] = 0.0
            state["need_reset"] = True
        elif keycode in (77, 109):  # M -> toggle kinematic / pd_track
            state["mode"] = "pd_track" if state["mode"] == "kinematic" else "kinematic"
            state["frame_idx"] = 0
            state["play_t"] = 0.0
            state["need_reset"] = True
        elif keycode in (76, 108):  # L -> toggle loop
            state["loop"] = not state["loop"]
        elif keycode in (84, 116):  # T -> toggle 3D colored trajectory ribbons
            state["show_trails"] = not state["show_trails"]
        elif keycode in (67, 99):   # C -> snap camera back to default 3/4 tracking view
            state["reset_cam"] = True
        elif keycode in (70, 102):  # F -> cycle render quality (high / balanced / fast)
            state["quality_idx"] = (state["quality_idx"] + 1) % len(quality_presets)
            state["quality_dirty"] = True
        elif keycode in (44, 263):  # ',' or Left -> step back 1 frame
            state["paused"] = True
            state["step_delta"] = -1
        elif keycode in (46, 262):  # '.' or Right -> step forward 1 frame
            state["paused"] = True
            state["step_delta"] = +1
        elif keycode in (91, 45):  # '[' or '-' -> slower
            state["speed_idx"] = max(0, state["speed_idx"] - 1)
        elif keycode in (93, 61):  # ']' or '=' -> faster
            state["speed_idx"] = min(len(SPEED_PRESETS) - 1, state["speed_idx"] + 1)

    print(
        "\n[MuJoCo Reference Viewer Controls]\n"
        "  Space     : Pause / Resume\n"
        "  R         : Restart from frame 0\n"
        "  , / .     : Step -1 / +1 frame (or Left / Right arrows)\n"
        "  [ / ]     : Speed 0.25x .. 2.0x\n"
        "  M         : Toggle kinematic <-> pd_track\n"
        "  N / P     : Next / Previous clip\n"
        "  T         : Toggle 3D colored trajectory ribbons\n"
        "  F         : Cycle graphics quality (balanced / high / fast)\n"
        "  C         : Reset high 3/4 tracking camera\n"
        "  L         : Toggle loop playback\n"
        "  Close Win : Exit\n"
    )

    renderer = mujoco.Renderer(model, height=height, width=width) if record_mp4 else None
    recorded = []
    frames_played = 0
    last_hud_t = 0.0
    display_dt = 1.0 / 60.0  # Smooth 60 FPS interpolated pacing
    last_marker_clip = -1
    last_overlay_key: tuple[int, int, bool] | None = None

    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=_on_key) as viewer:
            _apply_tracking_camera(viewer)
            prev_loop_t = time.perf_counter()
            next_tick = prev_loop_t

            while viewer.is_running():
                t0 = time.perf_counter()
                dt_real = min(0.05, max(0.0, t0 - prev_loop_t))
                prev_loop_t = t0

                clip = clips[state["clip_idx"]]
                spd = SPEED_PRESETS[state["speed_idx"]]
                clip_dur = max(CTRL_DT, (clip.num_frames - 1) * CTRL_DT)

                with viewer.lock():
                    if state["reset_cam"]:
                        _apply_tracking_camera(viewer)
                        state["reset_cam"] = False

                    if state["quality_dirty"]:
                        _apply_quality_preset(model, ids, quality_presets[state["quality_idx"]])
                        state["quality_dirty"] = False

                    if last_marker_clip != state["clip_idx"]:
                        _sync_target_markers(model, ids, clip)
                        last_marker_clip = state["clip_idx"]
                        last_overlay_key = None

                    if state["need_reset"]:
                        _set_pose_from_frame(
                            model, data, ids, clip, state["frame_idx"], full_forward=(state["mode"] == "pd_track")
                        )
                        state["play_t"] = state["frame_idx"] * CTRL_DT
                        state["need_reset"] = False
                        last_overlay_key = None

                    if state["paused"]:
                        if state["step_delta"] != 0:
                            state["frame_idx"] = max(0, min(clip.num_frames - 1, state["frame_idx"] + state["step_delta"]))
                            state["play_t"] = state["frame_idx"] * CTRL_DT
                            state["step_delta"] = 0
                            if state["mode"] == "kinematic":
                                _set_pose_from_frame(model, data, ids, clip, state["frame_idx"])
                            else:
                                _step_pd_toward_frame(model, data, ids, clip, state["frame_idx"])
                    else:
                        if state["mode"] == "kinematic":
                            state["play_t"] += dt_real * spd
                            if state["play_t"] >= clip_dur:
                                if state["loop"]:
                                    state["play_t"] = state["play_t"] % clip_dur
                                else:
                                    state["play_t"] = clip_dur
                                    state["paused"] = True
                            state["frame_idx"] = _set_pose_interpolated(
                                model, data, ids, clip, state["play_t"] / CTRL_DT
                            )
                            frames_played += 1
                        else:
                            fidx = state["frame_idx"]
                            if fidx == 0:
                                _set_pose_from_frame(model, data, ids, clip, 0, full_forward=True)
                            else:
                                _step_pd_toward_frame(model, data, ids, clip, fidx)
                            frames_played += 1
                            if fidx + 1 >= clip.num_frames:
                                if state["loop"]:
                                    state["frame_idx"] = 0
                                    state["play_t"] = 0.0
                                    state["need_reset"] = True
                                else:
                                    state["paused"] = True
                            else:
                                state["frame_idx"] = fidx + 1
                                state["play_t"] = state["frame_idx"] * CTRL_DT

                    cur_i = max(0, min(clip.num_frames - 1, state["frame_idx"]))
                    overlay_key = (state["clip_idx"], cur_i, bool(state["show_trails"]))
                    if overlay_key != last_overlay_key:
                        if state["show_trails"]:
                            _render_clip_overlays(viewer.user_scn, clip, cur_i, reset_scene=True)
                        elif getattr(viewer, "user_scn", None) is not None:
                            viewer.user_scn.ngeom = 0
                        last_overlay_key = overlay_key

                if renderer is not None and not state["paused"]:
                    renderer.update_scene(data, camera="track_cam")
                    if state["show_trails"]:
                        _render_clip_overlays(renderer.scene, clip, cur_i, reset_scene=False)
                    recorded.append(renderer.render().copy())

                viewer.sync()

                now = time.perf_counter()
                if now - last_hud_t >= 0.25:
                    in_contact = bool(clip.contact_labels[cur_i])
                    pid = int(clip.phase_ids[cur_i])
                    pname = PHASE_NAMES[pid] if 0 <= pid < len(PHASE_NAMES) else str(pid)
                    bq = tuple(float(x) for x in data.qpos[ids["box_qpos"] + 3 : ids["box_qpos"] + 7])
                    bz = float(data.qpos[ids["box_qpos"] + 2])
                    tilt_d = math.degrees(box_tilt_rad_py(bq))
                    status = "PAUSED" if state["paused"] else f"{spd:.2f}x"
                    q_tag = quality_presets[state["quality_idx"]]
                    sys.stdout.write(
                        f"\r[{state['clip_idx']+1}/{len(clips)} {clip.name}] mode={state['mode']:9s} "
                        f"phase={pname:8s} frame={cur_i:4d}/{clip.num_frames} ({cur_i*CTRL_DT:5.2f}s) "
                        f"box_z={bz:.2f}m tilt={tilt_d:4.1f}deg contact={'ON ' if in_contact else 'OFF'} "
                        f"[{status}|{q_tag}]   "
                    )
                    sys.stdout.flush()
                    last_hud_t = now

                if max_frames is not None and frames_played >= max_frames:
                    break

                pace_dt = display_dt if state["mode"] == "kinematic" else (CTRL_DT / spd)
                next_tick += pace_dt
                now2 = time.perf_counter()
                if next_tick < now2 - 2.0 * pace_dt:
                    next_tick = now2
                sleep_s = next_tick - now2
                if sleep_s > 0.0015:
                    time.sleep(sleep_s - 0.0008)
    finally:
        if winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass

    print()
    if renderer is not None:
        renderer.close()
        if record_mp4 and recorded:
            import imageio

            out_p = Path(record_mp4)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with imageio.get_writer(str(out_p), fps=50, codec="libx264") as writer:
                for fr in recorded:
                    writer.append_data(fr)

    return {
        "clip_name": clips[state["clip_idx"]].name,
        "num_clips": len(clips),
        "mode": state["mode"],
        "frames_played": frames_played,
        "recorded_mp4": record_mp4 if recorded else None,
    }
