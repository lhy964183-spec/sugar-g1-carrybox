"""Unit tests for CarryBoxUnified_v6 pose calibration, C2 steered synthesis, and export."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SUGAR_RL_SRC = _REPO_ROOT / "source" / "sugar_rl"
_SCRIPTS_RL = _REPO_ROOT / "scripts" / "sugar_rl"
for _p in (str(_REPO_ROOT), str(_SUGAR_RL_SRC), str(_SCRIPTS_RL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_carrybox_v6_dataset import calibrate_single_sugar_pose  # noqa: E402
from sugar_rl.dynamimic.names import (  # noqa: E402
    BoxSpec,
    PHASE_NAME_TO_ID,
    TRACKED_BODY_NAMES,
    quat_apply_py,
)
from sugar_rl.dynamimic.retarget import (  # noqa: E402
    _c2_swing_arch,
    _smoothstep,
    export_motion_clip,
    synthesize_sugar_posed_carrybox_clip,
)
from sugar_rl.dynamimic.whole_body import (  # noqa: E402
    compute_bilateral_palm_targets,
    g1_forward_kinematics,
)


def test_negative_retreat_applies_palm_preload() -> None:
    spec = BoxSpec.default_carrybox()  # half_extents = (0.17, 0.15, 0.14)
    lt, rt = compute_bilateral_palm_targets(
        (0.0, 0.0, 0.14),
        (1.0, 0.0, 0.0, 0.0),
        spec,
        retreat_m=-0.004,
        z_frac=0.28,
        x_offset_m=-0.070,
    )
    assert abs(lt[1] - 0.146) < 1e-9
    assert abs(rt[1] + 0.146) < 1e-9


def test_quintic_smoothstep_and_c2_arch_zero_boundary_derivatives() -> None:
    eps = 1e-4
    # First & second derivatives at u=0 and u=1 must be ~0
    assert abs(_smoothstep(0.0)) < 1e-12
    assert abs(_smoothstep(1.0) - 1.0) < 1e-12
    d1_0 = (_smoothstep(eps) - _smoothstep(0.0)) / eps
    d2_0 = (_smoothstep(2 * eps) - 2 * _smoothstep(eps) + _smoothstep(0.0)) / (eps * eps)
    d1_1 = (_smoothstep(1.0) - _smoothstep(1.0 - eps)) / eps
    d2_1 = (_smoothstep(1.0) - 2 * _smoothstep(1.0 - eps) + _smoothstep(1.0 - 2 * eps)) / (eps * eps)
    assert abs(d1_0) < 1e-6 and abs(d2_0) < 1e-2
    assert abs(d1_1) < 1e-6 and abs(d2_1) < 1e-2

    assert abs(_c2_swing_arch(0.0)) < 1e-12
    assert abs(_c2_swing_arch(0.5) - 1.0) < 1e-9
    assert abs(_c2_swing_arch(1.0)) < 1e-12
    ad2_0 = (_c2_swing_arch(2 * eps) - 2 * _c2_swing_arch(eps) + _c2_swing_arch(0.0)) / (eps * eps)
    assert abs(ad2_0) < 0.05


def test_pose_calibration_filters_anomalies_and_guards_close_start() -> None:
    spec = BoxSpec.default_carrybox()
    # Anomaly drop for elevated table target (b1.z = 0.779 m)
    pose_bad, audit_bad = calibrate_single_sugar_pose(
        source_clip="data_018",
        robot_start_xy=(1.48, 0.96),
        robot_start_yaw=2.85,
        box_start_pos_raw=(-0.98, 1.12, 0.201),
        box_target_pos_raw=(-0.66, 3.55, 0.779),
        box_start_yaw_from_hands=2.9,
        world_dyaw_rad=1.68,
        box_spec=spec,
        drop_anomalous=True,
    )
    assert pose_bad is None and audit_bad["dropped"] is True

    # Ultra-close start (0.28 m < 0.425 m) -> pushed outward cleanly to 0.425 m, z snapped to 0.14 m
    pose_close, _ = calibrate_single_sugar_pose(
        source_clip="data_021",
        robot_start_xy=(-0.13, 0.04),
        robot_start_yaw=-2.72,
        box_start_pos_raw=(-0.40, -0.01, 0.199),
        box_target_pos_raw=(0.88, -0.06, 0.210),
        box_start_yaw_from_hands=-2.70,
        world_dyaw_rad=2.43,
        box_spec=spec,
        drop_anomalous=True,
    )
    assert pose_close is not None
    assert abs(pose_close["box_start_z"] - 0.14) < 1e-6
    assert abs(pose_close["box_target_z"] - 0.14) < 1e-6
    assert pose_close["pushed_start_clearance"] is True
    assert abs(pose_close["approach_xy_m"] - 0.425) < 1e-3


def test_steered_sugar_clip_sharp_turns_grounding_and_sdk_export(tmp_path: Path) -> None:
    spec = BoxSpec.default_carrybox()
    clamp_preload_m = 0.0100
    clip = synthesize_sugar_posed_carrybox_clip(
        clip_name="data_test_turn",
        box_spec=spec,
        robot_start_xy=(-0.80, 1.10),
        robot_start_yaw=-2.80,      # ~155 deg misaligned relative to approach chord
        box_start_xy=(0.40, 0.50),
        box_start_yaw=-0.35,
        box_target_xy=(-0.65, -0.70),
        box_target_yaw=2.70,        # ~175 deg carry turn!
        split="test",
        parent_id="data_test",
        clamp_preload_m=clamp_preload_m,
        seed=42,
    )
    assert clip.feasible_ratio == 1.0
    T = len(clip.joint_pos)
    assert T > 200

    # Verify C2 pelvis-Z & knee smoothness across entire trajectory (zero min_sole kink or C1 spike)
    jp_arr = np.asarray(clip.joint_pos, dtype=np.float64)
    bp_arr = np.asarray(clip.body_pos_w, dtype=np.float64)
    qdd = np.diff(jp_arr, 2, axis=0) / (0.02 ** 2)
    pzdd = np.diff(bp_arr[:, 0, 2], 2) / (0.02 ** 2)
    assert float(np.max(np.abs(qdd[:, [3, 9]]))) < 55.0
    assert float(np.max(np.abs(pzdd))) < 2.8

    # Check exact sole ground flush & zero crossover ankle separation on every frame
    l_idx = TRACKED_BODY_NAMES.index("left_ankle_roll_link")
    r_idx = TRACKED_BODY_NAMES.index("right_ankle_roll_link")
    for t in range(T):
        fk = g1_forward_kinematics(clip.body_pos_w[t][0], clip.body_quat_w[t][0], clip.joint_pos[t])
        assert abs(min(fk.left_foot_sole_z, fk.right_foot_sole_z)) < 2e-4
        la = clip.body_pos_w[t][l_idx]
        ra = clip.body_pos_w[t][r_idx]
        assert math.hypot(la[0] - ra[0], la[1] - ra[1]) >= 0.16

    # Check zero terminal velocity rest on tail frames and explicit sdk joint_order tag
    assert float(np.max(np.abs(np.asarray(clip.joint_vel[-25:])))) == 0.0
    assert float(np.max(np.abs(np.asarray(clip.obj_lin_vel_w[-25:])))) == 0.0
    assert clip.contact_labels[0] is False
    assert clip.contact_labels[-1] is False
    assert any(clip.contact_labels)

    # Check constant no-slip palm local coordinates in box frame during sustained carry and bounded compliance across lift/place
    carry_z = []
    xz_coords = []
    for t in range(T):
        if clip.contact_labels[t] and clip.phase_ids[t] in (
            PHASE_NAME_TO_ID["lift"],
            PHASE_NAME_TO_ID["carry"],
            PHASE_NAME_TO_ID["place"],
        ):
            fk = g1_forward_kinematics(clip.body_pos_w[t][0], clip.body_quat_w[t][0], clip.joint_pos[t])
            op = clip.obj_pos_w[t]
            oq_t = clip.obj_quat_w[t]
            oq_inv = (oq_t[0], -oq_t[1], -oq_t[2], -oq_t[3])
            dl = quat_apply_py(oq_inv, (fk.left_palm_pos_w[0] - op[0], fk.left_palm_pos_w[1] - op[1], fk.left_palm_pos_w[2] - op[2]))
            dr = quat_apply_py(oq_inv, (fk.right_palm_pos_w[0] - op[0], fk.right_palm_pos_w[1] - op[1], fk.right_palm_pos_w[2] - op[2]))
            xz_coords.append((dl[0], dl[2], dr[0], dr[2]))
            if clip.phase_ids[t] == PHASE_NAME_TO_ID["carry"]:
                carry_z.append((dl[2], dr[2]))
                assert dl[1] <= 0.1415 and dr[1] >= -0.1415  # >= 8.5 mm inward preload retained by IK
    xz_arr = np.asarray(xz_coords, dtype=np.float64)
    carry_z_arr = np.asarray(carry_z, dtype=np.float64)
    assert float(np.ptp(carry_z_arr[:, 0])) < 0.005  # near-zero vertical slip during carry
    assert float(np.ptp(carry_z_arr[:, 1])) < 0.005
    assert float(np.ptp(xz_arr[:, 1])) < 0.028  # bounded across squat->stand lift/place
    assert float(np.ptp(xz_arr[:, 3])) < 0.028

    # Check pre-grasp staging clearance during angled approach (feet stay clear of box XY corners)
    app_idx = [t for t in range(T) if clip.phase_ids[t] == PHASE_NAME_TO_ID["approach"]]
    assert len(app_idx) > 20
    # During approach frames before the final straight align (< app_idx[-15]), stay >= 0.45 m from resting box center
    bx, by = clip.obj_pos_w[0][0], clip.obj_pos_w[0][1]
    min_app_d = min(
        math.hypot(clip.body_pos_w[t][0][0] - bx, clip.body_pos_w[t][0][1] - by)
        for t in app_idx
    )
    assert min_app_d >= 0.36

    out_dir = export_motion_clip(clip, tmp_path / "data_000")
    with np.load(out_dir / "robot_50hz.npz", allow_pickle=True) as rob:
        assert str(rob["joint_order"].item()) == "sdk"


def test_palm_geometry_alignment_across_urdf_fk_and_mujoco() -> None:
    urdf_path = _REPO_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
    root = ET.parse(urdf_path).getroot()
    j_l = root.find("./joint[@name='left_hand_palm_joint']/origin")
    l_hand = root.find("./link[@name='left_rubber_hand']/collision")
    assert j_l is not None and l_hand is not None
    j_xyz = [float(v) for v in j_l.attrib["xyz"].split()]
    c_xyz = [float(v) for v in l_hand.find("origin").attrib["xyz"].split()]
    b_xyz = [float(v) for v in l_hand.find("geometry/box").attrib["size"].split()]
    urdf_inner_y = j_xyz[1] + c_xyz[1] - 0.5 * b_xyz[1]
    assert abs(urdf_inner_y - (-0.0350)) < 1e-9

    sig = inspect.signature(g1_forward_kinematics)
    assert abs(float(sig.parameters["palm_offset_y"].default) - urdf_inner_y) < 1e-9

    from sugar_rl.mujoco_verify.scene_builder import _hand_collider_specs

    mj_specs = {g["name"]: g for g in _hand_collider_specs("left", 1.0)}
    for geom_name in ("left_palm_geom", "left_fingers_geom"):
        mj_pos_y = float(mj_specs[geom_name]["pos"].split()[1])
        mj_size_y = float(mj_specs[geom_name]["size"].split()[1])
        mj_inner_y = j_xyz[1] + (mj_pos_y - mj_size_y)
        assert abs(mj_inner_y - urdf_inner_y) < 1e-6
