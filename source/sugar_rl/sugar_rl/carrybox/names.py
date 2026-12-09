"""Canonical joint, body, contact, phase, actuator, and unified box specifications for G1 CarryBox CarryBoxUnified.

This module intentionally uses only the Python standard library (plus optional numpy/torch helpers)
so it can be imported safely in both IsaacLab (Linux GPU) and local Windows MuJoCo environments
without pulling in ``isaaclab`` or ``omni``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Control / physics timing (aligned with SUGAR CarryBox: 50 Hz ctrl, 200 Hz sim)
# ---------------------------------------------------------------------------
SIM_DT: float = 0.005
DECIMATION: int = 4
CTRL_DT: float = SIM_DT * DECIMATION  # 0.02 s (50 Hz)
SUBSTEPS_PER_CTRL: int = DECIMATION
IL_DOWNSAMPLE_RATE: int = 5  # 50 Hz -> 10 Hz
GRAVITY_Z: float = -9.81

# ---------------------------------------------------------------------------
# G1 29-DoF canonical joint order (matches unitree.py:UNITREE_G1_29DOF_MIMIC_CFG)
# ---------------------------------------------------------------------------
JOINT_SDK_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
NUM_JOINTS: int = len(JOINT_SDK_NAMES)  # 29


def build_joint_order_maps(sim_joint_names: Sequence[str]) -> tuple[list[int], list[int]]:
    """Build exact inverse permutations between Unitree SDK joint order and IsaacLab/PhysX joint order.

    Returns ``(sdk_to_sim_idx, sim_to_sdk_idx)`` where:
    - ``v_sim = v_sdk[..., sdk_to_sim_idx]`` converts SDK order -> simulator order
    - ``v_sdk = v_sim[..., sim_to_sdk_idx]`` converts simulator order -> SDK order
    """
    sim_list = [str(n) for n in sim_joint_names]
    sdk_index = {name: i for i, name in enumerate(JOINT_SDK_NAMES)}
    sim_index = {name: i for i, name in enumerate(sim_list)}
    missing_in_sim = [n for n in JOINT_SDK_NAMES if n not in sim_index]
    if missing_in_sim:
        raise ValueError(f"Simulator joint list missing canonical G1 SDK joints: {missing_in_sim}")
    if len(sim_list) < NUM_JOINTS:
        raise ValueError(f"Expected at least {NUM_JOINTS} joints, got {len(sim_list)}")
    sim_canonical = sim_list[:NUM_JOINTS]
    missing_in_sdk = [n for n in sim_canonical if n not in sdk_index]
    if missing_in_sdk:
        raise ValueError(f"Simulator joints contain non-SDK names: {missing_in_sdk}")
    sdk_to_sim_idx = [sdk_index[name] for name in sim_canonical]
    sim_to_sdk_idx = [sim_index[name] for name in JOINT_SDK_NAMES]
    return sdk_to_sim_idx, sim_to_sdk_idx


# Exact PhysX / IsaacLab articulation BFS joint order for g1_29dof_rev_1_0_with_rubber_hand.urdf
JOINT_ISAACLAB_BFS_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)


def get_isaaclab_bfs_joint_maps(urdf_path: str | Path | None = None) -> tuple[list[int], list[int]]:
    """Return ``(sdk_to_sim_idx, sim_to_sdk_idx)`` for IsaacLab's URDF BFS articulation joint order."""
    if urdf_path is not None and Path(urdf_path).is_file():
        import xml.etree.ElementTree as ET
        from collections import defaultdict, deque

        root = ET.parse(str(urdf_path)).getroot()
        children: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        child_links: set[str] = set()
        all_links: set[str] = set()
        for j in root.findall("joint"):
            jtype = j.attrib.get("type", "")
            p_el = j.find("parent")
            c_el = j.find("child")
            if p_el is None or c_el is None:
                continue
            p_lnk = p_el.attrib["link"]
            c_lnk = c_el.attrib["link"]
            children[p_lnk].append((j.attrib["name"], jtype, c_lnk))
            child_links.add(c_lnk)
            all_links.add(p_lnk)
            all_links.add(c_lnk)
        roots = [lnk for lnk in all_links if lnk not in child_links]
        q = deque(roots)
        bfs_names: list[str] = []
        while q:
            lnk = q.popleft()
            for jname, jtype, c_lnk in children[lnk]:
                if jtype in ("revolute", "continuous", "prismatic"):
                    bfs_names.append(jname)
                q.append(c_lnk)
        if len(bfs_names) == NUM_JOINTS:
            return build_joint_order_maps(bfs_names)
    return build_joint_order_maps(JOINT_ISAACLAB_BFS_NAMES)

# 14 tracked bodies (matches base_refiner_env_cfg.py / base_tracker_env_cfg.py)
TRACKED_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
NUM_TRACKED_BODIES: int = len(TRACKED_BODY_NAMES)  # 14

KEY_BODY_NAMES: tuple[str, ...] = (
    "torso_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)

ANCHOR_BODY_NAME: str = "torso_link"
ANCHOR_BODY_INDEX: int = TRACKED_BODY_NAMES.index(ANCHOR_BODY_NAME)  # 7
ROOT_BODY_NAME: str = "pelvis"
PALM_LINK_NAMES: tuple[str, str] = ("left_rubber_hand", "right_rubber_hand")
FOOT_LINK_NAMES: tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")

# Five primary contact groups in CarryBoxUnified world model & 200 Hz substep traces
CONTACT_PAIR_NAMES: tuple[str, ...] = (
    "left_foot_ground",
    "right_foot_ground",
    "left_palm_box",
    "right_palm_box",
    "box_ground",
)
NUM_CONTACT_PAIRS: int = len(CONTACT_PAIR_NAMES)  # 5

# Six reference trajectory phases vs five physical qualification stages
PHASE_NAMES: tuple[str, ...] = (
    "approach",
    "grasp",
    "lift",
    "carry",
    "place",
    "release",
)
PHASE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(PHASE_NAMES)}
PHASE_NAME_TO_ID: dict[str, int] = PHASE_TO_ID

QUALIFICATION_STAGES: tuple[str, ...] = (
    "approach",
    "grasp",
    "lift",
    "carry",
    "place_release",
)

# Coupled human-box CarryBoxUnified state dimensions:
# q_r (36 = 3 root_pos + 4 root_quat_wxyz + 29 joint_pos)
# v_r (35 = 3 root_lin_vel_w + 3 root_ang_vel_b + 29 joint_vel)
# x_b (7  = 3 box_pos_w + 4 box_quat_wxyz)
# v_b (6  = 3 box_lin_vel_w + 3 box_ang_vel_b)
ROBOT_Q_DIM: int = 36
ROBOT_V_DIM: int = 35
BOX_X_DIM: int = 7
BOX_V_DIM: int = 6
COUPLED_STATE_DIM: int = ROBOT_Q_DIM + ROBOT_V_DIM + BOX_X_DIM + BOX_V_DIM  # 84

# SUGAR observation/command widths
REFINER_OBS_DIM: int = 890
TRACKER_OBS_DIM: int = 510
GENERATOR_CMD_DIM: int = 36  # 29 ref_joint_pos + 3 ref_root_lin_vel_b + 3 ref_root_ang_vel_b + 1 contact
FUTURE_FRAMES: int = 8
TRACKER_HISTORY_LENGTH: int = 5

# Subject partition split (design doc Section 3.1)
SUBJECT_SPLITS: dict[str, tuple[str, ...]] = {
    "train": ("sub16", "sub12", "sub3", "sub7"),
    "val": ("sub10",),
    "test": ("sub8",),
}

# ---------------------------------------------------------------------------
# Actuator constants synchronized 1-to-1 with unitree.py
# ---------------------------------------------------------------------------
ARMATURE_5020: float = 0.003609725
ARMATURE_7520_14: float = 0.010177520
ARMATURE_7520_22: float = 0.025101925
ARMATURE_4010: float = 0.00425

NATURAL_FREQ: float = 10.0 * 2.0 * 3.1415926535
DAMPING_RATIO: float = 2.0

STIFFNESS_5020: float = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14: float = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22: float = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010: float = ARMATURE_4010 * NATURAL_FREQ**2

DAMPING_5020: float = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14: float = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22: float = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010: float = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

DEFAULT_JOINT_POS_BY_NAME: dict[str, float] = {
    "left_hip_pitch_joint": -0.312,
    "right_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669,
    "right_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363,
    "right_ankle_pitch_joint": -0.363,
    "left_elbow_joint": 0.6,
    "right_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}


def _joint_actuator_params(name: str) -> tuple[float, float, float, float, float]:
    """Return ``(kp, kd, armature, effort_limit, velocity_limit)`` matching ``unitree.py``."""
    if name.endswith("_hip_pitch_joint") or name.endswith("_hip_yaw_joint") or name == "waist_yaw_joint":
        return (STIFFNESS_7520_14, DAMPING_7520_14, ARMATURE_7520_14, 88.0, 32.0)
    if name.endswith("_hip_roll_joint") or name.endswith("_knee_joint"):
        return (STIFFNESS_7520_22, DAMPING_7520_22, ARMATURE_7520_22, 139.0, 20.0)
    if (
        name.endswith("_ankle_pitch_joint")
        or name.endswith("_ankle_roll_joint")
        or name in ("waist_roll_joint", "waist_pitch_joint")
    ):
        return (2.0 * STIFFNESS_5020, 2.0 * DAMPING_5020, 2.0 * ARMATURE_5020, 50.0, 37.0)
    if name.endswith("_wrist_pitch_joint") or name.endswith("_wrist_yaw_joint"):
        return (STIFFNESS_4010, DAMPING_4010, ARMATURE_4010, 5.0, 22.0)
    # Shoulder pitch/roll/yaw, elbow, wrist_roll
    return (STIFFNESS_5020, DAMPING_5020, ARMATURE_5020, 25.0, 37.0)


G1_ACTUATOR_TABLE: dict[str, dict[str, float]] = {}
for _jname in JOINT_SDK_NAMES:
    _kp, _kd, _arm, _eff, _vel = _joint_actuator_params(_jname)
    G1_ACTUATOR_TABLE[_jname] = {
        "kp": _kp,
        "kd": _kd,
        "armature": _arm,
        "effort_limit": _eff,
        "velocity_limit": _vel,
        "action_scale": 0.25 * _eff / _kp,
        "default_pos": DEFAULT_JOINT_POS_BY_NAME.get(_jname, 0.0),
    }

DEFAULT_JOINT_POS_LIST: list[float] = [G1_ACTUATOR_TABLE[n]["default_pos"] for n in JOINT_SDK_NAMES]
DEFAULT_ACTION_SCALE_LIST: list[float] = [G1_ACTUATOR_TABLE[n]["action_scale"] for n in JOINT_SDK_NAMES]
DEFAULT_KP_LIST: list[float] = [G1_ACTUATOR_TABLE[n]["kp"] for n in JOINT_SDK_NAMES]
DEFAULT_KD_LIST: list[float] = [G1_ACTUATOR_TABLE[n]["kd"] for n in JOINT_SDK_NAMES]
DEFAULT_ARMATURE_LIST: list[float] = [G1_ACTUATOR_TABLE[n]["armature"] for n in JOINT_SDK_NAMES]
DEFAULT_EFFORT_LIMIT_LIST: list[float] = [G1_ACTUATOR_TABLE[n]["effort_limit"] for n in JOINT_SDK_NAMES]
DEFAULT_VELOCITY_LIMIT_LIST: list[float] = [G1_ACTUATOR_TABLE[n]["velocity_limit"] for n in JOINT_SDK_NAMES]


# ---------------------------------------------------------------------------
# Unified BoxSpec (canonical box frame: +Z top, -X front, +Y left palm, -Y right palm)
# ---------------------------------------------------------------------------
def compute_solid_cuboid_inertia(mass_kg: float, size_m: Sequence[float]) -> tuple[float, float, float]:
    """Principal moments of inertia for a uniform solid cuboid: I = m/12 * (W^2+H^2, L^2+H^2, L^2+W^2)."""
    L, W, H = float(size_m[0]), float(size_m[1]), float(size_m[2])
    c = float(mass_kg) / 12.0
    return (c * (W * W + H * H), c * (L * L + H * H), c * (L * L + W * W))


@dataclass
class PalmPatchSpec:
    """Finite contact patch definition on each rubber palm collider (design doc Section 4)."""

    width_m: float = 0.06
    height_m: float = 0.08
    min_coverage_ratio: float = 0.35
    sample_grid: tuple[int, int] = (3, 3)
    left_normal_local: tuple[float, float, float] = (0.0, -1.0, 0.0)
    right_normal_local: tuple[float, float, float] = (0.0, 1.0, 0.0)
    left_center_offset_local: tuple[float, float, float] = (0.04, -0.01, 0.0)
    right_center_offset_local: tuple[float, float, float] = (0.04, 0.01, 0.0)
    palm_patch_offset_m: float = 0.008


@dataclass
class BoxSpec:
    """Frozen geometric, inertial, material, and coordinate calibration spec for the unified box."""

    version: str = "v1"
    name: str = "unified_carrybox"
    size_m: tuple[float, float, float] = (0.34, 0.30, 0.28)  # [L (X), W (Y), H (Z)]
    mass_kg: float = 0.75
    com_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    inertia_diag: tuple[float, float, float] | None = None
    static_friction: float = 0.8
    dynamic_friction: float = 0.7
    restitution: float = 0.05
    linear_damping: float = 0.05
    angular_damping: float = 0.05
    mujoco_friction: tuple[float, float, float] = (0.8, 0.02, 0.001)  # sliding, torsional, rolling
    contact_offset: float = 0.002
    rest_offset: float = 0.0
    # Fixed rigid transform T_{source <- canonical} (wxyz quat) applied once during dataset build
    source_to_canonical_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    source_to_canonical_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    calibration_fit_error_m: float = 0.0
    calibrated: bool = False
    urdf_path: str = "descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf"
    source_box_urdf: str = ""
    box_usd_path: str = ""
    palm_patch: PalmPatchSpec = field(default_factory=PalmPatchSpec)

    def __post_init__(self) -> None:
        self.size_m = (float(self.size_m[0]), float(self.size_m[1]), float(self.size_m[2]))
        if self.inertia_diag is None:
            self.inertia_diag = compute_solid_cuboid_inertia(self.mass_kg, self.size_m)
        else:
            self.inertia_diag = (
                float(self.inertia_diag[0]),
                float(self.inertia_diag[1]),
                float(self.inertia_diag[2]),
            )
        if isinstance(self.palm_patch, dict):
            self.palm_patch = PalmPatchSpec(**self.palm_patch)

    @property
    def half_extents_m(self) -> tuple[float, float, float]:
        return (self.size_m[0] * 0.5, self.size_m[1] * 0.5, self.size_m[2] * 0.5)

    @property
    def half_extents(self) -> tuple[float, float, float]:
        return self.half_extents_m

    @property
    def size_xyz(self) -> tuple[float, float, float]:
        return self.size_m

    @property
    def usd_path(self) -> str:
        return self.box_usd_path

    @classmethod
    def default_carrybox(cls) -> "BoxSpec":
        return cls()

    def inertia_for_mass(self, mass_kg: float) -> tuple[float, float, float]:
        """Scale inertia consistently when environment mass randomization changes box mass."""
        if self.mass_kg <= 0.0:
            return compute_solid_cuboid_inertia(mass_kg, self.size_m)
        ratio = float(mass_kg) / float(self.mass_kg)
        assert self.inertia_diag is not None
        return (self.inertia_diag[0] * ratio, self.inertia_diag[1] * ratio, self.inertia_diag[2] * ratio)

    def local_corners(self) -> list[tuple[float, float, float]]:
        hx, hy, hz = self.half_extents_m
        return [
            (sx * hx, sy * hy, sz * hz)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]

    def bottom_corners_local(self) -> list[tuple[float, float, float]]:
        hx, hy, hz = self.half_extents_m
        return [(-hx, -hy, -hz), (-hx, hy, -hz), (hx, -hy, -hz), (hx, hy, -hz)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BoxSpec":
        d = dict(data)
        if "palm_patch" in d and isinstance(d["palm_patch"], dict):
            d["palm_patch"] = PalmPatchSpec(**d["palm_patch"])
        return cls(**d)

    @classmethod
    def load(cls, path: str | Path) -> "BoxSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Pure-Python SO(3) / quaternion math (wxyz convention) for zero-dependency tests
# ---------------------------------------------------------------------------
def quat_normalize_py(q: Sequence[float]) -> tuple[float, float, float, float]:
    n = math.sqrt(sum(float(c) * float(c) for c in q))
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (float(q[0]) / n, float(q[1]) / n, float(q[2]) / n, float(q[3]) / n)


def quat_mul_py(q1: Sequence[float], q2: Sequence[float]) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = (float(c) for c in q1)
    w2, x2, y2, z2 = (float(c) for c in q2)
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def quat_conj_py(q: Sequence[float]) -> tuple[float, float, float, float]:
    return (float(q[0]), -float(q[1]), -float(q[2]), -float(q[3]))


def quat_to_rotmat_py(q: Sequence[float]) -> tuple[tuple[float, float, float], ...]:
    w, x, y, z = quat_normalize_py(q)
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def quat_apply_py(q: Sequence[float], v: Sequence[float]) -> tuple[float, float, float]:
    R = quat_to_rotmat_py(q)
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return (
        R[0][0] * vx + R[0][1] * vy + R[0][2] * vz,
        R[1][0] * vx + R[1][1] * vy + R[1][2] * vz,
        R[2][0] * vx + R[2][1] * vy + R[2][2] * vz,
    )


def quat_apply_inv_py(q: Sequence[float], v: Sequence[float]) -> tuple[float, float, float]:
    return quat_apply_py(quat_conj_py(quat_normalize_py(q)), v)


def box_tilt_rad_py(q_wxyz: Sequence[float]) -> float:
    """Compute total tilt angle atan2(||e_z x R e_z||, e_z . R e_z) in [0, pi].

    Distinguishes upright (0) from inverted (pi) and is invariant to world-Z yaw.
    """
    R = quat_to_rotmat_py(q_wxyz)
    zx, zy, zz = R[0][2], R[1][2], R[2][2]  # R @ e_z
    cross_norm = math.sqrt(zx * zx + zy * zy)  # ||e_z x (R e_z)|| = sqrt((-zy)^2 + zx^2)
    return math.atan2(cross_norm, zz)


def box_yaw_rad_py(q_wxyz: Sequence[float]) -> float:
    """Heading yaw of canonical box +X axis projected onto the world XY plane."""
    R = quat_to_rotmat_py(q_wxyz)
    return math.atan2(R[1][0], R[0][0])


def wrap_angle_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
