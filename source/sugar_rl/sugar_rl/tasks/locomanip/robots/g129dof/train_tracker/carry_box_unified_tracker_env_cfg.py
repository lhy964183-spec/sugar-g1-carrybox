from __future__ import annotations

from isaaclab.assets.rigid_object.rigid_object_cfg import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import sugar_rl.tasks.locomanip.mdp as mdp
from sugar_rl.assets.objects.objects import UNIFIED_CARRYBOX_CFG

from .base_tracker_env_cfg import (
    BaseActionsCfg,
    BaseCommandsCfg,
    BaseEventCfg,
    BaseObservationsCfg,
    BaseRewardsCfg,
    BaseRobotSceneCfg,
    BaseTerminationsCfg,
)


@configclass
class RobotSceneCfg(BaseRobotSceneCfg):
    obj: RigidObjectCfg = UNIFIED_CARRYBOX_CFG.replace(prim_path="{ENV_REGEX_NS}/Obj")
    # Unused 200 Hz PhysX contact sensors disabled for speedup (zero effect on rewards/obs)
    box_ground_forces = None
    left_foot_forces = None
    right_foot_forces = None
    left_hip_forces = None
    right_hip_forces = None
    pelvis_forces = None


@configclass
class CommandsCfg(BaseCommandsCfg):
    def __post_init__(self):
        self.motion.use_fixed_take_target = True
        self.motion.enable_adaptive_motion_sampling = True
        self.motion.pool_warmup_steps = 400 * 24
        self.motion.pool_minref_steps = 1600 * 24


@configclass
class ActionsCfg(BaseActionsCfg):
    pass


@configclass
class ObservationsCfg(BaseObservationsCfg):
    pass


@configclass
class EventCfg(BaseEventCfg):
    # Calibrated CarryBoxUnified cardboard-on-rubber DR (matched with CarryBoxUnified Refiner)
    robot_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material_uniform,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.7, 1.3),
            "dynamic_friction_range": (0.6, 1.1),
            "restitution_range": (0.0, 0.15),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    obj_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material_uniform,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("obj", body_names=".*"),
            "static_friction_range": (0.7, 1.2),
            "dynamic_friction_range": (0.6, 1.1),
            "restitution_range": (0.0, 0.2),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    obj_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("obj"),
            "operation": "scale",
            "mass_distribution_params": (0.7, 1.3),
            "distribution": "log_uniform",
            "recompute_inertia": True,
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.5, 3.0),
        params={
            "velocity_range": {
                "x": (-0.3, 0.3),
                "y": (-0.3, 0.3),
                "z": (-0.15, 0.15),
                "roll": (-0.3, 0.3),
                "pitch": (-0.3, 0.3),
                "yaw": (-0.5, 0.5),
            }
        },
    )
    push_object = EventTerm(
        func=mdp.push_by_setting_velocity_on_contact,
        mode="interval",
        interval_range_s=(1.5, 3.0),
        params={
            "asset_cfg": SceneEntityCfg("obj"),
            "command_name": "motion",
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-1.0, 1.0),
                "pitch": (-1.0, 1.0),
                "yaw": (-1.0, 1.0),
            },
        },
    )


@configclass
class RewardsCfg(BaseRewardsCfg):
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_rubber_hand$)(?!right_rubber_hand$).+$"
                ],
            ),
            "threshold": 0.1,
        },
    )
    hoi_contact = RewTerm(
        func=mdp.hands_contact,
        weight=1.0,
        params={
            "left_hand_sensor_cfg": SceneEntityCfg("left_hand_forces"),
            "right_hand_sensor_cfg": SceneEntityCfg("right_hand_forces"),
            "command_name": "motion",
            "threshold": 0.1,
        },
    )
    box_level_ori = RewTerm(
        func=mdp.box_level_orientation_reward,
        weight=0.35,
        params={"command_name": "motion", "std": 0.25},
    )
    box_clearance = RewTerm(
        func=mdp.box_clearance_reward,
        weight=0.25,
        params={
            "command_name": "motion",
            "half_extents": (0.17, 0.15, 0.14),
            "target_clearance_m": 0.25,
        },
    )


@configclass
class TerminationsCfg(BaseTerminationsCfg):
    pass


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Unified CarryBox Tracker environment (calibrated BoxSpec + box_ground_forces)."""

    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 30.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        # Use average friction combine on CarryBoxUnified so PhysX does not multiply rubber & box friction down to ~0.06
        self.scene.terrain.physics_material = self.scene.terrain.physics_material.replace(
            friction_combine_mode="average"
        )
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 1e9


@configclass
class RobotRolloutPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 1e9
        self.commands.motion.rollout_traj = True
        self.terminations.trajectory_complete = None
        self.terminations.rollout_window_timeout = DoneTerm(
            func=mdp.rollout_window_timeout,
            params={"command_name": "motion"},
            time_out=True,
        )
        self.events.push_robot = None
        self.events.push_object = None


@configclass
class RobotPerturbedRolloutPlayEnvCfg(RobotRolloutPlayEnvCfg):
    """Optional contact-only held-box micro-perturbation rollout config for Stage 3 Generator.

    Removes ``push_robot`` and ``t=0`` ``pose_range`` / ``joint_position_range`` overrides
    (inherited as ``None`` / zero from ``RobotRolloutPlayEnvCfg``) because pushing the robot
    off-path during approach introduces open-loop ``c_t`` label mismatch against static
    reference commands. Retains only gentle mid-carry ``push_object`` impulses gated on
    ``contact_label == True``, paired with tightened survival termination thresholds so
    drifted windows are filtered out rather than polluting ``il_dataset``.
    """

    def __post_init__(self):
        super().__post_init__()
        self.terminations.obj_pos.params["threshold"] = 0.15
        self.terminations.obj_ori.params["threshold"] = 0.45
        self.terminations.anchor_pos.params["threshold"] = 0.20
        self.events.push_object = EventTerm(
            func=mdp.push_by_setting_velocity_on_contact,
            mode="interval",
            interval_range_s=(2.0, 3.5),
            params={
                "asset_cfg": SceneEntityCfg("obj"),
                "command_name": "motion",
                "velocity_range": {
                    "x": (-0.12, 0.12),
                    "y": (-0.12, 0.12),
                    "z": (-0.10, 0.10),
                    "roll": (-0.25, 0.25),
                    "pitch": (-0.25, 0.25),
                    "yaw": (-0.25, 0.25),
                },
            },
        )
