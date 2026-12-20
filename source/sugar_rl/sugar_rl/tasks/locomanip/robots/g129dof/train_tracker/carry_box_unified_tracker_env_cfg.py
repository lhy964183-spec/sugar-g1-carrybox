from __future__ import annotations

from isaaclab.assets.rigid_object.rigid_object_cfg import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import sugar_rl.tasks.locomanip.mdp as mdp
from sugar_rl.assets.objects.objects import UNIFIED_CARRYBOX_CFG
from sugar_rl.assets.robots.unitree import UNITREE_G1_29DOF_MIMIC_ACTION_SCALE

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
    box_ground_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Obj",
        history_length=4,
        track_air_time=True,
        force_threshold=0.1,
        debug_vis=False,
    )


@configclass
class CommandsCfg(BaseCommandsCfg):
    def __post_init__(self):
        self.motion.use_fixed_take_target = True
        self.motion.sim2real_obs_corruption = True
        self.motion.fk_occlusion_prob = 0.35
        self.motion.cam_dropout_prob = 0.06
        self.motion.cam_dropout_hold_max = 8


@configclass
class ActionsCfg(BaseActionsCfg):
    JointPositionAction = mdp.DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[
            ".*_hip_.*",
            ".*_knee_.*",
            ".*_ankle_.*",
            "waist_.*",
            ".*_shoulder_.*",
            ".*_elbow_.*",
            ".*_wrist_.*",
        ],
        scale=UNITREE_G1_29DOF_MIMIC_ACTION_SCALE,
        delay_prob=0.35,
    )


@configclass
class ObservationsCfg(BaseObservationsCfg):
    @configclass
    class TrackerCfg(BaseObservationsCfg.TrackerCfg):
        project_gravity = ObsTerm(
            func=mdp.project_gravity_actor,
            params={"command_name": "motion"},
            history_length=5,
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        obj_pos_b = ObsTerm(
            func=mdp.obj_pos_b_actor,
            params={"command_name": "motion"},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        obj_ori_b = ObsTerm(
            func=mdp.obj_ori_b_actor,
            params={"command_name": "motion"},
            noise=Unoise(n_min=-0.1, n_max=0.1),
        )

    policy: TrackerCfg = TrackerCfg()


@configclass
class EventCfg(BaseEventCfg):
    # Calibrated CarryBoxUnified cardboard-on-rubber DR (matched with CarryBoxUnified Refiner)
    robot_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material_uniform,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.55, 1.30),
            "dynamic_friction_range": (0.50, 1.10),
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
            "static_friction_range": (0.45, 1.20),
            "dynamic_friction_range": (0.40, 1.10),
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
            "mass_distribution_params": (0.50, 1.35),
            "distribution": "log_uniform",
            "recompute_inertia": True,
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    robot_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "operation": "scale",
            "mass_distribution_params": (0.90, 1.10),
            "distribution": "uniform",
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
    bilateral_grip_force = RewTerm(
        func=mdp.bilateral_grip_force_reward,
        weight=0.35,
        params={
            "left_hand_sensor_cfg": SceneEntityCfg("left_hand_forces"),
            "right_hand_sensor_cfg": SceneEntityCfg("right_hand_forces"),
            "command_name": "motion",
            "min_force_target_n": 15.0,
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
        self.scene.num_envs = 1000
        self.episode_length_s = 1e9
        self.commands.motion.rollout_traj = True
        self.commands.motion.sim2real_obs_corruption = False
        self.actions.JointPositionAction.delay_prob = 0.0
        self.terminations.trajectory_complete = None
        self.terminations.rollout_window_timeout = DoneTerm(
            func=mdp.rollout_window_timeout,
            params={"command_name": "motion"},
            time_out=True,
        )
        self.events.push_robot = None
        self.events.push_object = None
