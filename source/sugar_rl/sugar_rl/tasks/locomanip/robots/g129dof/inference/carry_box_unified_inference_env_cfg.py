from __future__ import annotations

from isaaclab.assets.rigid_object.rigid_object_cfg import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from sugar_rl.assets.objects.objects import UNIFIED_CARRYBOX_CFG

from .base_inference_env_cfg import (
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
        self.motion.generator_call_interval = 8
        self.motion.generator_temporal_ensemble_alpha = 0.65


@configclass
class ActionsCfg(BaseActionsCfg):
    pass


@configclass
class ObservationsCfg(BaseObservationsCfg):
    pass


@configclass
class EventCfg(BaseEventCfg):
    pass


@configclass
class RewardsCfg(BaseRewardsCfg):
    pass


@configclass
class TerminationsCfg(BaseTerminationsCfg):
    pass


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Unified CarryBox closed-loop Inference environment (Generator + Tracker)."""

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
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 1e9
