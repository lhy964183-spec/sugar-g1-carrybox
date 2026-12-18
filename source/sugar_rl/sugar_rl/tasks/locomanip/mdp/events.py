from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedEnv
    from sugar_rl.tasks.locomanip.mdp.commands import MotionCommand


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """
    Randomize the joint default positions which may be different from URDF due to calibration errors.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # save nominal value for export
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0])

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # resolve joint indices
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)  # for optimization purposes
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is not None:
        pos = asset.data.default_joint_pos.to(asset.device).clone()
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution
        )[env_ids][:, joint_ids]

        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        asset.data.default_joint_pos[env_ids, joint_ids] = pos
        # update the offset in action since it is not updated automatically
        env.action_manager.get_term("JointPositionAction")._offset[env_ids, joint_ids] = pos


def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """Randomize the center of mass (CoM) of rigid bodies by adding a random value sampled from the given ranges.

    .. note::
        This function uses CPU tensors to assign the CoM. It is recommended to use this function
        only during the initialization of the environment.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    # resolve body indices
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # sample random CoM values
    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu").unsqueeze(1)

    # get the current com of the bodies (num_assets, num_bodies)
    coms = asset.root_physx_view.get_coms().clone()

    # Randomize the com in range
    coms[env_ids[:, None], body_ids, :3] += rand_samples

    # Set the new coms
    asset.root_physx_view.set_coms(coms, env_ids)

def push_by_setting_velocity_on_contact(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    velocity_range: dict[str, tuple[float, float]],
    command_name: str, 
    asset_cfg: SceneEntityCfg,
):
    """
    Apply random velocity only when dual-hand contact is detected.
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    command: MotionCommand = env.command_manager.get_term(command_name)
    contact_label = command.contact_label[env_ids]
    if not contact_label.any():
        return

    pushed_env_ids = env_ids[contact_label]

    vel_w = asset.data.root_vel_w[pushed_env_ids]
    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    
    vel_w += math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], vel_w.shape, device=asset.device)
    
    asset.write_root_velocity_to_sim(vel_w, env_ids=pushed_env_ids)


def randomize_rigid_body_material_uniform(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    static_friction_range: tuple[float, float],
    dynamic_friction_range: tuple[float, float],
    restitution_range: tuple[float, float],
    num_buckets: int,
    asset_cfg: SceneEntityCfg,
    make_consistent: bool = True,
):
    """Randomize rigid-body physics materials once per environment with optional static>=dynamic consistency.

    Unlike stock `randomize_rigid_body_material` (which samples an independent bucket per collision shape
    and defaults `make_consistent=False`), this shares a single bucket across all selected shapes in each
    environment so feet, left/right rubber palms, and object faces stay symmetric and consistent.
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids_cpu = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids_cpu = env_ids.to("cpu")

    n_buckets = max(1, int(num_buckets))
    s_lo, s_hi = float(static_friction_range[0]), float(static_friction_range[1])
    d_lo, d_hi = float(dynamic_friction_range[0]), float(dynamic_friction_range[1])
    r_lo, r_hi = float(restitution_range[0]), float(restitution_range[1])

    material_buckets = torch.empty((n_buckets, 3), dtype=torch.float32, device="cpu")
    material_buckets[:, 0] = math_utils.sample_uniform(s_lo, s_hi, (n_buckets,), device="cpu")
    material_buckets[:, 1] = math_utils.sample_uniform(d_lo, d_hi, (n_buckets,), device="cpu")
    material_buckets[:, 2] = math_utils.sample_uniform(r_lo, r_hi, (n_buckets,), device="cpu")
    if make_consistent:
        material_buckets[:, 1] = torch.minimum(material_buckets[:, 0], material_buckets[:, 1])

    materials = asset.root_physx_view.get_material_properties().clone()
    bucket_ids = torch.randint(0, n_buckets, (len(env_ids_cpu), 1), device="cpu")
    samples = material_buckets[bucket_ids]  # (len(env_ids), 1, 3)

    if isinstance(asset_cfg.body_ids, slice) or asset_cfg.body_ids is None:
        materials[env_ids_cpu, :, :] = samples
    else:
        num_shapes = materials.shape[1]
        if num_shapes == asset.num_bodies:
            materials[env_ids_cpu[:, None], asset_cfg.body_ids, :] = samples
        else:
            materials[env_ids_cpu, :, :] = samples

    asset.root_physx_view.set_material_properties(materials, env_ids_cpu)


class DelayedJointPositionAction(JointPositionAction):
    """JointPositionAction with per-episode 1-control-step (20 ms) causal actuation delay.

    ``self._raw_actions`` (and thus ``env.action_manager.action`` / ``last_action`` obs)
    remains un-delayed, matching onboard ``PolicyRuntime`` where the policy sees the
    command it emitted on the previous tick while low-level motor actuators lag by ~1 tick.
    """

    cfg: "DelayedJointPositionActionCfg"

    def __init__(self, cfg: "DelayedJointPositionActionCfg", env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._use_delay = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._needs_delay_init = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_processed_actions = torch.zeros_like(self._processed_actions)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            return
        delay_prob = max(0.0, min(1.0, float(self.cfg.delay_prob)))
        self._use_delay[ids] = torch.rand(ids.numel(), device=self.device) < delay_prob
        self._needs_delay_init[ids] = True
        self._prev_processed_actions[ids] = 0.0

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        if float(self.cfg.delay_prob) <= 0.0:
            return
        cur = self._processed_actions.clone()
        if self._needs_delay_init.any():
            init_ids = self._needs_delay_init.nonzero(as_tuple=False).squeeze(-1)
            self._prev_processed_actions[init_ids] = cur[init_ids]
            self._needs_delay_init[init_ids] = False
        delayed = torch.where(self._use_delay.unsqueeze(-1), self._prev_processed_actions, cur)
        self._prev_processed_actions[:] = cur
        self._processed_actions[:] = delayed


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for ``DelayedJointPositionAction``."""

    class_type: type = DelayedJointPositionAction
    delay_prob: float = 0.0