from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms, quat_apply, quat_inv, quat_apply_inverse

from sugar_rl.tasks.locomanip.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _cached_pair(cache: dict, key: str, fn):
    val = cache.get(key)
    if val is None:
        val = fn()
        cache[key] = val
    return val


def _rot6d_from_quat(q: torch.Tensor) -> torch.Tensor:
    mat = matrix_from_quat(q)
    return mat[..., :2].reshape(mat.shape[0], -1)


def _robot_body_rel(command: MotionCommand):
    def _compute():
        num_bodies = len(command.cfg.body_names)
        pos_b, ori_b = subtract_frame_transforms(
            command.robot_anchor_pos_w[:, None, :].expand(-1, num_bodies, -1),
            command.robot_anchor_quat_w[:, None, :].expand(-1, num_bodies, -1),
            command.robot_body_pos_w,
            command.robot_body_quat_w,
        )
        return pos_b.view(command.num_envs, -1), _rot6d_from_quat(ori_b)
    return _cached_pair(command.get_pose_cache(), "obs_robot_body_rel", _compute)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _robot_body_rel(command)[0]


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _robot_body_rel(command)[1]


def _motion_anchor_rel(command: MotionCommand):
    def _compute():
        pos, ori = subtract_frame_transforms(
            command.robot_anchor_pos_w,
            command.robot_anchor_quat_w,
            command.anchor_pos_w,
            command.anchor_quat_w,
        )
        return pos.view(command.num_envs, -1), _rot6d_from_quat(ori)
    return _cached_pair(command.get_pose_cache(), "obs_motion_anchor_rel", _compute)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _motion_anchor_rel(command)[0]


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _motion_anchor_rel(command)[1]


def _obj_rel(command: MotionCommand):
    def _compute():
        pos_b, ori_b = subtract_frame_transforms(
            command.robot_anchor_pos_w,
            command.robot_anchor_quat_w,
            command.obj_pos_w,
            command.obj_quat_w,
        )
        return pos_b.view(command.num_envs, -1), _rot6d_from_quat(ori_b)
    return _cached_pair(command.get_pose_cache(), "obs_obj_rel", _compute)


def obj_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _obj_rel(command)[0].clone()


def obj_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _obj_rel(command)[1].clone()


def _ref_obj_rel(command: MotionCommand):
    def _compute():
        pos_b, ori_b = subtract_frame_transforms(
            command.robot_anchor_pos_w,
            command.robot_anchor_quat_w,
            command.obj_ref_pos_w,
            command.obj_ref_quat_w,
        )
        return pos_b.view(command.num_envs, -1), _rot6d_from_quat(ori_b)
    return _cached_pair(command.get_pose_cache(), "obs_ref_obj_rel", _compute)


def ref_obj_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _ref_obj_rel(command)[0]


def ref_obj_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _ref_obj_rel(command)[1]


def obj_lin_vel_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return quat_apply_inverse(command.robot_anchor_quat_w, command.obj_lin_vel_w).view(env.num_envs, -1)


def obj_ang_vel_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return quat_apply_inverse(command.robot_anchor_quat_w, command.obj_ang_vel_w).view(env.num_envs, -1)


def ref_obj_lin_vel_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return quat_apply_inverse(command.robot_anchor_quat_w, command.obj_ref_lin_vel_w).view(env.num_envs, -1)


def ref_obj_ang_vel_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return quat_apply_inverse(command.robot_anchor_quat_w, command.obj_ref_ang_vel_w).view(env.num_envs, -1)


def _obj_motion_rel(command: MotionCommand):
    def _compute():
        pos, ori = subtract_frame_transforms(
            command.obj_pos_w,
            command.obj_quat_w,
            command.obj_ref_pos_w,
            command.obj_ref_quat_w,
        )
        return pos.view(command.num_envs, -1), _rot6d_from_quat(ori)
    return _cached_pair(command.get_pose_cache(), "obs_obj_motion_rel", _compute)


def obj_motion_pos(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _obj_motion_rel(command)[0]


def obj_motion_ori(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _obj_motion_rel(command)[1]


def joint_pos_vel_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames (joint pos + vel).
    
    Returns:
        torch.Tensor: Shape (num_envs, future_frames * num_joints * 2)
    """
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.joint_pos_vel_future.reshape(env.num_envs, -1)

def teacher_joint_pos_vel_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames (joint pos + vel) from teacher_motion.
    
    Returns:
        torch.Tensor: Shape (num_envs, future_frames * num_joints * 2)
    """
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.teacher_joint_pos_vel_future.reshape(env.num_envs, -1)

def _motion_anchor_future_rel(command: MotionCommand, env: ManagerBasedEnv, use_teacher: bool = False):
    cache_key = "obs_teacher_anchor_future_rel" if use_teacher else "obs_anchor_future_rel"
    def _compute():
        batch_motion_ids, future_timesteps = command.get_future_index(use_teacher=use_teacher)
        n_frames = future_timesteps.shape[-1]
        src_motion = command.active_teacher_motion if use_teacher else command.motion
        future_anchor_pos_w = src_motion.body_pos_w[batch_motion_ids, future_timesteps, command.motion_anchor_body_index] + env.scene.env_origins.unsqueeze(1)
        future_anchor_quat_w = src_motion.body_quat_w[batch_motion_ids, future_timesteps, command.motion_anchor_body_index]
        robot_anchor_pos_w = command.robot_anchor_pos_w.unsqueeze(1).expand(-1, n_frames, -1)
        robot_anchor_quat_w = command.robot_anchor_quat_w.unsqueeze(1).expand(-1, n_frames, -1)
        pos_b, ori_b = subtract_frame_transforms(
            robot_anchor_pos_w.reshape(-1, 3),
            robot_anchor_quat_w.reshape(-1, 4),
            future_anchor_pos_w.reshape(-1, 3),
            future_anchor_quat_w.reshape(-1, 4),
        )
        mat_2cols = matrix_from_quat(ori_b)[..., :2]
        return (
            pos_b.reshape(env.num_envs, n_frames * 3),
            mat_2cols.reshape(env.num_envs, n_frames * 6),
        )
    return _cached_pair(command.get_pose_cache(), cache_key, _compute)


def motion_anchor_pos_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _motion_anchor_future_rel(command, env, use_teacher=False)[0]


def teacher_motion_anchor_pos_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _motion_anchor_future_rel(command, env, use_teacher=True)[0]


def motion_anchor_ori_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _motion_anchor_future_rel(command, env, use_teacher=False)[1]


def teacher_motion_anchor_ori_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _motion_anchor_future_rel(command, env, use_teacher=True)[1]


def _obj_motion_future_rel(command: MotionCommand, env: ManagerBasedEnv, use_teacher: bool = False):
    cache_key = "obs_teacher_obj_future_rel" if use_teacher else "obs_obj_future_rel"
    def _compute():
        batch_motion_ids, future_timesteps = command.get_future_index(use_teacher=use_teacher)
        n_frames = future_timesteps.shape[-1]
        src_motion = command.active_teacher_motion if use_teacher else command.motion
        future_obj_ref_pos_w = src_motion.obj_pos[batch_motion_ids, future_timesteps] + env.scene.env_origins.unsqueeze(1)
        future_obj_ref_quat_w = src_motion.obj_quat[batch_motion_ids, future_timesteps]
        obj_pos_w = command.obj_pos_w.unsqueeze(1).expand(-1, n_frames, -1)
        obj_quat_w = command.obj_quat_w.unsqueeze(1).expand(-1, n_frames, -1)
        pos_o, ori_o = subtract_frame_transforms(
            obj_pos_w.reshape(-1, 3),
            obj_quat_w.reshape(-1, 4),
            future_obj_ref_pos_w.reshape(-1, 3),
            future_obj_ref_quat_w.reshape(-1, 4),
        )
        mat_2cols = matrix_from_quat(ori_o)[..., :2]
        return (
            pos_o.reshape(env.num_envs, n_frames * 3),
            mat_2cols.reshape(env.num_envs, n_frames * 6),
        )
    return _cached_pair(command.get_pose_cache(), cache_key, _compute)


def obj_motion_pos_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _obj_motion_future_rel(command, env, use_teacher=False)[0]


def teacher_obj_motion_pos_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _obj_motion_future_rel(command, env, use_teacher=True)[0]


def obj_motion_ori_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _obj_motion_future_rel(command, env, use_teacher=False)[1]


def teacher_obj_motion_ori_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _obj_motion_future_rel(command, env, use_teacher=True)[1]


def _future_obj_vel_in_anchor(command: MotionCommand, env: ManagerBasedEnv, vel_attr: str, use_teacher: bool = False) -> torch.Tensor:
    batch_motion_ids, future_timesteps = command.get_future_index(use_teacher=use_teacher)
    n_frames = future_timesteps.shape[-1]
    src_motion = command.active_teacher_motion if use_teacher else command.motion
    future_vel_w = getattr(src_motion, vel_attr)[batch_motion_ids, future_timesteps]
    robot_anchor_quat_w = command.robot_anchor_quat_w.unsqueeze(1).expand(-1, n_frames, -1)
    vel_b = quat_apply_inverse(robot_anchor_quat_w.reshape(-1, 4), future_vel_w.reshape(-1, 3))
    return vel_b.reshape(env.num_envs, n_frames * 3)


def ref_obj_lin_vel_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _future_obj_vel_in_anchor(command, env, "obj_lin_vel", use_teacher=False)


def teacher_ref_obj_lin_vel_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _future_obj_vel_in_anchor(command, env, "obj_lin_vel", use_teacher=True)


def ref_obj_ang_vel_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _future_obj_vel_in_anchor(command, env, "obj_ang_vel", use_teacher=False)


def teacher_ref_obj_ang_vel_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _future_obj_vel_in_anchor(command, env, "obj_ang_vel", use_teacher=True)


def _obj2body_rel(command: MotionCommand, env: ManagerBasedEnv):
    def _compute():
        num_bodies = len(command.cfg.body_names)
        pos_b, ori_b = subtract_frame_transforms(
            command.robot_body_pos_w,
            command.robot_body_quat_w,
            command.obj_pos_w[:, None, :].expand(-1, num_bodies, -1),
            command.obj_quat_w[:, None, :].expand(-1, num_bodies, -1),
        )
        mat_2cols = matrix_from_quat(ori_b)[..., :2]
        return pos_b.reshape(env.num_envs, -1), mat_2cols.reshape(env.num_envs, -1)
    return _cached_pair(command.get_pose_cache(), "obs_obj2body_rel", _compute)


def obj2body_pos(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _obj2body_rel(command, env)[0]


def obj2body_ori(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _obj2body_rel(command, env)[1]



def generated_command(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get generated command from generator.
    
    Returns:
        torch.Tensor: Shape (num_envs, future_frames * 3) - flattened predicted anchor angular velocity
    """
    command: MotionCommand = env.command_manager.get_term(command_name)
    generated_command = command.generated_command
    
    return generated_command['action'].reshape(env.num_envs, -1)


def root_lin_vel_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.root_lin_vel_b.reshape(env.num_envs, -1)

def root_ang_vel_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.root_ang_vel_b.reshape(env.num_envs, -1)


def contact_label(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.contact_label.float().reshape(env.num_envs, -1)


def project_gravity(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    gravity_all = command.robot.data.GRAVITY_VEC_W
    gravity_w = (
        gravity_all
        if gravity_all.shape[0] == env.num_envs
        else gravity_all.expand(env.num_envs, -1)
    )
    return quat_apply_inverse(command.robot_base_quat_w, gravity_w).view(env.num_envs, -1).clone()


def joint_pos(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.joint_pos.reshape(env.num_envs, -1)

