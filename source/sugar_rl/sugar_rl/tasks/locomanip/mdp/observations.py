from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms, quat_apply, quat_inv

from sugar_rl.tasks.locomanip.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _get_robot_body_b(env: ManagerBasedEnv, command: MotionCommand) -> tuple[torch.Tensor, torch.Tensor]:
    cache = command.get_step_cache()
    res = cache.get("obs_robot_body_b")
    if res is None:
        num_bodies = len(command.cfg.body_names)
        pos_b, ori_b = subtract_frame_transforms(
            command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
            command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
            command.robot_body_pos_w,
            command.robot_body_quat_w,
        )
        res = (pos_b.view(env.num_envs, -1), matrix_from_quat(ori_b)[..., :2].reshape(env.num_envs, -1))
        cache["obs_robot_body_b"] = res
    return res


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_robot_body_b(env, command)[0]


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_robot_body_b(env, command)[1]


def _get_motion_anchor_b(env: ManagerBasedEnv, command: MotionCommand) -> tuple[torch.Tensor, torch.Tensor]:
    cache = command.get_step_cache()
    res = cache.get("obs_motion_anchor_b")
    if res is None:
        pos, ori = subtract_frame_transforms(
            command.robot_anchor_pos_w,
            command.robot_anchor_quat_w,
            command.anchor_pos_w,
            command.anchor_quat_w,
        )
        res = (pos.view(env.num_envs, -1), matrix_from_quat(ori)[..., :2].reshape(env.num_envs, -1))
        cache["obs_motion_anchor_b"] = res
    return res


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_motion_anchor_b(env, command)[0]


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_motion_anchor_b(env, command)[1]


def _get_obj_b(env: ManagerBasedEnv, command: MotionCommand) -> tuple[torch.Tensor, torch.Tensor]:
    cache = command.get_step_cache()
    res = cache.get("obs_obj_b")
    if res is None:
        pos_b, ori_b = subtract_frame_transforms(
            command.robot_anchor_pos_w,
            command.robot_anchor_quat_w,
            command.obj_pos_w,
            command.obj_quat_w,
        )
        res = (pos_b.view(env.num_envs, -1), matrix_from_quat(ori_b)[..., :2].reshape(env.num_envs, -1))
        cache["obs_obj_b"] = res
    return res


def obj_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_obj_b(env, command)[0]


def obj_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_obj_b(env, command)[1]


def _get_ref_obj_b(env: ManagerBasedEnv, command: MotionCommand) -> tuple[torch.Tensor, torch.Tensor]:
    cache = command.get_step_cache()
    res = cache.get("obs_ref_obj_b")
    if res is None:
        pos_b, ori_b = subtract_frame_transforms(
            command.robot_anchor_pos_w,
            command.robot_anchor_quat_w,
            command.obj_ref_pos_w,
            command.obj_ref_quat_w,
        )
        res = (pos_b.view(env.num_envs, -1), matrix_from_quat(ori_b)[..., :2].reshape(env.num_envs, -1))
        cache["obs_ref_obj_b"] = res
    return res


def ref_obj_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_ref_obj_b(env, command)[0]


def ref_obj_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_ref_obj_b(env, command)[1]


def obj_lin_vel_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    rot_mat = command.get_robot_anchor_inv_rot_mat()
    return torch.bmm(rot_mat, command.obj_lin_vel_w.unsqueeze(-1)).squeeze(-1).view(env.num_envs, -1)


def obj_ang_vel_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    rot_mat = command.get_robot_anchor_inv_rot_mat()
    return torch.bmm(rot_mat, command.obj_ang_vel_w.unsqueeze(-1)).squeeze(-1).view(env.num_envs, -1)


def ref_obj_lin_vel_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    rot_mat = command.get_robot_anchor_inv_rot_mat()
    return torch.bmm(rot_mat, command.obj_ref_lin_vel_w.unsqueeze(-1)).squeeze(-1).view(env.num_envs, -1)


def ref_obj_ang_vel_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    rot_mat = command.get_robot_anchor_inv_rot_mat()
    return torch.bmm(rot_mat, command.obj_ref_ang_vel_w.unsqueeze(-1)).squeeze(-1).view(env.num_envs, -1)


def _get_obj_motion(env: ManagerBasedEnv, command: MotionCommand) -> tuple[torch.Tensor, torch.Tensor]:
    cache = command.get_step_cache()
    res = cache.get("obs_obj_motion")
    if res is None:
        pos, ori = subtract_frame_transforms(
            command.obj_pos_w,
            command.obj_quat_w,
            command.obj_ref_pos_w,
            command.obj_ref_quat_w,
        )
        res = (pos.view(env.num_envs, -1), matrix_from_quat(ori)[..., :2].reshape(env.num_envs, -1))
        cache["obs_obj_motion"] = res
    return res


def obj_motion_pos(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_obj_motion(env, command)[0]


def obj_motion_ori(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_obj_motion(env, command)[1]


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

def _get_future_anchor_b(env: ManagerBasedEnv, command: MotionCommand, use_teacher: bool) -> tuple[torch.Tensor, torch.Tensor]:
    cache = command.get_step_cache()
    key = ("obs_fut_anchor_b", bool(use_teacher))
    res = cache.get(key)
    if res is None:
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
        res = (pos_b.reshape(env.num_envs, -1), mat_2cols.reshape(env.num_envs, -1))
        cache[key] = res
    return res


def motion_anchor_pos_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of reference anchor positions in current robot base frame."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_future_anchor_b(env, command, False)[0]


def teacher_motion_anchor_pos_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of reference anchor positions in current robot base frame from teacher_motion."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_future_anchor_b(env, command, True)[0]


def motion_anchor_ori_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of reference anchor orientations in current robot base frame."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_future_anchor_b(env, command, False)[1]


def teacher_motion_anchor_ori_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of reference anchor orientations in current robot base frame from teacher_motion."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_future_anchor_b(env, command, True)[1]


def _get_future_obj_motion(env: ManagerBasedEnv, command: MotionCommand, use_teacher: bool) -> tuple[torch.Tensor, torch.Tensor]:
    cache = command.get_step_cache()
    key = ("obs_fut_obj_motion", bool(use_teacher))
    res = cache.get(key)
    if res is None:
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
        res = (pos_o.reshape(env.num_envs, -1), mat_2cols.reshape(env.num_envs, -1))
        cache[key] = res
    return res


def obj_motion_pos_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of object motion positions in current object frame."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_future_obj_motion(env, command, False)[0]


def teacher_obj_motion_pos_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of object motion positions in current object frame from teacher_motion."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_future_obj_motion(env, command, True)[0]


def obj_motion_ori_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of object motion orientations in current object frame."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_future_obj_motion(env, command, False)[1]


def teacher_obj_motion_ori_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of object motion orientations in current object frame from teacher_motion."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_future_obj_motion(env, command, True)[1]


def ref_obj_lin_vel_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of reference object linear velocities in current robot base frame."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    batch_motion_ids, future_timesteps = command.get_future_index()
    future_vel_w = command.motion.obj_lin_vel[batch_motion_ids, future_timesteps]
    rot_mat = command.get_robot_anchor_inv_rot_mat()
    return torch.matmul(future_vel_w, rot_mat.transpose(-1, -2)).reshape(env.num_envs, -1)


def teacher_ref_obj_lin_vel_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of reference object linear velocities in current robot base frame from teacher_motion."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    batch_motion_ids, future_timesteps = command.get_future_index(use_teacher=True)
    future_vel_w = command.active_teacher_motion.obj_lin_vel[batch_motion_ids, future_timesteps]
    rot_mat = command.get_robot_anchor_inv_rot_mat()
    return torch.matmul(future_vel_w, rot_mat.transpose(-1, -2)).reshape(env.num_envs, -1)


def ref_obj_ang_vel_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of reference object angular velocities in current robot base frame."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    batch_motion_ids, future_timesteps = command.get_future_index()
    future_vel_w = command.motion.obj_ang_vel[batch_motion_ids, future_timesteps]
    rot_mat = command.get_robot_anchor_inv_rot_mat()
    return torch.matmul(future_vel_w, rot_mat.transpose(-1, -2)).reshape(env.num_envs, -1)


def teacher_ref_obj_ang_vel_b_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get current + future frames of reference object angular velocities in current robot base frame from teacher_motion."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    batch_motion_ids, future_timesteps = command.get_future_index(use_teacher=True)
    future_vel_w = command.active_teacher_motion.obj_ang_vel[batch_motion_ids, future_timesteps]
    rot_mat = command.get_robot_anchor_inv_rot_mat()
    return torch.matmul(future_vel_w, rot_mat.transpose(-1, -2)).reshape(env.num_envs, -1)


def _get_obj2body_b(env: ManagerBasedEnv, command: MotionCommand) -> tuple[torch.Tensor, torch.Tensor]:
    cache = command.get_step_cache()
    res = cache.get("obs_obj2body")
    if res is None:
        num_bodies = len(command.cfg.body_names)
        pos_b, ori_b = subtract_frame_transforms(
            command.robot_body_pos_w,
            command.robot_body_quat_w,
            command.obj_pos_w[:, None, :].expand(-1, num_bodies, -1),
            command.obj_quat_w[:, None, :].expand(-1, num_bodies, -1),
        )
        res = (pos_b.reshape(env.num_envs, -1), matrix_from_quat(ori_b)[..., :2].reshape(env.num_envs, -1))
        cache["obs_obj2body"] = res
    return res


def obj2body_pos(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get object position in each body frame."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_obj2body_b(env, command)[0]


def obj2body_ori(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get object orientation in each body frame (as 6D rotation)."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return _get_obj2body_b(env, command)[1]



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
    gravity_w = torch.tensor([0.0, 0.0, -1.0], device=command.device).expand(env.num_envs, 3)
    project_gravity = quat_apply(quat_inv(command.robot_base_quat_w), gravity_w) 
    return project_gravity.view(env.num_envs, -1)


def joint_pos(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.joint_pos.reshape(env.num_envs, -1)

