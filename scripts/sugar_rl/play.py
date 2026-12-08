# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
from importlib.metadata import version

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--replay", action="store_true", default=False, help="Use RobotPlayEnvCfg instead of RobotDistillPlayEnvCfg for distill tasks.")
parser.add_argument("--generator_checkpoint", type=str, default=None, help="Path to the generator checkpoint.")
parser.add_argument("--eval_random_motion", action="store_true", default=False, help="Enable random motion evaluation.")
parser.add_argument("--eval_mode", action="store_true", default=False, help="Enable evaluation mode.")
parser.add_argument("--eval_max_time", type=int, default=None, help="Maximum evaluation time steps.")
parser.add_argument("--rollout_dir", type=str, default=None, help="Directory to save rollout data.")
parser.add_argument("--motion_folder", type=str, default=None, help="Path to motion folder for the environment.")
parser.add_argument("--teacher_motion_folder", type=str, default=None, help="Path to teacher motion folder for the environment.")
parser.add_argument("--teacher_ckpt", type=str, default=None, help="Path to teacher checkpoint for PPO-BC algorithm.")
parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for play/rollout environment.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# Headless cloud / Colab compatibility: accept EULA, wire Vulkan ICD, and disable strict RTX driver-version check
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("ACCEPT_EULA", "Y")
os.environ.setdefault("PRIVACY_CONSENT", "Y")
if not os.environ.get("VK_DRIVER_FILES") or not os.environ.get("VK_ICD_FILENAMES"):
    for _icd in ("/etc/vulkan/icd.d/nvidia_icd.json", "/usr/share/vulkan/icd.d/nvidia_icd.json"):
        if os.path.isfile(_icd):
            os.environ.setdefault("VK_DRIVER_FILES", _icd)
            os.environ.setdefault("VK_ICD_FILENAMES", _icd)
            break
if getattr(args_cli, "headless", False):
    _existing_kit_args = (getattr(args_cli, "kit_args", "") or "").strip()
    if "verifyDriverVersion" not in _existing_kit_args:
        args_cli.kit_args = f"{_existing_kit_args} --/rtx/verifyDriverVersion/enabled=false".strip()

# launch omniverse app
print(f"[SUGAR-RL:play] Launching Isaac Sim AppLauncher (task={args_cli.task}, headless={args_cli.headless})...", flush=True)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

from rsl_rl.runners import OnPolicyRunner

import rsl_rl.algorithms
import builtins
from sugar_rl.utils.rsl_rl_bcppo import BCPPO
setattr(builtins, "BCPPO", BCPPO)
setattr(rsl_rl.algorithms, "BCPPO", BCPPO)

import isaaclab.sim as sim_utils
import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

import sugar_rl.tasks  # noqa: F401
from sugar_rl.utils.parser_cfg import parse_env_cfg


def main():
    """Play with RSL-RL agent."""
    
    # Handle --replay parameter: force use RobotPlayEnvCfg
    if args_cli.replay:
        task_spec = gym.spec(args_cli.task)
        if task_spec and "play_env_cfg_entry_point" in task_spec.kwargs:
            # Extract the module path and force use RobotPlayEnvCfg
            original_cfg = task_spec.kwargs["play_env_cfg_entry_point"]
            module_path = original_cfg.rsplit(":", 1)[0]  # Get module path before ':'
            print(f"[INFO] Original play_env_cfg_entry_point: {original_cfg}")
            task_spec.kwargs["play_env_cfg_entry_point"] = f"{module_path}:RobotPlayEnvCfg"
            print(f"[INFO] --replay flag detected: Forcing use of RobotPlayEnvCfg")
            # raise SystemExit("Restart the script to apply the --replay flag changes.")
    
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )

    if args_cli.generator_checkpoint:
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion") and hasattr(env_cfg.commands.motion, "generator_checkpoint_path"):
            print(f"[INFO] Overriding generator checkpoint path: {args_cli.generator_checkpoint}")
            env_cfg.commands.motion.generator_checkpoint_path = args_cli.generator_checkpoint

    if args_cli.eval_random_motion:
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion") and hasattr(env_cfg.commands.motion, "eval_random_motion"):
            print(f"[INFO] Overriding eval_random_motion: True")
            env_cfg.commands.motion.eval_random_motion = True

    if args_cli.eval_mode:
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion") and hasattr(env_cfg.commands.motion, "eval_mode"):
            print(f"[INFO] Overriding eval_mode: True")
            env_cfg.commands.motion.eval_mode = True

    if args_cli.eval_max_time is not None:
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion") and hasattr(env_cfg.commands.motion, "eval_max_time"):
            print(f"[INFO] Overriding eval_max_time: {args_cli.eval_max_time}")
            env_cfg.commands.motion.eval_max_time = args_cli.eval_max_time
            
    if args_cli.rollout_dir is not None:
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion"):
            print(f"[INFO] Overriding rollout_dir: {args_cli.rollout_dir}")
            env_cfg.commands.motion.rollout_dir = args_cli.rollout_dir
            
    if getattr(args_cli, "motion_folder", None) is not None:
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion"):
            print(f"[INFO] Overriding motion_folder: {args_cli.motion_folder}")
            env_cfg.commands.motion.motion_folder = args_cli.motion_folder

    if getattr(args_cli, "teacher_motion_folder", None) is not None:
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion"):
            print(f"[INFO] Overriding teacher_motion_folder: {args_cli.teacher_motion_folder}")
            env_cfg.commands.motion.teacher_motion_folder = args_cli.teacher_motion_folder

    if getattr(args_cli, "seed", None) is not None:
        print(f"[INFO] Overriding env seed: {args_cli.seed}")
        env_cfg.seed = int(args_cli.seed)
    
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    agent_cfg.device = env_cfg.sim.device

    if getattr(args_cli, "teacher_ckpt", None) is not None:
        if hasattr(agent_cfg, "algorithm") and hasattr(agent_cfg.algorithm, "teacher_ckpt"):
            print(f"[INFO] Overriding teacher_ckpt: {args_cli.teacher_ckpt}")
            agent_cfg.algorithm.teacher_ckpt = args_cli.teacher_ckpt

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # In headless rollout without video, strip remote NVIDIA Nucleus MDL ground shaders &
    # sensor debug_vis markers to avoid S3/Nucleus fetches and rtx.neuraylib / libGLU stalls on Colab.
    if getattr(args_cli, "headless", False) and not getattr(args_cli, "video", False):
        if hasattr(env_cfg, "scene"):
            terrain_cfg = getattr(env_cfg.scene, "terrain", None)
            if terrain_cfg is not None and getattr(terrain_cfg, "visual_material", None) is not None:
                terrain_cfg.visual_material = sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.35, 0.38, 0.42),
                    roughness=0.7,
                )
            for attr_name in vars(env_cfg.scene):
                sub_cfg = getattr(env_cfg.scene, attr_name, None)
                if sub_cfg is not None and hasattr(sub_cfg, "debug_vis") and getattr(sub_cfg, "debug_vis", False):
                    sub_cfg.debug_vis = False
    if (
        hasattr(env_cfg, "sim")
        and hasattr(env_cfg.sim, "physx")
        and hasattr(env_cfg.sim.physx, "gpu_max_rigid_patch_count")
        and hasattr(env_cfg, "scene")
        and getattr(env_cfg.scene, "num_envs", None) is not None
    ):
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(
            2**15, min(10 * 2**15, int(env_cfg.scene.num_envs) * 128)
        )

    # create isaac environment
    print(f"[SUGAR-RL:play] Creating IsaacLab env ({args_cli.task}, num_envs={env_cfg.scene.num_envs})...", flush=True)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if not hasattr(agent_cfg, "class_name") or agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        from rsl_rl.runners import DistillationRunner

        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    # export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    # export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    # export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # reset environment (compatible with rsl-rl-lib 2.x tuple return and 3.x TensorDict return)
    _obs_out = env.get_observations()
    obs = _obs_out[0] if isinstance(_obs_out, tuple) else _obs_out
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, _, _ = env.step(actions)
        unwrapped_env = env.unwrapped
        if hasattr(unwrapped_env, "command_manager") and "motion" in unwrapped_env.command_manager.active_terms:
            motion_cmd = unwrapped_env.command_manager.get_term("motion")
            if getattr(motion_cmd, "rollout_finished", False):
                break
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    if getattr(args_cli, "headless", False) and not getattr(args_cli, "video", False):
        print(f"[SUGAR-RL:play] Rollout/play finished cleanly; exiting headless process.", flush=True)
        os._exit(0)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
