# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""


import gymnasium as gym
import pathlib
import sys

sys.path.insert(0, f"{pathlib.Path(__file__).parent.parent}")
from list_envs import import_packages  # noqa: F401

sys.path.pop(0)

tasks = []
for task_spec in gym.registry.values():
    if "Sugar" in task_spec.id and "Isaac" not in task_spec.id:
        tasks.append(task_spec.id)

import argparse
import os

try:
    import argcomplete
except ImportError:
    argcomplete = None

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, choices=tasks, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--save_interval", type=int, default=None, help="Checkpoint save interval (in iterations).")
parser.add_argument("--log_dir", type=str, default=None, help="Exact absolute or relative path to the logging directory.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument(
    "--load_from_distillation", action="store_true", default=False,
    help="Load student weights from a distillation checkpoint (converts student->actor mapping)."
)
parser.add_argument(
    "--distill_experiment", type=str,
    default=None,
    help="Path or experiment name of the distillation model. "
         "Use this to load distillation checkpoint from a different task's log directory. "
         "If not set, will auto-derive by replacing 'controller' with 'distill' in current experiment name."
)
parser.add_argument("--motion_folder", type=str, default=None, help="Path to motion folder for the environment.")
parser.add_argument("--teacher_motion_folder", type=str, default=None, help="Path to teacher motion folder for the environment.")
parser.add_argument("--teacher_ckpt", type=str, default=None, help="Path to teacher checkpoint for PPO-BC algorithm.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
if argcomplete is not None:
    argcomplete.autocomplete(parser)
args_cli, hydra_args = parser.parse_known_args()
hydra_args.append("hydra.run.dir=.")
hydra_args.append("hydra.output_subdir=null")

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
        args_cli.kit_args = (
            f"{_existing_kit_args} --/rtx/verifyDriverVersion/enabled=false".strip()
        )

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
# In distributed mode with non-contiguous CUDA_VISIBLE_DEVICES (e.g. "0,5"), Vulkan enumerates all physical GPUs
# while PyTorch/PhysX use logical CUDA indices. Map Kit's active_gpu to the rank's physical GPU index while keeping
# physics_gpu / cuda device on logical local_rank. Single-GPU (including Colab) is completely unaffected.
_phys_vulkan_gpu: int | None = None
if getattr(args_cli, "distributed", False):
    _local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    _cuda_vis = [tok.strip() for tok in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if tok.strip()]
    if 0 <= _local_rank < len(_cuda_vis) and _cuda_vis[_local_rank].isdigit():
        _cand_phys = int(_cuda_vis[_local_rank])
        if _cand_phys != _local_rank:
            _phys_vulkan_gpu = _cand_phys

print(f"[SUGAR-RL] Launching Isaac Sim AppLauncher (task={args_cli.task}, headless={args_cli.headless})...", flush=True)
if _phys_vulkan_gpu is not None:
    _orig_resolve_device = AppLauncher._resolve_device_settings

    def _patched_resolve_device(self, launcher_args: dict):
        _orig_resolve_device(self, launcher_args)
        launcher_args["active_gpu"] = _phys_vulkan_gpu

    AppLauncher._resolve_device_settings = _patched_resolve_device
    try:
        app_launcher = AppLauncher(args_cli)
    finally:
        AppLauncher._resolve_device_settings = _orig_resolve_device
else:
    app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# for distributed training, check minimum supported rsl-rl version
RSL_RL_VERSION = "2.3.1"
installed_version = metadata.version("rsl-rl-lib")
if args_cli.distributed and version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import inspect
import os
import re
import shutil
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner  # TODO: Consider printing the experiment name in the terminal.

import rsl_rl.algorithms
import builtins
from sugar_rl.utils.rsl_rl_bcppo import BCPPO
setattr(builtins, "BCPPO", BCPPO)
setattr(rsl_rl.algorithms, "BCPPO", BCPPO)

import isaaclab.sim as sim_utils
import isaaclab_tasks  # noqa: F401
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import sugar_rl.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _is_path_like(value: str) -> bool:
    if os.path.isabs(value) or "/" in value:
        return True
    if os.sep != "/" and os.sep in value:
        # Distinguish Windows paths (e.g. outputs\run\model.pt) from regex patterns (e.g. model_.*\.pt).
        has_regex_meta = any(ch in value for ch in "*?[]()^$|+")
        has_regex_escape = re.search(r"\\[.*+?^$()\[\]{}|dDsSwWbB]", value) is not None
        return not (has_regex_meta or has_regex_escape)
    return False


def _resolve_checkpoint_in_dir(directory: str, checkpoint_pattern: str | None) -> str | None:
    """Resolve a checkpoint directly inside ``directory`` via exact filename or regex + natural sort."""
    if not os.path.isdir(directory):
        return None
    if checkpoint_pattern:
        direct_candidate = os.path.join(directory, checkpoint_pattern)
        if os.path.isfile(direct_candidate):
            return os.path.abspath(direct_candidate)
    pattern = checkpoint_pattern or r"model_.*\.pt"
    matches = [
        f
        for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f)) and re.match(pattern, f)
    ]
    if not matches:
        return None
    matches.sort(key=lambda name: [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)])
    return os.path.abspath(os.path.join(directory, matches[-1]))


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )
    if getattr(args_cli, "save_interval", None) is not None:
        agent_cfg.save_interval = int(args_cli.save_interval)

    if getattr(args_cli, "motion_folder", None) is not None:
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion"):
            env_cfg.commands.motion.motion_folder = args_cli.motion_folder

    if getattr(args_cli, "teacher_motion_folder", None) is not None:
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion"):
            env_cfg.commands.motion.teacher_motion_folder = args_cli.teacher_motion_folder

    if getattr(args_cli, "teacher_ckpt", None) is not None:
        if hasattr(agent_cfg, "algorithm") and hasattr(agent_cfg.algorithm, "teacher_ckpt"):
            agent_cfg.algorithm.teacher_ckpt = args_cli.teacher_ckpt

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    agent_cfg.device = env_cfg.sim.device

    # multi-gpu training configuration
    global_rank = 0
    world_size = 1
    if args_cli.distributed:
        torch.cuda.set_device(app_launcher.local_rank)
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        global_rank = int(os.environ.get("RANK", getattr(app_launcher, "global_rank", app_launcher.local_rank)))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        if world_size <= 1 and global_rank == 0:
            print(
                "[WARNING] --distributed is enabled without torchrun (WORLD_SIZE=1); running single-process.",
                flush=True,
            )

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed
    is_main_process = global_rank == 0

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    if args_cli.log_dir is not None:
        log_dir = os.path.abspath(args_cli.log_dir)
        print(f"[INFO] Command line requested exact log_dir: {log_dir}")
    else:
        print(f"[INFO] Logging experiment in directory: {log_root_path}")
        # specify directory for logging runs: {time-stamp}_{run_name}
        log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        # This way, the Ray Tune workflow can extract experiment name.
        print(f"Exact experiment name requested from command line: {log_dir}")
        if agent_cfg.run_name:
            log_dir += f"_{agent_cfg.run_name}"
        log_dir = os.path.join(log_root_path, log_dir)

    # In headless training without video, strip remote NVIDIA Nucleus MDL ground shaders &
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
    # Scale PhysX rigid patch buffer to num_envs so smaller GPUs (T4/L4) avoid unnecessary VRAM pre-allocation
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
    print(f"[SUGAR-RL] Creating IsaacLab env ({args_cli.task}, num_envs={env_cfg.scene.num_envs})...", flush=True)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    should_load_ckpt = (
        agent_cfg.resume
        or args_cli.load_from_distillation
        or agent_cfg.algorithm.class_name == "Distillation"
    )
    if should_load_ckpt:
        if args_cli.checkpoint is not None and os.path.isfile(args_cli.checkpoint):
            resume_path = os.path.abspath(args_cli.checkpoint)
        elif args_cli.checkpoint is not None and _is_path_like(args_cli.checkpoint):
            raise FileNotFoundError(f"Checkpoint file not found: {args_cli.checkpoint}")
        elif args_cli.load_from_distillation:
            # Determine distillation log directory (similar to --teacher_experiment in distill.py)
            if args_cli.distill_experiment is not None:
                if os.path.isabs(args_cli.distill_experiment) or os.path.isdir(args_cli.distill_experiment):
                    distill_log_path = os.path.abspath(args_cli.distill_experiment)
                else:
                    distill_log_path = os.path.join("logs", "rsl_rl", args_cli.distill_experiment)
                    distill_log_path = os.path.abspath(distill_log_path)
            else:
                # Auto-derive: replace 'controller' with 'distill' in the experiment name
                distill_experiment_name = agent_cfg.experiment_name.replace("controller", "distill")
                distill_log_path = os.path.join("logs", "rsl_rl", distill_experiment_name)
                distill_log_path = os.path.abspath(distill_log_path)
            print(f"[INFO] Loading distillation checkpoint from directory: {distill_log_path}")
            resume_path = (
                _resolve_checkpoint_in_dir(distill_log_path, agent_cfg.load_checkpoint)
                or get_checkpoint_path(distill_log_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
            )
        else:
            resume_path = None
            if args_cli.log_dir is not None and os.path.isdir(log_dir):
                resume_path = _resolve_checkpoint_in_dir(log_dir, agent_cfg.load_checkpoint)
                if resume_path is None:
                    try:
                        resume_path = get_checkpoint_path(log_dir, agent_cfg.load_run, agent_cfg.load_checkpoint)
                    except (ValueError, FileNotFoundError):
                        resume_path = None
            if resume_path is None:
                resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording (main process only in multi-GPU runs)
    if args_cli.video and is_main_process:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if should_load_ckpt:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        if args_cli.load_from_distillation:
            # Load student weights from distillation checkpoint and map to actor
            checkpoint = torch.load(resume_path, map_location=agent_cfg.device, weights_only=False)
            distill_state_dict = checkpoint["model_state_dict"]
            
            # Convert student -> actor mapping
            actor_critic_state_dict = {}
            for key, value in distill_state_dict.items():
                if key.startswith("student."):
                    new_key = key.replace("student.", "actor.")
                    actor_critic_state_dict[new_key] = value
                elif key.startswith("student_obs_normalizer."):
                    new_key = key.replace("student_obs_normalizer.", "actor_obs_normalizer.")
                    actor_critic_state_dict[new_key] = value
                elif key in ["std", "log_std"]:
                    actor_critic_state_dict[key] = value
                # Skip teacher-related parameters
            
            # Load only actor part, critic remains randomly initialized
            runner.alg.policy.load_state_dict(actor_critic_state_dict, strict=False)
            print(f"[INFO]: Loaded student weights from distillation checkpoint (actor only, critic randomly initialized)")
        else:
            # load previously trained model
            runner.load(resume_path)
            if hasattr(runner.alg, "update_step"):
                runner.alg.update_step = runner.current_learning_iteration
                print(f"[INFO]: Restored BCPPO update_step to {runner.alg.update_step}")
            if (
                hasattr(runner.alg, "learning_rate")
                and hasattr(runner.alg, "optimizer")
                and runner.alg.optimizer is not None
                and runner.alg.optimizer.param_groups
            ):
                runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
                print(f"[INFO]: Restored algorithm learning_rate to {runner.alg.learning_rate}")

    # dump the configuration into log-directory (main process only to avoid DDP file races)
    if is_main_process:
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        # export_deploy_cfg(env.unwrapped, log_dir)
        # copy the environment configuration file to the log directory
        shutil.copy(
            inspect.getfile(env_cfg.__class__),
            os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
        )

        # run training
        dist_info = f", world_size={world_size}" if args_cli.distributed else ""
        print(
            f"[SUGAR-RL] Starting RSL-RL training: task={args_cli.task}, num_envs={env_cfg.scene.num_envs}{dist_info}, "
            f"current_iter={runner.current_learning_iteration}, num_iterations={agent_cfg.max_iterations}, "
            f"save_interval={agent_cfg.save_interval}, log_dir={log_dir}",
            flush=True,
        )
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # Flush TensorBoard / stdout before exit. In headless non-video mode on Blackwell/Colab,
    # Isaac Sim's PhysX CUDA plugin teardown (env.close / simulation_app.close) can SIGSEGV
    # AFTER training & final checkpoints are already saved; exit cleanly with os._exit(0).
    writer = getattr(runner, "writer", None)
    if writer is not None:
        try:
            writer.flush()
            writer.close()
        except Exception:
            pass
    sys.stdout.flush()
    sys.stderr.flush()
    if args_cli.distributed and torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()
        except Exception:
            pass
    if getattr(args_cli, "headless", False) and not getattr(args_cli, "video", False):
        if is_main_process:
            print(f"[SUGAR-RL] Training finished cleanly (log_dir={log_dir}); exiting headless process.", flush=True)
        os._exit(0)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
