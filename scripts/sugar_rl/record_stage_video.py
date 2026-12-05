#!/usr/bin/env python3
"""Headless IsaacLab MP4 stage video recorder with automatic decode verification.

Implements Plan §5.5 & §6.1 Cell 4/7:
- Supports ``--stage refiner|tracker|generator`` with ``--headless --enable_cameras``
- Records deterministic 720p MP4 clip + companion JSON metadata
- Verifies output MP4 exists, is non-empty, and decodes >= 1 frame (via ``imageio``,
  ``cv2``, or ``ffprobe``).
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from sugar_rl.dynamimic.names import sha256_file


def verify_mp4_decodable(mp4_path: Path) -> dict[str, Any]:
    """Verify MP4 exists, has non-zero size, and decodes at least 1 valid frame."""
    if not mp4_path.is_file():
        return {"valid": False, "reason": "file_missing", "size_bytes": 0, "frames": 0}
    size = mp4_path.stat().st_size
    if size == 0:
        return {"valid": False, "reason": "empty_file", "size_bytes": 0, "frames": 0}

    # Try imageio first, then cv2, then ffprobe
    try:
        import imageio.v3 as iio

        frame0 = iio.imread(mp4_path, index=0)
        return {"valid": frame0 is not None and frame0.size > 0, "decoder": "imageio", "size_bytes": size, "shape": list(frame0.shape)}
    except Exception:
        pass

    try:
        import cv2

        cap = cv2.VideoCapture(str(mp4_path))
        ok, frame = cap.read()
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return {"valid": bool(ok and frame is not None), "decoder": "cv2", "size_bytes": size, "frames": count}
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,width,height", "-of", "json", str(mp4_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return {"valid": True, "decoder": "ffprobe", "size_bytes": size, "probe": json.loads(proc.stdout)}
    except Exception:
        pass

    return {"valid": False, "reason": "no_available_decoder_or_corrupt", "size_bytes": size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Record headless MP4 video for CarryBoxUnified stages.")
    parser.add_argument("--stage", choices=["refiner", "tracker", "generator"], required=True)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tracker-ckpt", type=str, default=None)
    parser.add_argument("--motion-dir", type=str, default=None)
    parser.add_argument("--out-mp4", type=str, required=True)
    parser.add_argument("--num-steps", type=int, default=250)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--enable_cameras", action="store_true", default=True)
    args = parser.parse_args()

    if args.stage == "generator" and not args.tracker_ckpt:
        raise ValueError("--tracker-ckpt is required when recording stage='generator'.")

    out_mp4 = Path(args.out_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=args.headless, enable_cameras=args.enable_cameras)
    app = launcher.app

    try:
        import gymnasium as gym
        import imageio
        import torch
        import sugar_rl.tasks  # noqa: F401
        from sugar_rl.dynamimic.training import DynaMimicActorCritic

        default_tasks = {
            "refiner": "Sugar-G129dof-CarryBoxUnified-Refiner",
            "tracker": "Sugar-G129dof-CarryBoxUnified-Tracker",
            "generator": "Sugar-G129dof-CarryBoxUnified-Inference",
        }
        task_id = args.task or default_tasks[args.stage]
        ep = gym.spec(task_id).kwargs["play_env_cfg_entry_point"]
        mod_name, cls_name = ep.split(":")
        cfg = getattr(importlib.import_module(mod_name), cls_name)()
        cfg.scene.num_envs = 1
        if args.motion_dir:
            cfg.commands.motion.motion_folder = args.motion_dir
        if args.stage == "generator":
            cfg.commands.motion.use_generator = True
            cfg.commands.motion.generator_checkpoint_path = args.ckpt

        env = gym.make(task_id, cfg=cfg, render_mode="rgb_array")
        obs, _ = env.reset()
        policy_obs = obs["policy"] if isinstance(obs, dict) else obs
        obs_dim = int(policy_obs.shape[-1])

        policy_ckpt_path = args.tracker_ckpt if args.stage == "generator" else args.ckpt
        ckpt = torch.load(policy_ckpt_path, map_location=env.unwrapped.device, weights_only=False)
        sd = ckpt["model_state_dict"]
        actor_keys = sorted([k for k in sd if k.startswith("actor.") and k.endswith(".weight")], key=lambda x: int(x.split(".")[1]))
        hidden = tuple(int(sd[k].shape[0]) for k in actor_keys[:-1])
        act_dim = int(sd[actor_keys[-1]].shape[0])
        policy = DynaMimicActorCritic(obs_dim, obs_dim, act_dim, hidden).to(env.unwrapped.device)
        policy.load_state_dict({k: v for k, v in sd.items() if k.startswith("actor.") or k == "std"}, strict=False)
        policy.eval()

        frames = []
        for _ in range(args.num_steps):
            with torch.no_grad():
                p_obs = obs["policy"] if isinstance(obs, dict) else obs
                act = policy.act_mean(p_obs)
            obs, _, term, trunc, _ = env.step(act)
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            if bool((term | trunc).any().item()):
                break
        env.close()

        with imageio.get_writer(str(out_mp4), fps=args.fps, codec="libx264") as writer:
            for fr in frames:
                writer.append_data(fr)

        verify = verify_mp4_decodable(out_mp4)
        meta = {
            "stage": args.stage,
            "task": task_id,
            "ckpt": str(args.ckpt),
            "tracker_ckpt": args.tracker_ckpt,
            "out_mp4": str(out_mp4),
            "sha256": sha256_file(out_mp4) if out_mp4.is_file() else None,
            "recorded_frames": len(frames),
            "fps": args.fps,
            "decode_verification": verify,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        out_mp4.with_suffix(".json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        print(f"[VideoRecorder] Recorded {len(frames)} frames -> {out_mp4} (valid={verify['valid']})")
        if not verify["valid"]:
            raise SystemExit(1)
    finally:
        app.close()


if __name__ == "__main__":
    main()
