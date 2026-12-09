#!/usr/bin/env python3
"""Real-time interactive MuJoCo 3D viewer for CarryBoxUnified reference trajectories.

Requires ONLY ``mujoco`` + ``numpy`` (zero PyTorch / IsaacLab / Omniverse).

Quick start:
  1. Instant built-in 5-stage demo (no dataset required):
       D:\\pyenv\\myenv\\python.exe scripts\\mujoco\\view_reference.py --demo
  2. View a generated dataset folder or single clip folder:
       D:\\pyenv\\myenv\\python.exe scripts\\mujoco\\view_reference.py --path data\\CarryBoxUnified\\v4\\val
  3. Toggle live inside the MuJoCo window:
       Space (pause/resume) | ,/. (step -1/+1 frame) | M (kinematic <-> pd_track)
       N/P (next/prev clip) | [/] (0.25x..2.0x speed) | R (restart) | L (loop)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# =============================================================================
# >>> Default reference trajectory path (override via --path or --demo) <<<
# =============================================================================
REFERENCE_PATH = r"data\CarryBoxUnified_v5"
# =============================================================================

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _REPO_ROOT / "source" / "sugar_rl"
if str(_SUGAR_RL_SRC) not in sys.path:
    sys.path.insert(0, str(_SUGAR_RL_SRC))

from sugar_rl.mujoco_verify.ref_viewer import run_reference_viewer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time MuJoCo 3D viewer for CarryBoxUnified reference trajectories.")
    parser.add_argument("--path", type=str, default=REFERENCE_PATH, help="Reference clip dir, split dir, or bundle dir.")
    parser.add_argument("--box-spec", type=str, default=None, help="Optional explicit box_spec.json path.")
    parser.add_argument("--mode", choices=["kinematic", "pd_track"], default="kinematic", help="Initial playback mode.")
    parser.add_argument("--speed", type=float, default=1.0, help="Initial playback speed multiplier (0.25..2.0).")
    parser.add_argument("--clip", type=str, default=None, help="Substring filter to pick a specific clip name.")
    parser.add_argument("--no-loop", action="store_true", help="Pause at last frame instead of looping.")
    parser.add_argument("--demo", action="store_true", help="Ignore --path and play built-in 5-stage demo clips.")
    parser.add_argument("--strict-path", action="store_true", help="Fail if --path does not exist instead of demo fallback.")
    parser.add_argument("--headless", action="store_true", help="Run offscreen without opening a GUI window.")
    parser.add_argument("--record", type=str, default=None, help="Optional output MP4 video path.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit.")
    parser.add_argument(
        "--quality",
        choices=["balanced", "high", "fast"],
        default="balanced",
        help="Graphics quality preset: balanced (default, glossy reflection + smooth LOD, ~60 FPS), high (+ real-time shadows), fast (120+ FPS).",
    )
    args = parser.parse_args()

    result = run_reference_viewer(
        ref_path=None if args.demo else args.path,
        box_spec_path=args.box_spec,
        mode=args.mode,
        speed=args.speed,
        loop=not args.no_loop,
        clip_filter=args.clip,
        auto_demo=not args.strict_path,
        headless=args.headless,
        record_mp4=args.record,
        max_frames=args.max_frames,
        quality=args.quality,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
