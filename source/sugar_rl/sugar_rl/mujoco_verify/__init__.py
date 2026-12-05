"""Offline Windows MuJoCo verification package for SUGAR + DynaMimic CarryBoxUnified.

STRICT ISOLATION: Zero ``isaaclab`` or ``omni`` imports anywhere in this package so it
runs natively in a lightweight Windows Python 3.11 ``.venv-mujoco`` environment.
"""

from sugar_rl.mujoco_verify.ref_viewer import (
    ReferenceClipData,
    build_demo_reference_clips,
    discover_reference_clips,
    run_reference_viewer,
)
from sugar_rl.mujoco_verify.scene_builder import (
    build_carrybox_mjcf_xml,
    write_carrybox_mjcf,
)
from sugar_rl.mujoco_verify.sim_runner import (
    MuJoCoVerifyConfig,
    compare_cross_engine_parity,
    run_mujoco_verification,
)

__all__ = [
    "MuJoCoVerifyConfig",
    "ReferenceClipData",
    "build_carrybox_mjcf_xml",
    "build_demo_reference_clips",
    "compare_cross_engine_parity",
    "discover_reference_clips",
    "run_mujoco_verification",
    "run_reference_viewer",
    "write_carrybox_mjcf",
]
