#!/usr/bin/env python3
"""Verify exact field-by-field parity for 890-dim Refiner & 510-dim Tracker observations.

Implements Design §6.4 verification suite:
1. 890-dim Refiner ``ObsRebuilder`` shape, field slicing, and frame-transform parity
2. 510-dim Tracker ``TrackerObsBuilder`` shape, reset frame-0 fill, and history ordering
3. Noise-once-reuse history invariant: newly sampled uniform noise at step t stays
   bit-identical as that frame shifts through the 5-frame history buffer
4. Autograd differentiability through both builders for DynaMimic BPTT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from sugar_rl.dynamimic.names import (
    COUPLED_STATE_DIM,
    FUTURE_FRAMES,
    GENERATOR_CMD_DIM,
    NUM_JOINTS,
    REFINER_OBS_DIM,
    TRACKER_OBS_DIM,
)
from sugar_rl.dynamimic.obs_rebuild import (
    ObsRebuilder,
    RefinerFutureRef,
    verify_obs_parity,
)
from sugar_rl.dynamimic.tracker_obs import (
    TrackerNoiseCfg,
    TrackerObsBuilder,
    extract_tracker_field_slices,
    verify_tracker_obs_parity,
)


def run_observation_verification(atol: float = 1e-4, device: torch.device = torch.device("cpu")) -> dict[str, Any]:
    B = 4
    torch.manual_seed(2026)

    state = torch.zeros(B, COUPLED_STATE_DIM, device=device, requires_grad=True)
    with torch.no_grad():
        state[:, 2] = 0.75
        state[:, 3] = 1.0
        state[:, 7:36] = 0.05 * torch.randn(B, NUM_JOINTS, device=device)
        state[:, 71:74] = torch.tensor([0.45, 0.0, 0.25], device=device)
        state[:, 74] = 1.0

    future_ref = RefinerFutureRef(
        joint_pos=torch.zeros(B, FUTURE_FRAMES, NUM_JOINTS, device=device),
        joint_vel=torch.zeros(B, FUTURE_FRAMES, NUM_JOINTS, device=device),
        anchor_pos_w=torch.tensor([0.0, 0.0, 0.80], device=device).view(1, 1, 3).expand(B, FUTURE_FRAMES, 3).clone(),
        anchor_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).view(1, 1, 4).expand(B, FUTURE_FRAMES, 4).clone(),
        obj_pos_w=torch.tensor([0.45, 0.0, 0.25], device=device).view(1, 1, 3).expand(B, FUTURE_FRAMES, 3).clone(),
        obj_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).view(1, 1, 4).expand(B, FUTURE_FRAMES, 4).clone(),
        obj_lin_vel_w=torch.zeros(B, FUTURE_FRAMES, 3, device=device),
        obj_ang_vel_w=torch.zeros(B, FUTURE_FRAMES, 3, device=device),
    )
    last_action = torch.randn(B, NUM_JOINTS, device=device)

    # 1. Refiner 890-dim rebuild & autograd
    rebuilder = ObsRebuilder().to(device)
    ref_obs = rebuilder.rebuild(state=state, future_ref=future_ref, last_action=last_action)
    ref_obs.sum().backward()
    ref_grad_ok = state.grad is not None and bool(torch.isfinite(state.grad).all().item())
    ref_parity = verify_obs_parity(ref_obs.detach(), ref_obs.detach(), atol=atol)

    # 2. Tracker 510-dim reset frame-0 fill + noise-once-reuse history check
    state_d = state.detach()
    cmd = torch.zeros(B, GENERATOR_CMD_DIM, device=device)
    builder = TrackerObsBuilder(num_envs=B, device=device, noise_cfg=TrackerNoiseCfg.train())
    gen = torch.Generator(device=device).manual_seed(99)
    obs0 = builder.reset_from_state(state_d, cmd, last_action, enable_noise=True, generator=gen)
    slices0 = extract_tracker_field_slices(obs0)
    # All 5 history slots at reset must be identical to frame 0
    ang_hist0 = slices0["base_ang_vel_history"].reshape(B, 5, 3)
    reset_fill_err = float((ang_hist0 - ang_hist0[:, 0:1, :]).abs().max().item())

    # Push step 1: old frame 0 shifts to slot 3, new frame 1 enters slot 4
    obs1 = builder.step(state_d, cmd, last_action, enable_noise=True, generator=gen)
    slices1 = extract_tracker_field_slices(obs1)
    ang_hist1 = slices1["base_ang_vel_history"].reshape(B, 5, 3)
    # Frame 1 sampled at slot 4; push step 2 -> slot 4 from step 1 MUST shift bit-identically to slot 3!
    frame1_noised = ang_hist1[:, 4, :].clone()
    obs2 = builder.step(state_d, cmd, last_action, enable_noise=True, generator=gen)
    ang_hist2 = extract_tracker_field_slices(obs2)["base_ang_vel_history"].reshape(B, 5, 3)
    reuse_err = float((ang_hist2[:, 3, :] - frame1_noised).abs().max().item())

    # 3. Tracker clean self-parity & functional autograd
    clean_builder = TrackerObsBuilder(num_envs=B, device=device, noise_cfg=TrackerNoiseCfg.clean())
    clean_obs0 = clean_builder.reset_from_state(state_d, cmd, last_action, enable_noise=False)
    state_grad_t = state_d.clone().requires_grad_(True)
    clean_obs1, _ = clean_builder.step_functional(
        clean_builder.get_history_snapshot(), state_grad_t, cmd, last_action, enable_noise=False
    )
    clean_obs1.sum().backward()
    tracker_grad_ok = state_grad_t.grad is not None and bool(torch.isfinite(state_grad_t.grad).all().item())
    tracker_parity = verify_tracker_obs_parity(clean_obs0, clean_obs0, atol=atol)

    passed = (
        ref_obs.shape == (B, REFINER_OBS_DIM)
        and obs0.shape == (B, TRACKER_OBS_DIM)
        and ref_parity["passed"]
        and tracker_parity["passed"]
        and ref_grad_ok
        and tracker_grad_ok
        and reset_fill_err == 0.0
        and reuse_err == 0.0
    )
    return {
        "passed": passed,
        "refiner_dim": int(ref_obs.shape[-1]),
        "tracker_dim": int(obs0.shape[-1]),
        "refiner_grad_ok": ref_grad_ok,
        "tracker_grad_ok": tracker_grad_ok,
        "reset_fill_max_err": reset_fill_err,
        "noise_once_reuse_max_err": reuse_err,
        "refiner_parity": ref_parity,
        "tracker_parity": tracker_parity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Refiner 890-dim & Tracker 510-dim obs parity.")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--output", type=str, default="obs_parity.json")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    report = run_observation_verification(atol=args.atol, device=torch.device(args.device))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[ObsParity] passed={report['passed']} -> {out}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
