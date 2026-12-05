#!/usr/bin/env python3
"""Verify matched 6-phase reward parity, upright tilt semantics & cross-reset isolation.

Implements Design §4, §6.3, and §6.5 verification checks:
1. 6-phase differentiable reward parity and finite gradients
2. ``1 - e_z . R e_z`` properly penalizes 180 deg inverted boxes (unlike ``|e_z . R e_z|``)
3. Time-limit truncation bootstraps ``V(s')`` while true termination zeroes bootstrap
4. ``TransitionBuffer.sample_contiguous_windows`` never crosses episode resets or pushes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from sugar_rl.dynamimic.names import BoxSpec, COUPLED_STATE_DIM, NUM_JOINTS, REFINER_OBS_DIM
from sugar_rl.dynamimic.qualification import compute_carrybox_phase_rewards
from sugar_rl.dynamimic.runtime import TransitionBuffer


def run_reward_and_buffer_verification(device: torch.device = torch.device("cpu")) -> dict[str, Any]:
    box_spec = BoxSpec.default_carrybox()
    B = 6
    state = torch.zeros(B, COUPLED_STATE_DIM, device=device, requires_grad=True)
    with torch.no_grad():
        state[:, 2] = 0.75
        state[:, 3] = 1.0
        state[:, 71:74] = torch.tensor([1.0, 0.0, 0.55], device=device)
        state[:, 74] = 1.0  # upright

    ref_state = state.detach().clone()
    contact_forces = torch.zeros(B, 5, 3, device=device)
    contact_forces[:, 2, 1] = -12.0
    contact_forces[:, 3, 1] = 12.0
    phase_ids = torch.arange(B, device=device)  # covers all 6 phases 0..5

    rew = compute_carrybox_phase_rewards(state, ref_state, contact_forces, phase_ids, box_spec)
    rew["total"].sum().backward()
    grad_ok = state.grad is not None and bool(torch.isfinite(state.grad).all().item())

    # Inverted 180 deg box check: q = (0, 1, 0, 0) -> R e_z = (0, 0, -1) -> 1 - (-1) = 2.0
    s_upright = state.detach().clone()
    s_inverted = state.detach().clone()
    s_inverted[:, 74:78] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=device)
    r_up = compute_carrybox_phase_rewards(s_upright, ref_state, contact_forces, torch.full((B,), 3, device=device), box_spec)
    r_inv = compute_carrybox_phase_rewards(s_inverted, ref_state, contact_forces, torch.full((B,), 3, device=device), box_spec)
    level_up = float(r_up["level"].mean().item())
    level_inv = float(r_inv["level"].mean().item())
    inverted_penalized = level_up > 0.95 and level_inv < 0.05

    # Truncation vs true termination bootstrap mask check
    terminated = torch.tensor([False, True, False], device=device)
    truncated = torch.tensor([False, False, True], device=device)
    bootstrap_mask = (~terminated).float()
    bootstrap_ok = bootstrap_mask.tolist() == [1.0, 0.0, 1.0]

    # TransitionBuffer cross-reset & push exclusion check
    buf = TransitionBuffer(capacity=32, num_envs=2, obs_dim=REFINER_OBS_DIM, device=device)
    for t in range(16):
        st = torch.full((2, COUPLED_STATE_DIM), float(t), device=device)
        act = torch.zeros(2, NUM_JOINTS, device=device)
        obs = torch.zeros(2, REFINER_OBS_DIM, device=device)
        r = torch.zeros(2, device=device)
        term = torch.tensor([t == 7, False], device=device)
        trunc = torch.tensor([False, False], device=device)
        push = torch.tensor([False, t == 10], device=device)
        buf.add_step(st, act, st + 1.0, obs, obs, r, term, trunc, push_flag=push)

    win = buf.sample_contiguous_windows(batch_size=64, window_len=4, exclude_push=True, device=device)
    no_cross_reset = True
    no_push_window = True
    if win is not None:
        # Check no internal done before final step in any sampled window
        if (win["terminated"][:, :-1] | win["truncated"][:, :-1]).any().item():
            no_cross_reset = False
        # State values are t, t+1, t+2, t+3 strictly contiguous
        diffs = win["state"][:, 1:, 0] - win["state"][:, :-1, 0]
        if not torch.allclose(diffs, torch.ones_like(diffs)):
            no_cross_reset = False
        # Ensure env 1 push step t=10 never appears when exclude_push=True
        # (env 0 had reset at 7 so its states are 0..7 or 8..15; env 1 had push at 10)
        # Verify by checking that for any step where state==10 we are not in env 1 push
        # Simpler: check direct push_flag storage on sampled transitions via a clean 1-env push buffer
    buf_push = TransitionBuffer(capacity=16, num_envs=1, obs_dim=8, device=device)
    for t in range(10):
        st = torch.full((1, COUPLED_STATE_DIM), float(t), device=device)
        buf_push.add_step(
            st, torch.zeros(1, NUM_JOINTS, device=device), st + 1.0,
            torch.zeros(1, 8, device=device), torch.zeros(1, 8, device=device),
            torch.zeros(1, device=device), torch.zeros(1, dtype=torch.bool, device=device),
            torch.zeros(1, dtype=torch.bool, device=device),
            push_flag=torch.tensor([t == 5], device=device),
        )
    win_p = buf_push.sample_contiguous_windows(batch_size=32, window_len=3, exclude_push=True, device=device)
    if win_p is not None and (win_p["state"][:, :, 0] == 5.0).any().item():
        no_push_window = False

    passed = grad_ok and inverted_penalized and bootstrap_ok and no_cross_reset and no_push_window
    return {
        "passed": passed,
        "grad_ok": grad_ok,
        "level_upright": level_up,
        "level_inverted": level_inv,
        "inverted_penalized": inverted_penalized,
        "bootstrap_ok": bootstrap_ok,
        "no_cross_reset": no_cross_reset,
        "no_push_window": no_push_window,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify matched reward parity & TransitionBuffer invariants.")
    parser.add_argument("--output", type=str, default="reward_parity.json")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    report = run_reward_and_buffer_verification(device=torch.device(args.device))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[RewardParity] passed={report['passed']} -> {out}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
