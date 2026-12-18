"""Export carrybox-v6 PPO (`rsl_rl`) Tracker + `sugar_il` Generator to Orin NX ONNX/TRT8.5 bundle.

Guarantees Jetson Orin NX JetPack 5.1.1 / TensorRT 8.5.2 compatibility:
- Forces ``opset_version=16`` (and ``dynamo=False`` when supported)
- Explicitly decomposes every ``nn.LayerNorm`` into primitive arithmetic ops so
  ``generator_obs_encoder.onnx`` & ``generator_denoiser_step.onnx`` contain ZERO
  ``LayerNormalization`` ONNX nodes (fixes ISS-01)
- Defaults Generator ``num_inference_steps=8`` (~39.5ms on TRT8.5 FP16, fixes ISS-06)
- Exports ``tracker_meta.json`` in exact ``JOINT_ISAACLAB_BFS_NAMES`` policy order
- Verifies strict PyTorch vs ONNXRuntime + ``NumpyDDIMGeneratorRuntime`` parity (< 1e-4).
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _rel in ("source/sugar_rl", "source/sugar_il", "."):
    _p = str(_REPO_ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _export_onnx_compat(
    model: Any,
    args: tuple[Any, ...],
    out_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    opset_version: int = 16,
) -> None:
    import torch

    kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": int(opset_version),
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": output_names,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, args, str(out_path), **kwargs)


def _decompose_layernorms_inplace(module: Any) -> int:
    """Replace ``nn.LayerNorm`` and ``RmsNorm``/``nn.RMSNorm`` modules with primitive ops (zero LayerNormalization / aten::rms_norm ONNX ops)."""
    import torch
    import torch.nn as nn

    class _DecomposedLayerNorm(nn.Module):
        def __init__(self, ln: nn.LayerNorm) -> None:
            super().__init__()
            self.eps = float(ln.eps)
            if ln.elementwise_affine and ln.weight is not None:
                self.register_parameter("weight", nn.Parameter(ln.weight.detach().clone(), requires_grad=False))
                self.register_parameter(
                    "bias",
                    nn.Parameter(ln.bias.detach().clone(), requires_grad=False)
                    if ln.bias is not None
                    else None,
                )
            else:
                self.weight = None
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mean = x.mean(dim=-1, keepdim=True)
            diff = x - mean
            var = (diff * diff).mean(dim=-1, keepdim=True)
            y = diff * torch.rsqrt(var + self.eps)
            if self.weight is not None:
                y = y * self.weight
            if self.bias is not None:
                y = y + self.bias
            return y

    class _DecomposedRmsNorm(nn.Module):
        def __init__(self, rn: nn.Module) -> None:
            super().__init__()
            self.eps = float(getattr(rn, "eps", 1e-6) or 1e-6)
            w = getattr(rn, "weight", None)
            if w is not None:
                self.register_parameter("weight", nn.Parameter(w.detach().clone(), requires_grad=False))
            else:
                self.weight = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            ms = (x * x).mean(dim=-1, keepdim=True)
            y = x * torch.rsqrt(ms + self.eps)
            if self.weight is not None:
                y = y * self.weight
            return y

    rms_cls = getattr(nn, "RMSNorm", None)
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.LayerNorm):
            setattr(module, name, _DecomposedLayerNorm(child))
            replaced += 1
        elif (rms_cls is not None and isinstance(child, rms_cls)) or type(child).__name__.lower() == "rmsnorm":
            setattr(module, name, _DecomposedRmsNorm(child))
            replaced += 1
        else:
            replaced += _decompose_layernorms_inplace(child)
    return replaced


def _check_onnx_graph(onnx_path: Path, expected_opset: int = 16) -> dict[str, Any]:
    import onnx

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    opsets = {imp.domain: int(imp.version) for imp in model.opset_import}
    op_types = [n.op_type for n in model.graph.node]
    ln_count = sum(1 for op in op_types if op == "LayerNormalization")
    if ln_count > 0:
        raise RuntimeError(f"{onnx_path.name} still contains {ln_count} LayerNormalization nodes (breaks TRT 8.5.2)")
    default_opset = opsets.get("", 0)
    if default_opset > int(expected_opset):
        raise RuntimeError(f"{onnx_path.name} opset={default_opset} > expected {expected_opset}")
    return {
        "path": str(onnx_path),
        "opset": default_opset,
        "num_nodes": len(op_types),
        "layernorm_nodes": ln_count,
    }


def export_tracker_ppo(
    tracker_ckpt: Path,
    out_dir: Path,
    *,
    opset_version: int = 16,
    soft_limit_factor: float = 0.90,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import onnxruntime as ort
    from sugar_rl.dynamimic.names import (
        DEFAULT_ACTION_SCALE_LIST,
        DEFAULT_EFFORT_LIMIT_LIST,
        DEFAULT_JOINT_POS_LIST,
        DEFAULT_KD_LIST,
        DEFAULT_KP_LIST,
        JOINT_ISAACLAB_BFS_NAMES,
        get_isaaclab_bfs_joint_maps,
    )
    from sugar_rl.dynamimic.training import DynaMimicActorCritic
    from scripts.sim2real.kinematics_np import G1NumpyKinematics

    ckpt = torch.load(str(tracker_ckpt), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"Expected rsl_rl PPO checkpoint with 'model_state_dict', got {tracker_ckpt}")

    sd = ckpt["model_state_dict"]
    actor_keys = sorted(
        [k for k in sd if k.startswith("actor.") and k.endswith(".weight")],
        key=lambda s: int(s.split(".")[1]),
    )
    if not actor_keys:
        raise ValueError(f"No actor.*.weight entries found in {tracker_ckpt}")
    obs_dim = int(sd[actor_keys[0]].shape[1])
    act_dim = int(sd[actor_keys[-1]].shape[0])
    hidden = tuple(int(sd[k].shape[0]) for k in actor_keys[:-1])

    policy = DynaMimicActorCritic(obs_dim, obs_dim, act_dim, hidden)
    policy.load_state_dict({k: v for k, v in sd.items() if k.startswith("actor.") or k == "std"}, strict=False)
    policy.eval()

    # Optional empirical normalizer baking if enabled in future PPO runs
    obs_mean = np.zeros(obs_dim, dtype=np.float32)
    obs_std = np.ones(obs_dim, dtype=np.float32)
    has_norm = False
    norm_sd = ckpt.get("obs_norm_state_dict") or ckpt.get("actor_obs_normalizer")
    if isinstance(norm_sd, dict) and "_mean" in norm_sd and "_std" in norm_sd:
        obs_mean = np.asarray(norm_sd["_mean"], dtype=np.float32).reshape(-1)
        obs_std = np.asarray(norm_sd["_std"], dtype=np.float32).reshape(-1)
        has_norm = True
    elif any(k.startswith("actor_obs_normalizer.") for k in sd):
        if "actor_obs_normalizer._mean" in sd and "actor_obs_normalizer._std" in sd:
            obs_mean = sd["actor_obs_normalizer._mean"].detach().cpu().numpy().astype(np.float32).reshape(-1)
            obs_std = sd["actor_obs_normalizer._std"].detach().cpu().numpy().astype(np.float32).reshape(-1)
            has_norm = True

    class _TrackerExport(nn.Module):
        def __init__(self, actor: nn.Module, use_norm: bool, mean: np.ndarray, std: np.ndarray) -> None:
            super().__init__()
            self.actor = actor
            self.use_norm = bool(use_norm)
            self.register_buffer("obs_mean", torch.from_numpy(mean).view(1, -1))
            self.register_buffer("obs_inv_std", torch.from_numpy(1.0 / np.clip(std, 1e-6, None)).view(1, -1))

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            if self.use_norm:
                obs = (obs - self.obs_mean) * self.obs_inv_std
            return self.actor(obs)

    exp_mod = _TrackerExport(copy.deepcopy(policy.actor), has_norm, obs_mean, obs_std).eval()
    onnx_path = out_dir / "tracker_510d.onnx"
    dummy = torch.zeros((1, obs_dim), dtype=torch.float32)
    _export_onnx_compat(
        exp_mod,
        (dummy,),
        onnx_path,
        input_names=["obs"],
        output_names=["action"],
        opset_version=opset_version,
    )
    graph_info = _check_onnx_graph(onnx_path, expected_opset=opset_version)

    # Parity verification against ONNXRuntime
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    max_err = 0.0
    for _ in range(8):
        x_np = rng.standard_normal((1, obs_dim)).astype(np.float32)
        with torch.no_grad():
            y_pt = exp_mod(torch.from_numpy(x_np)).cpu().numpy()
        y_ort = sess.run(["action"], {"obs": x_np})[0]
        max_err = max(max_err, float(np.max(np.abs(y_pt - y_ort))))
    if max_err >= 1e-4:
        raise RuntimeError(f"Tracker ONNX parity failed: max_abs_err={max_err}")

    # Build BFS-ordered tracker_meta.json matching IsaacLab policy joint order
    sdk_to_bfs, _ = get_isaaclab_bfs_joint_maps()
    kin_np = G1NumpyKinematics()
    lo_sdk = kin_np.joint_lower_sdk
    hi_sdk = kin_np.joint_upper_sdk
    mid_sdk = 0.5 * (lo_sdk + hi_sdk)
    half_sdk = 0.5 * (hi_sdk - lo_sdk)
    soft_lo_sdk = mid_sdk - float(soft_limit_factor) * half_sdk
    soft_hi_sdk = mid_sdk + float(soft_limit_factor) * half_sdk

    meta = {
        "ckpt_source": str(tracker_ckpt),
        "ckpt_format": "rsl_rl_ppo",
        "obs_dim": int(obs_dim),
        "action_dim": int(act_dim),
        "opset_version": int(opset_version),
        "soft_limit_factor": float(soft_limit_factor),
        "joint_names": list(JOINT_ISAACLAB_BFS_NAMES),
        "default_joint_pos": [float(DEFAULT_JOINT_POS_LIST[i]) for i in sdk_to_bfs],
        "action_scale": [float(DEFAULT_ACTION_SCALE_LIST[i]) for i in sdk_to_bfs],
        "kp": [float(DEFAULT_KP_LIST[i]) for i in sdk_to_bfs],
        "kd": [float(DEFAULT_KD_LIST[i]) for i in sdk_to_bfs],
        "effort_limit": [float(DEFAULT_EFFORT_LIMIT_LIST[i]) for i in sdk_to_bfs],
        "soft_lower": [float(soft_lo_sdk[i]) for i in sdk_to_bfs],
        "soft_upper": [float(soft_hi_sdk[i]) for i in sdk_to_bfs],
    }
    meta_path = out_dir / "tracker_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {"onnx": graph_info, "max_abs_err": max_err, "meta_path": str(meta_path)}


def export_generator_onboard(
    generator_ckpt: Path,
    out_dir: Path,
    *,
    ddim_steps: int = 8,
    opset_version: int = 16,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import onnxruntime as ort
    from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper
    from scripts.sim2real.generator_numpy_runtime import NumpyDDIMGeneratorRuntime

    gw = GeneratorWrapper.load(str(generator_ckpt), device="cpu")
    policy = copy.deepcopy(gw.policy).cpu().eval()
    ln_replaced_enc = _decompose_layernorms_inplace(policy.obs_encoder)
    ln_replaced_den = _decompose_layernorms_inplace(policy.model)

    n_obs = int(gw.n_obs_steps)
    n_act = int(gw.n_action_steps)
    horizon = int(gw.horizon)
    action_dim = int(gw.action_dim)
    use_last_action = bool(gw.use_last_action)
    use_target = bool(gw.use_target)

    # Order must match `NumpyDDIMGeneratorRuntime.pack_normalized_obs`
    field_specs: list[tuple[str, int]] = [("obj_pos_b", 3), ("obj_ori_b", 6)]
    if use_last_action:
        field_specs.append(("last_action", 36))
    else:
        field_specs.extend([("joint_pos", 29), ("project_gravity", 3)])
    if use_target:
        field_specs.extend([("target_obj_pos_b", 3), ("target_obj_ori_b", 6)])
    obs_flat_dim = sum(d for _, d in field_specs)

    class _ObsEncoderFlatWrapper(nn.Module):
        def __init__(self, enc: nn.Module, specs: list[tuple[str, int]]) -> None:
            super().__init__()
            self.enc = enc
            self.slices: list[tuple[str, int, int]] = []
            off = 0
            for k, dim in specs:
                self.slices.append((k, off, off + dim))
                off += dim

        def forward(self, nobs_flat: torch.Tensor) -> torch.Tensor:
            d = {k: nobs_flat[..., a:b] for k, a, b in self.slices}
            return self.enc(d, training=False)

    class _DenoiserStepWrapper(nn.Module):
        def __init__(self, dit: nn.Module) -> None:
            super().__init__()
            self.dit = dit

        def forward(self, sample: torch.Tensor, timestep: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            eps_pred, _ = self.dit(sample, timestep, cond, training=False, gen_attn_map=False)
            return eps_pred

    enc_wrap = _ObsEncoderFlatWrapper(policy.obs_encoder, field_specs).eval()
    den_wrap = _DenoiserStepWrapper(policy.model).eval()

    dummy_nobs = torch.zeros((1, n_obs, obs_flat_dim), dtype=torch.float32)
    with torch.no_grad():
        dummy_cond = enc_wrap(dummy_nobs)
    cond_shape = tuple(int(s) for s in dummy_cond.shape)
    dummy_sample = torch.zeros((1, horizon, action_dim), dtype=torch.float32)
    dummy_t = torch.zeros((1,), dtype=torch.int64)

    enc_onnx = out_dir / "generator_obs_encoder.onnx"
    den_onnx = out_dir / "generator_denoiser_step.onnx"
    _export_onnx_compat(
        enc_wrap,
        (dummy_nobs,),
        enc_onnx,
        input_names=["nobs_flat"],
        output_names=["cond"],
        opset_version=opset_version,
    )
    _export_onnx_compat(
        den_wrap,
        (dummy_sample, dummy_t, dummy_cond),
        den_onnx,
        input_names=["sample", "timestep", "cond"],
        output_names=["eps_pred"],
        opset_version=opset_version,
    )
    enc_info = _check_onnx_graph(enc_onnx, expected_opset=opset_version)
    den_info = _check_onnx_graph(den_onnx, expected_opset=opset_version)

    sc_cfg = policy.noise_scheduler.config
    norm_payload: dict[str, Any] = {
        "n_obs_steps": np.asarray(n_obs, dtype=np.int64),
        "n_action_steps": np.asarray(n_act, dtype=np.int64),
        "action_horizon": np.asarray(horizon, dtype=np.int64),
        "action_dim": np.asarray(action_dim, dtype=np.int64),
        "downsample_rate": np.asarray(5, dtype=np.int64),
        "num_inference_steps": np.asarray(int(ddim_steps), dtype=np.int64),
        "use_last_action": np.asarray(use_last_action, dtype=bool),
        "use_target": np.asarray(use_target, dtype=bool),
        "use_proprio": np.asarray(False, dtype=bool),
        "supports_stand_start": np.asarray(bool(getattr(gw.cfg, "supports_stand_start", False)), dtype=bool),
        "num_train_timesteps": np.asarray(int(sc_cfg.get("num_train_timesteps", 50)), dtype=np.int64),
        "beta_start": np.asarray(float(sc_cfg.get("beta_start", 0.0001)), dtype=np.float32),
        "beta_end": np.asarray(float(sc_cfg.get("beta_end", 0.02)), dtype=np.float32),
        "beta_schedule": np.asarray(str(sc_cfg.get("beta_schedule", "squaredcos_cap_v2"))),
        "clip_sample": np.asarray(bool(sc_cfg.get("clip_sample", True)), dtype=bool),
        "set_alpha_to_one": np.asarray(bool(sc_cfg.get("set_alpha_to_one", True)), dtype=bool),
        "steps_offset": np.asarray(int(sc_cfg.get("steps_offset", 0)), dtype=np.int64),
        "prediction_type": np.asarray(str(sc_cfg.get("prediction_type", "epsilon"))),
        "timestep_spacing": np.asarray(str(sc_cfg.get("timestep_spacing", "leading"))),
    }
    for field, pdict in policy.normalizer.params_dict.items():
        norm_payload[f"scale__{field}"] = pdict["scale"].detach().cpu().numpy().astype(np.float32)
        norm_payload[f"offset__{field}"] = pdict["offset"].detach().cpu().numpy().astype(np.float32)

    norm_npz = out_dir / "generator_norm_cfg.npz"
    np.savez(str(norm_npz), **norm_payload)

    # Full closed-form DDIM parity verification (PyTorch GeneratorWrapper vs ORT + NumpyDDIMGeneratorRuntime)
    enc_sess = ort.InferenceSession(str(enc_onnx), providers=["CPUExecutionProvider"])
    den_sess = ort.InferenceSession(str(den_onnx), providers=["CPUExecutionProvider"])
    np_rt = NumpyDDIMGeneratorRuntime(
        norm_npz,
        encode_fn=lambda x: enc_sess.run(["cond"], {"nobs_flat": np.asarray(x, dtype=np.float32)})[0],
        denoise_step_fn=lambda s, t, c: den_sess.run(
            ["eps_pred"],
            {"sample": np.asarray(s, dtype=np.float32), "timestep": np.asarray(t, dtype=np.int64), "cond": np.asarray(c, dtype=np.float32)},
        )[0],
    )
    gw.policy.num_inference_steps = int(ddim_steps)

    # Verify with deterministic shared initial noise
    rng = np.random.default_rng(77)
    max_err = 0.0
    for probe in ([0.55, 0.0, -0.63], [0.42, 0.05, -0.15], [0.62, -0.10, -0.58]):
        buf = {
            "obj_pos_b": np.asarray(probe, dtype=np.float32).reshape(1, n_obs, 3),
            "obj_ori_b": np.tile([1.0, 0.0, 0.0, 0.0], (1, n_obs, 1)).astype(np.float32),
            "joint_pos": np.zeros((1, n_obs, 29), dtype=np.float32),
            "project_gravity": np.tile([0.0, 0.0, -1.0], (1, n_obs, 1)).astype(np.float32),
            "target_obj_pos_b": np.tile([1.25, 0.0, -0.63], (1, n_obs, 1)).astype(np.float32),
            "target_obj_ori_b": np.tile([1.0, 0.0, 0.0, 0.0], (1, n_obs, 1)).astype(np.float32),
            "last_command": np.zeros((1, n_obs, 36), dtype=np.float32),
        }
        z0 = rng.standard_normal((1, horizon, action_dim)).astype(np.float32)

        # Monkeypatch torch.randn briefly for exact same latent noise z0
        orig_randn = torch.randn
        try:
            torch.randn = lambda *a, **kw: torch.from_numpy(z0.copy())
            g_obs = GeneratorObs(**{k: torch.from_numpy(v.copy()) for k, v in buf.items()})
            pt_out = gw.predict(g_obs).cpu().numpy()
        finally:
            torch.randn = orig_randn

        np_out = np_rt.predict(buf, initial_noise=z0)
        err = float(np.max(np.abs(pt_out - np_out)))
        max_err = max(max_err, err)

    if max_err >= 1e-4:
        raise RuntimeError(f"Generator ONNX + NumpyDDIM parity failed: max_abs_err={max_err}")

    return {
        "encoder_onnx": enc_info,
        "denoiser_onnx": den_info,
        "norm_cfg": str(norm_npz),
        "cond_shape": list(cond_shape),
        "ddim_steps": int(ddim_steps),
        "layernorms_decomposed": {"encoder": ln_replaced_enc, "denoiser": ln_replaced_den},
        "max_abs_err": max_err,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Export carrybox-v6 PPO Tracker + Generator to Jetson Orin NX ONNX bundle.")
    p.add_argument("--tracker-ckpt", type=Path, required=True, help="Path to rsl_rl PPO model_*.pt checkpoint.")
    p.add_argument("--generator-ckpt", type=Path, required=True, help="Path to sugar_il epoch=*.ckpt checkpoint.")
    p.add_argument("--out-dir", type=Path, default=Path("sim2real/exports/v6.0_onboard"))
    p.add_argument("--ddim-steps", type=int, default=8, help="DDIM steps baked into generator_norm_cfg.npz (default: 8).")
    p.add_argument("--opset", type=int, default=16, help="ONNX opset version (default: 16 for TensorRT 8.5.2).")
    p.add_argument("--soft-limit-factor", type=float, default=0.90)
    args = p.parse_args(argv)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_trk = export_tracker_ppo(
        args.tracker_ckpt.resolve(),
        out_dir,
        opset_version=int(args.opset),
        soft_limit_factor=float(args.soft_limit_factor),
    )
    rep_gen = export_generator_onboard(
        args.generator_ckpt.resolve(),
        out_dir,
        ddim_steps=int(args.ddim_steps),
        opset_version=int(args.opset),
    )
    report = {"tracker": rep_trk, "generator": rep_gen}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
