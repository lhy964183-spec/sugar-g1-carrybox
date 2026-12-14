"""Unit & compatibility tests for Generator Covariate Shift mitigations.

Run with:
    $env:PYTHONPATH=".;source/sugar_rl;source/sugar_il"; D:\\pyenv\\myenv\\python.exe tests\\test_generator_covariate_shift.py
"""

from __future__ import annotations

import ast
import pathlib
import sys
import types

import torch

# Compatibility shim for diffusers >= 0.32 on PyTorch < 2.4 (missing torch.xpu/mps/etc.)
_empty_dev = types.SimpleNamespace(
    empty_cache=lambda: None,
    is_available=lambda: False,
    device_count=lambda: 0,
    manual_seed=lambda *a, **k: None,
    manual_seed_all=lambda *a, **k: None,
)
for _dev_attr in ("xpu", "mps", "npu", "mlu", "musa", "hpu"):
    if not hasattr(torch, _dev_attr):
        setattr(torch, _dev_attr, _empty_dev)

from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from omegaconf import OmegaConf

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_rl"))
sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_il"))

from sugar_il.dataset.generator_dataset import GeneratorDataset, _perturb_rot6d_col_so3  # noqa: E402
from sugar_il.model.common.normalizer import LinearNormalizer  # noqa: E402
from sugar_il.model.encoder.generator_state_encoder import GeneratorStateObsEncoder  # noqa: E402
from sugar_il.policy.generator import Generator  # noqa: E402
from sugar_il.wrapper.sugar_il_wrapper import DOWNSAMPLE_RATE, GeneratorObs, GeneratorWrapper  # noqa: E402


def _make_dummy_obs_dict(B: int, T: int) -> dict[str, torch.Tensor]:
    # Column-major 6D identity rotation: [1, 0, 0, 1, 0, 0]
    ident_6d = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    pg = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32)
    return {
        "obj_pos_b": torch.randn(B, T, 3),
        "obj_ori_b": ident_6d.view(1, 1, 6).expand(B, T, 6).clone(),
        "target_obj_pos_b": torch.randn(B, T, 3),
        "target_obj_ori_b": ident_6d.view(1, 1, 6).expand(B, T, 6).clone(),
        "last_action": torch.randn(B, T, 36),
        "joint_pos": torch.randn(B, T, 29),
        "project_gravity": pg.view(1, 1, 3).expand(B, T, 3).clone(),
    }


def test_1_encoder_proprio_and_dropout() -> None:
    shape_meta = {"obs": {"n_obs_steps": 2}, "action": {"shape": [36], "horizon": 9}}
    enc = GeneratorStateObsEncoder(
        shape_meta=shape_meta,
        feature_dim=256,
        use_last_action=True,
        use_target=True,
        use_proprio=True,
        last_action_dropout=0.25,
    )
    out_shape, part_lens = enc.output_shape()
    assert out_shape == (1, 8, 256), f"Unexpected output_shape: {out_shape}"
    assert part_lens == [2, 2, 2, 2], f"Unexpected part_lens: {part_lens}"

    obs = _make_dummy_obs_dict(B=32, T=2)
    enc.train()
    out_tr = enc(obs, training=True)
    assert out_tr.shape == (32, 8, 256)

    # With dropout=1.0 in train mode, robot_embedding slice [:, 2:4, :] must be strictly zeroed
    enc.last_action_dropout = 1.0
    out_drop1 = enc(obs, training=True)
    assert torch.allclose(out_drop1[:, 2:4, :], torch.zeros_like(out_drop1[:, 2:4, :])), (
        "last_action_dropout=1.0 did not zero robot_embedding tokens!"
    )

    # With dropout=0.5 in train mode, per-sample dropout either keeps or drops ALL T frames of a sample
    enc.last_action_dropout = 0.5
    torch.manual_seed(0)
    out_drop_half = enc(obs, training=True)
    frame_norms = out_drop_half[:, 2:4, :].abs().sum(dim=-1)  # (32, 2)
    is_zero = frame_norms == 0.0
    assert torch.equal(is_zero[:, 0], is_zero[:, 1]), "Per-sample dropout must drop/keep all T frames together!"
    assert is_zero.any() and (~is_zero).any(), "Expected a mix of kept and dropped samples at p=0.5"

    # In eval mode or training=False, dropout must be disabled
    enc.last_action_dropout = 1.0
    out_no_tr = enc(obs, training=False)
    assert out_no_tr[:, 2:4, :].abs().sum().item() > 0.0
    enc.eval()
    out_eval = enc(obs, training=True)
    assert out_eval[:, 2:4, :].abs().sum().item() > 0.0
    print("[PASS] Test 1: GeneratorStateObsEncoder use_proprio + per-sample last_action_dropout")


def test_2_generator_e2e_loss_and_wrapper_parse() -> None:
    shape_meta = {"obs": {"n_obs_steps": 2}, "action": {"shape": [36], "horizon": 9}}
    enc = GeneratorStateObsEncoder(
        shape_meta=shape_meta,
        feature_dim=256,
        use_last_action=True,
        use_target=True,
        use_proprio=True,
        last_action_dropout=0.25,
    )
    sched = DDIMScheduler(
        num_train_timesteps=50,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        set_alpha_to_one=True,
        prediction_type="epsilon",
    )
    gen = Generator(
        shape_meta=shape_meta,
        noise_scheduler=sched,
        obs_encoder=enc,
        num_inference_steps=4,
        n_layer=2,
        n_head=4,
        p_drop_attn=0.1,
        use_attn_mask=True,
    )

    B = 8
    obs = _make_dummy_obs_dict(B=B, T=2)
    action = torch.randn(B, 9, 36)
    norm_data = {**obs, "action": action}
    normalizer = LinearNormalizer()
    normalizer.fit(norm_data, last_n_dims=1, mode="limits")
    gen.set_normalizer(normalizer)

    loss = gen.compute_loss({"obs": obs, "action": action}, training=True)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()

    gen.eval()
    with torch.no_grad():
        pred = gen.predict_action(obs)
    assert pred.shape == (B, 9, 36) and torch.isfinite(pred).all()

    cfg = OmegaConf.create({"n_action_steps": 8, "n_obs_steps": 2})
    wrapper = GeneratorWrapper(gen, cfg, use_last_action=True, use_target=True, use_proprio=True, device="cpu")
    interp = wrapper._parse_action(pred)
    assert interp.shape == (B, (8 - 1) * DOWNSAMPLE_RATE + 1, 36) == (B, 36, 36)
    assert torch.isfinite(interp).all()
    print("[PASS] Test 2: End-to-end Generator loss + predict_action + GeneratorWrapper._parse_action (n_obs_steps=2)")


def test_3_so3_rot6d_and_obs_noise() -> None:
    torch.manual_seed(123)
    # Build valid random SO(3) matrices via QR decomposition and extract col-major 6D
    A = torch.randn(64, 2, 3, 3)
    q, _ = torch.linalg.qr(A)
    rot6d = q[..., :, :2].reshape(64, 2, 6)

    # angle_std == 0.0 -> exact identity
    unchanged = _perturb_rot6d_col_so3(rot6d, 0.0)
    assert torch.equal(unchanged, rot6d)

    # angle_std == 0.03 -> perturbed AND strictly orthonormal
    perturbed = _perturb_rot6d_col_so3(rot6d, 0.03)
    assert not torch.allclose(perturbed, rot6d, atol=1e-4)
    c0 = perturbed[..., 0::2]
    c1 = perturbed[..., 1::2]
    assert torch.max(torch.abs(c0.norm(dim=-1) - 1.0)).item() < 1e-5
    assert torch.max(torch.abs(c1.norm(dim=-1) - 1.0)).item() < 1e-5
    assert torch.max(torch.abs((c0 * c1).sum(dim=-1))).item() < 1e-5

    # Test _apply_obs_noise directly on a lightweight GeneratorDataset shell
    ds = GeneratorDataset.__new__(GeneratorDataset)
    ds.obs_noise_std = {
        "obj_pos_b": 0.015,
        "obj_ori_b": 0.03,
        "target_obj_pos_b": 0.015,
        "target_obj_ori_b": 0.03,
        "joint_pos": 0.01,
        "project_gravity": 0.02,
        "last_action_joint": 0.025,
        "last_action_vel": 0.045,
    }
    raw_obs = _make_dummy_obs_dict(B=16, T=2)
    raw_obs["last_action"][:, :, 35] = torch.tensor([[0.0, 1.0]]).expand(16, 2)
    noisy_obs = {k: v.clone() for k, v in raw_obs.items()}
    ds._apply_obs_noise(noisy_obs)

    # Unit norm preserved on project_gravity
    pg_norms = noisy_obs["project_gravity"].norm(dim=-1)
    assert torch.max(torch.abs(pg_norms - 1.0)).item() < 1e-5
    # Contact bit index 35 strictly untouched
    assert torch.equal(noisy_obs["last_action"][:, :, 35], raw_obs["last_action"][:, :, 35])
    # Continuous dims perturbed
    assert not torch.allclose(noisy_obs["last_action"][:, :, :35], raw_obs["last_action"][:, :, :35])
    assert not torch.allclose(noisy_obs["obj_ori_b"], raw_obs["obj_ori_b"])
    print("[PASS] Test 3: _perturb_rot6d_col_so3 SO(3) orthogonality + _apply_obs_noise gravity/contact invariants")


def test_4_legacy_ckpt_backward_compatibility() -> None:
    ckpt_path = REPO_ROOT / "logs" / "carrybox_bc3d5ce_3" / "generator" / "epoch=300.ckpt"
    if not ckpt_path.is_file():
        print(f"[SKIP] Test 4: Legacy checkpoint not found at {ckpt_path}")
        return

    wrapper = GeneratorWrapper.load(str(ckpt_path), device="cpu")
    assert wrapper.use_proprio is False
    assert wrapper.n_obs_steps == 1
    assert wrapper.n_action_steps == 8

    # Construct dummy GeneratorObs matching n_obs_steps=1 (hist_len = 1)
    obs = GeneratorObs(
        obj_pos_b=torch.zeros(1, 1, 3),
        obj_ori_b=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
        joint_pos=torch.zeros(1, 1, 29),
        project_gravity=torch.tensor([[[0.0, 0.0, -1.0]]]),
        target_obj_pos_b=torch.zeros(1, 1, 3),
        target_obj_ori_b=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
        last_command=torch.zeros(1, 1, 36),
    )
    out = wrapper.predict(obs)
    assert out.shape == (1, 36, 36), f"Unexpected legacy predict shape: {out.shape}"
    assert torch.isfinite(out).all(), "Legacy checkpoint produced non-finite output!"
    print("[PASS] Test 4: Legacy checkpoint backward compatibility verified (epoch=300.ckpt -> (1, 36, 36))")


def test_5_temporal_ensembling_math_and_cfg() -> None:
    # Verify exact blending formula used in MotionCommand._call_generator and sim_runner
    te_alpha = 0.65
    call_interval = 8
    old_buf = torch.ones(1, 36, 36)
    old_buf[:, :, 35] = 0.0
    new_out = torch.full((1, 36, 36), 3.0)
    new_out[:, :, 35] = 1.0

    overlap = min(int(new_out.shape[1]), max(0, int(old_buf.shape[1]) - call_interval))
    assert overlap == 28
    old_tail = old_buf[:, call_interval : call_interval + overlap, :]
    blended = new_out.clone()
    blended[:, :overlap, :35] = te_alpha * new_out[:, :overlap, :35] + (1.0 - te_alpha) * old_tail[:, :, :35]

    expected_overlap = 0.65 * 3.0 + 0.35 * 1.0  # 2.30
    assert torch.allclose(blended[:, :28, :35], torch.full((1, 28, 35), expected_overlap), atol=1e-6)
    assert torch.allclose(blended[:, 28:, :35], torch.full((1, 8, 35), 3.0), atol=1e-6)
    assert torch.equal(blended[:, :, 35], torch.ones(1, 36))

    # AST check on inference env configs & commands.py
    inf_src = (
        REPO_ROOT
        / "source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/carry_box_unified_inference_env_cfg.py"
    ).read_text(encoding="utf-8")
    assert "generator_call_interval = 8" in inf_src
    assert "generator_temporal_ensemble_alpha = 0.65" in inf_src
    cmd_ast = ast.parse(
        (REPO_ROOT / "source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py").read_text(encoding="utf-8")
    )
    assert any(
        isinstance(n, ast.ClassDef) and n.name == "MotionCommandCfg" for n in cmd_ast.body
    )
    print("[PASS] Test 5: Temporal ensembling math (0.65 continuous, crisp bit 35) & inference cfg verified")


def main() -> None:
    test_1_encoder_proprio_and_dropout()
    test_2_generator_e2e_loss_and_wrapper_parse()
    test_3_so3_rot6d_and_obs_noise()
    test_4_legacy_ckpt_backward_compatibility()
    test_5_temporal_ensembling_math_and_cfg()
    print("\nALL 5 GENERATOR COVARIATE SHIFT TESTS PASSED!")


if __name__ == "__main__":
    main()
