"""Integration & bridge test suite for PartyMimic (Refiner & Tracker) in SUGAR CarryBoxUnified.

Run with:
    PYTHONPATH=.;source/sugar_rl D:/pyenv/myenv/python.exe tests/test_partymimic_refiner_tracker.py
"""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import tempfile
import types

import torch
import torch.nn as nn

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_rl"))
sys.path.insert(0, str(REPO_ROOT))

from sugar_rl.supermimic import (  # noqa: E402
    CONTACT_DIM,
    FastTreeKinematics,
    JointWorldModel,
    PRIVILEGED_OBS_DIM,
    SugarHOITask,
    SuperMimicTrainCfg,
    SuperMimicTrainer,
    TRACKER_OBS_DIM,
    XI_DIM,
    load_supermimic_policy,
    resolve_task_profile,
)
from sugar_rl.dynamimic.bundle import resolve_model_input  # noqa: E402
from sugar_rl.mujoco_verify.sim_runner import (  # noqa: E402
    MuJoCoVerifyConfig,
    _load_rsl_rl_policy,
    run_mujoco_verification,
)
from sugar_rl.supermimic.env_bridge import MotionReferenceAdapter  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _MockMotionData:
    """Synthetic reference motion tensor container matching SUGAR's `MotionLoader`."""

    def __init__(self, fk: FastTreeKinematics, num_motion: int = 4, T: int = 80, device: torch.device = DEVICE):
        self.num_motion = num_motion
        self.time_step_total_permotion = torch.full((num_motion,), T, dtype=torch.long, device=device)

        t_grid = torch.linspace(0.0, 1.5, T, device=device).view(1, T, 1)
        q_base = fk.default_joint_pos.view(1, 1, 29).expand(num_motion, T, 29)
        self.joint_pos = q_base + 0.1 * torch.sin(2.0 * math.pi * t_grid)
        self.joint_vel = 0.2 * math.pi * torch.cos(2.0 * math.pi * t_grid).expand(num_motion, T, 29)

        root_p = torch.zeros(num_motion, T, 3, device=device)
        root_p[..., 0] = 0.2 * t_grid.squeeze(-1)
        root_p[..., 2] = 0.76
        root_q = torch.zeros(num_motion, T, 4, device=device)
        root_q[..., 0] = 1.0
        root_v = torch.zeros(num_motion, T, 3, device=device)
        root_v[..., 0] = 0.13
        root_w = torch.zeros(num_motion, T, 3, device=device)

        fk_res = fk(
            root_p.reshape(-1, 3),
            root_q.reshape(-1, 4),
            self.joint_pos.reshape(-1, 29),
            root_v.reshape(-1, 3),
            root_w.reshape(-1, 3),
            self.joint_vel.reshape(-1, 29),
        )
        self.body_pos_w = fk_res.tracked_pos_w.reshape(num_motion, T, 14, 3)
        self.body_quat_w = fk_res.tracked_quat_w.reshape(num_motion, T, 14, 4)
        self.body_lin_vel_w = fk_res.tracked_lin_vel_w.reshape(num_motion, T, 14, 3)
        self.body_ang_vel_w = fk_res.tracked_ang_vel_w.reshape(num_motion, T, 14, 3)

        self.obj_pos = fk_res.anchor_pos_w.reshape(num_motion, T, 3).clone()
        self.obj_pos[..., 0] += 0.30
        self.obj_quat = root_q.clone()
        self.obj_lin_vel = root_v.clone()
        self.obj_ang_vel = root_w.clone()
        self.contact_label = torch.ones(num_motion, T, dtype=torch.bool, device=device)


class _SyntheticUnifiedBridge:
    """Lightweight GPU bridge simulating `Sugar-G129dof-CarryBoxUnified-{Refiner,Tracker}`."""

    def __init__(self, stage: str, num_envs: int = 16, device: torch.device = DEVICE):
        self.device = device
        self.num_envs = num_envs
        self.fk = FastTreeKinematics(device=device)
        task_id = (
            "Sugar-G129dof-CarryBoxUnified-Refiner"
            if stage == "refiner"
            else "Sugar-G129dof-CarryBoxUnified-Tracker"
        )
        self.task = SugarHOITask(self.fk, task_id, stage=stage)
        self.mock_m = _MockMotionData(self.fk, device=device)
        self.motion_ref = MotionReferenceAdapter(self.mock_m)
        self.teacher_motion_ref = self.motion_ref
        self.stage = stage

        self.m_ids = torch.arange(num_envs, device=device) % self.mock_m.num_motion
        self.t_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.last_act = torch.zeros(num_envs, 29, device=device)

        ref0 = self.motion_ref.get_frame(self.m_ids, self.t_steps)
        self.state = SugarHOITask.pack_state(
            ref0.body_pos_w[:, 0],
            ref0.body_quat_w[:, 0],
            ref0.joint_pos,
            ref0.body_lin_vel_w[:, 0],
            ref0.body_ang_vel_w[:, 0],
            ref0.joint_vel,
            ref0.obj_pos_w,
            ref0.obj_quat_w,
            ref0.obj_lin_vel_w,
            ref0.obj_ang_vel_w,
        )
        self.hist = self.task.init_tracker_history_from_states(
            self.state.unsqueeze(1).expand(-1, 5, -1),
            self.last_act.unsqueeze(1).expand(-1, 5, -1),
        )
        self._pre_reset_state = self.state.clone()
        self._pre_reset_contacts = self.get_ground_truth_contacts()
        self._last_terminated = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.current_obs_dict = self._make_obs()

    def _make_obs(self) -> dict[str, torch.Tensor]:
        fut = self.motion_ref.get_future_window(self.m_ids, self.t_steps)
        priv = self.task.build_privileged_obs(self.state, self.last_act, fut)
        if self.stage == "refiner":
            return {"policy": priv, "critic": priv}
        cmd = self.motion_ref.get_frame(self.m_ids, self.t_steps).tracker_command_36()
        trk = self.task.build_tracker_obs(self.state, cmd, self.hist)
        return {"policy": trk, "critic": priv, "teacher": priv}

    def extract_xi(self) -> torch.Tensor:
        xi = torch.zeros(self.num_envs, XI_DIM, device=self.device)
        xi[:, :5] = 1.0
        return xi

    def get_joint_state(self) -> torch.Tensor:
        return self.state.clone()

    def get_motion_cursor(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.m_ids.clone(), self.t_steps.clone()

    def get_last_action(self) -> torch.Tensor:
        return self.last_act.clone()

    def get_ground_truth_contacts(self) -> torch.Tensor:
        c = torch.zeros(self.num_envs, CONTACT_DIM, device=self.device)
        c[:, 0] = 1.0
        c[:, 2:4] = 1.0
        return c

    def get_feet_air_time(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 2, device=self.device)

    def get_pre_reset_state(self) -> torch.Tensor:
        return self._pre_reset_state.clone()

    def get_pre_reset_contacts(self) -> torch.Tensor:
        return self._pre_reset_contacts.clone()

    def get_last_terminated(self) -> torch.Tensor:
        return self._last_terminated.clone()

    def step(self, raw_action: torch.Tensor):
        q_sp = self.task.raw_action_to_setpoint(raw_action)
        rp, rq, q, rv, rw, qd, op, oq, ov, ow = SugarHOITask.unpack_state(self.state)
        qd_next = 0.8 * qd + 5.0 * (q_sp - q) * 0.02
        q_next = q + qd_next * 0.02
        rp_next = rp + rv * 0.02
        op_next = op + ov * 0.02 + 0.002 * raw_action[:, :3]

        s_next = SugarHOITask.pack_state(rp_next, rq, q_next, rv, rw, qd_next, op_next, oq, ov, ow)
        ref_cur = self.motion_ref.get_frame(self.m_ids, self.t_steps)
        rew, p_term, _ = self.task.compute_reward_and_termination(
            self.state, s_next, raw_action, self.last_act, ref_cur=ref_cur
        )

        self._pre_reset_state = s_next.clone()
        self._pre_reset_contacts = self.get_ground_truth_contacts()

        self.t_steps = self.t_steps + 1
        terminated = p_term > 0.95
        timeouts = (self.t_steps >= 60) & (~terminated)
        dones = timeouts | terminated
        pushed = self.t_steps == 25
        self._last_terminated = terminated.clone()

        if dones.any():
            self.t_steps[dones] = 0
            r_init = self.motion_ref.get_frame(self.m_ids[dones], self.t_steps[dones])
            s_next[dones] = SugarHOITask.pack_state(
                r_init.body_pos_w[:, 0],
                r_init.body_quat_w[:, 0],
                r_init.joint_pos,
                r_init.body_lin_vel_w[:, 0],
                r_init.body_ang_vel_w[:, 0],
                r_init.joint_vel,
                r_init.obj_pos_w,
                r_init.obj_quat_w,
                r_init.obj_lin_vel_w,
                r_init.obj_ang_vel_w,
            )

        self.state = s_next
        self.last_act = raw_action.clone()
        self.hist = self.task.advance_tracker_history(self.hist, self.state, self.last_act)
        self.current_obs_dict = self._make_obs()
        return self.current_obs_dict, rew, dones, timeouts, pushed, {"time_outs": timeouts}


def _ensure_rsl_rl_stub() -> None:
    """Install minimal `rsl_rl` stub only when IsaacLab/rsl_rl is not installed locally."""
    try:
        import rsl_rl  # noqa: F401
        return
    except ImportError:
        pass

    class _StubMLP(nn.Sequential):
        def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int], activation: str = "elu"):
            layers: list[nn.Module] = []
            d = int(input_dim)
            for h in hidden_dims:
                layers.append(nn.Linear(d, int(h)))
                layers.append(nn.ELU() if activation == "elu" else nn.ReLU())
                d = int(h)
            layers.append(nn.Linear(d, int(output_dim)))
            super().__init__(*layers)

    mod_root = types.ModuleType("rsl_rl")
    mod_alg = types.ModuleType("rsl_rl.algorithms")
    mod_alg.PPO = type("PPO", (), {})
    mod_mod = types.ModuleType("rsl_rl.modules")
    mod_mod.ActorCritic = type("ActorCritic", (), {})
    mod_net = types.ModuleType("rsl_rl.networks")
    mod_mlp = types.ModuleType("rsl_rl.networks.mlp")
    mod_mlp.MLP = _StubMLP
    sys.modules["rsl_rl"] = mod_root
    sys.modules["rsl_rl.algorithms"] = mod_alg
    sys.modules["rsl_rl.modules"] = mod_mod
    sys.modules["rsl_rl.networks"] = mod_net
    sys.modules["rsl_rl.networks.mlp"] = mod_mlp


def _make_synthetic_rsl_ckpt(path: pathlib.Path, obs_dim: int, hidden: tuple[int, ...] = (64, 64)) -> pathlib.Path:
    layers: list[nn.Module] = []
    d = obs_dim
    for h in hidden:
        layers.append(nn.Linear(d, h))
        layers.append(nn.ELU())
        d = h
    layers.append(nn.Linear(d, 29))
    mlp = nn.Sequential(*layers)
    sd = {f"actor.{k}": v for k, v in mlp.state_dict().items()}
    sd["std"] = torch.full((29,), 0.25)
    torch.save({"model_state_dict": sd}, str(path))
    return path


def test_1_partymimic_unified_refiner_and_tracker_resume(tmp_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    torch.manual_seed(11)

    # 1. Verify CarryBoxUnified profile, anti-jitter elbow/shoulder weights, & v6 defaults
    prof_u = resolve_task_profile("Sugar-G129dof-CarryBoxUnified-Refiner")
    assert abs(prof_u.box_level_weight - 0.35) < 1e-6 and abs(prof_u.box_clearance_weight - 0.25) < 1e-6
    prof_c = resolve_task_profile("Sugar-G129dof-CarryBox-Refiner")
    assert prof_c.box_level_weight == 0.0 and prof_c.box_clearance_weight == 0.0

    def_cfg = SuperMimicTrainCfg()
    assert def_cfg.freeze_wm_norm_iters == 450
    assert abs(def_cfg.arm_explore_std_init - 0.25) < 1e-6
    assert def_cfg.bc_warmup_iters == 400 and def_cfg.bc_anneal_iters == 1100

    # Verify BaseRewardsCfg anti-jitter weights in source without requiring IsaacLab runtime
    import re as _re

    for rel_cfg in (
        "source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_refiner/base_refiner_env_cfg.py",
        "source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/base_tracker_env_cfg.py",
    ):
        txt = (REPO_ROOT / rel_cfg).read_text(encoding="utf-8")
        assert _re.search(r"joint_acc\s*=\s*RewTerm\(func=mdp\.joint_acc_l2,\s*weight=-1\.0e-6\)", txt), rel_cfg
        assert _re.search(r"action_rate_l2\s*=\s*RewTerm\(func=mdp\.action_rate_l2,\s*weight=-0\.18\)", txt), rel_cfg
        assert _re.search(r"motion_joint_pos\s*=.*?weight=0\.20", txt, _re.S), rel_cfg
        assert _re.search(r"motion_global_anchor_pos\s*=.*?weight=0\.45", txt, _re.S), rel_cfg
        assert _re.search(r"motion_body_pos\s*=.*?weight=0\.45", txt, _re.S), rel_cfg

    ref_bridge = _SyntheticUnifiedBridge(stage="refiner", num_envs=16, device=DEVICE)
    rate_w = ref_bridge.task._extra_rate_weights.squeeze(0)
    tau_w = ref_bridge.task._extra_torque_weights.squeeze(0)
    for idx, jn in enumerate(ref_bridge.task.fk.env_joint_names):
        if "ankle_roll" in jn:
            assert abs(float(rate_w[idx]) - 1.2) < 1e-6
            assert abs(float(tau_w[idx]) - 3.0) < 1e-6
        elif "wrist_pitch" in jn or "wrist_yaw" in jn:
            assert abs(float(rate_w[idx]) - 1.5) < 1e-6
            assert abs(float(tau_w[idx]) - 3.0) < 1e-6
        elif "elbow" in jn:
            assert abs(float(rate_w[idx]) - 0.9) < 1e-6
            assert abs(float(tau_w[idx])) < 1e-6
        elif "shoulder_" in jn:
            assert abs(float(rate_w[idx]) - 0.4) < 1e-6
            assert abs(float(tau_w[idx])) < 1e-6

    s_req = ref_bridge.state.clone().detach().requires_grad_(True)
    ref_cur = ref_bridge.motion_ref.get_frame(ref_bridge.m_ids, ref_bridge.t_steps)
    rew_u, _, _ = ref_bridge.task.compute_reward_and_termination(
        ref_bridge.state, s_req, ref_bridge.last_act, ref_bridge.last_act, ref_cur=ref_cur
    )
    rew_u.sum().backward()
    assert s_req.grad is not None and torch.isfinite(s_req.grad).all() and s_req.grad[:, 71:78].abs().sum().item() > 0

    # 2. Train Stage 1 PartyMimic Refiner (EncDecSuperMimicPolicy, 890-D) + WM freeze + auto_resume
    cfg_pm = SuperMimicTrainCfg(
        steps_per_env=8,
        replay_capacity=32,
        wm_hidden_dims=(128, 128),
        policy_arch="enc_dec",
        actor_latent_dim=16,
        actor_hidden_dims=(128, 64),
        policy_hidden_dims=(128, 64),
        wm_seq_len=6,
        wm_updates_per_iter=2,
        wm_batch_size=32,
        wm_warmup_iters=1,
        freeze_wm_norm_iters=2,
        imagination_horizon=8,
        policy_updates_per_iter=2,
        policy_batch_size=16,
        save_interval=2,
        enable_tensorboard=False,
        compile_models=True,
        compile_backend="aot_eager",
    )
    ref_dir = tmp_dir / "pm_refiner"
    t_ref = SuperMimicTrainer(ref_bridge, log_dir=ref_dir, cfg=cfg_pm)
    assert t_ref.stage == "refiner"
    assert not t_ref.world_model.normalizers_frozen
    ckpt_ref_2 = t_ref.learn(max_iterations=3)
    assert ckpt_ref_2.is_file()
    assert t_ref.world_model.normalizers_frozen  # triggered when iter >= freeze_wm_norm_iters (2)

    # Resume with fused_adamw + compile fallback
    t_ref_res = SuperMimicTrainer(ref_bridge, log_dir=ref_dir, cfg=cfg_pm)
    resumed_path = t_ref_res.auto_resume()
    assert resumed_path is not None and t_ref_res.current_iter == 3
    ckpt_ref = t_ref_res.learn(max_iterations=4)
    assert ckpt_ref.is_file()

    # 3. Train Stage 2 PartyMimic Tracker (510-D) & verify 2000-iter (400/1100) BC + WM freeze schedule
    trk_bridge = _SyntheticUnifiedBridge(stage="tracker", num_envs=16, device=DEVICE)
    trk_dir = tmp_dir / "pm_tracker"
    cfg_trk_sched = SuperMimicTrainCfg(
        steps_per_env=8,
        replay_capacity=32,
        wm_hidden_dims=(128, 128),
        policy_arch="enc_dec",
        actor_latent_dim=16,
        actor_hidden_dims=(128, 64),
        policy_hidden_dims=(128, 64),
        wm_seq_len=6,
        wm_updates_per_iter=2,
        wm_batch_size=32,
        wm_warmup_iters=1,
        freeze_wm_norm_iters=1100,
        bc_warmup_iters=400,
        bc_anneal_iters=1100,
        imagination_horizon=8,
        policy_updates_per_iter=2,
        policy_batch_size=16,
        save_interval=2,
        enable_tensorboard=False,
    )
    t_trk = SuperMimicTrainer(trk_bridge, log_dir=trk_dir, cfg=cfg_trk_sched, teacher_ckpt=ckpt_ref)
    assert t_trk.stage == "tracker" and t_trk.teacher_policy is not None and t_trk.wm_warm_started_from_teacher
    assert abs(t_trk.current_bc_coef(0) - 1.0) < 1e-6
    assert abs(t_trk.current_bc_coef(400) - 1.0) < 1e-6
    assert abs(t_trk.current_bc_coef(750) - 0.5) < 1e-6
    assert abs(t_trk.current_bc_coef(1100) - 0.0) < 1e-6
    assert abs(t_trk.current_bc_coef(1999) - 0.0) < 1e-6
    ckpt_trk = t_trk.learn(max_iterations=3)
    assert ckpt_trk.is_file()

    print(f"[PASS] Test 1: PartyMimic v6 Refiner (890-D) + anti-jitter + Tracker (510-D, 400/1100 BC) on {DEVICE}")
    return ckpt_ref, ckpt_trk


def test_2_cross_format_teacher_distillation(tmp_dir: pathlib.Path, pm_ref_ckpt: pathlib.Path) -> None:
    _ensure_rsl_rl_stub()
    from sugar_rl.utils.rsl_rl_bcppo import build_teacher

    real_ppo_ckpt = REPO_ROOT / "logs" / "ppo" / "8679315" / "stage1_refiner" / "model_7000.pt"
    rsl_ref_ckpt = (
        real_ppo_ckpt
        if real_ppo_ckpt.is_file()
        else _make_synthetic_rsl_ckpt(tmp_dir / "synthetic_rsl_ref.pt", PRIVILEGED_OBS_DIM)
    )

    # 1. BCPPO.build_teacher loads BOTH RSL-RL Refiner AND PartyMimic Refiner
    obs_priv = torch.randn(4, PRIVILEGED_OBS_DIM, device=DEVICE)
    for label, ckpt_p in (("RSL-RL", rsl_ref_ckpt), ("PartyMimic", pm_ref_ckpt)):
        payload = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        teacher_mod, teacher_std = build_teacher(payload, DEVICE)
        out = teacher_mod(obs_priv)
        assert out.shape == (4, 29) and torch.isfinite(out).all(), f"{label} teacher output invalid"
        assert teacher_std.shape == (29,) and (teacher_std > 0).all()
        assert all(not p.requires_grad for p in teacher_mod.parameters())

    # 2. SuperMimicTrainer Tracker can also distill from RSL-RL Refiner
    trk_bridge = _SyntheticUnifiedBridge(stage="tracker", num_envs=8, device=DEVICE)
    cfg_sm = SuperMimicTrainCfg(
        steps_per_env=6,
        replay_capacity=24,
        wm_hidden_dims=(64, 64),
        actor_hidden_dims=(64, 64),
        policy_hidden_dims=(64, 64),
        wm_seq_len=4,
        wm_updates_per_iter=1,
        wm_batch_size=16,
        wm_warmup_iters=1,
        imagination_horizon=4,
        policy_updates_per_iter=1,
        policy_batch_size=8,
        enable_tensorboard=False,
    )
    t_cross = SuperMimicTrainer(trk_bridge, log_dir=tmp_dir / "pm_trk_from_rsl", cfg=cfg_sm, teacher_ckpt=rsl_ref_ckpt)
    assert t_cross.teacher_policy is not None and not t_cross.wm_warm_started_from_teacher
    act_teacher = t_cross.teacher_policy.act_inference(obs_priv)
    assert act_teacher.shape == (4, 29) and torch.isfinite(act_teacher).all()

    print("[PASS] Test 2: Cross-format distillation verified (BCPPO <- PartyMimic/RSL-RL & PartyMimic <- RSL-RL)")


def test_3_mujoco_verify_policy_loader(tmp_dir: pathlib.Path, pm_ref_ckpt: pathlib.Path, pm_trk_ckpt: pathlib.Path) -> None:
    real_ppo_ckpt = REPO_ROOT / "logs" / "ppo" / "8679315" / "stage1_refiner" / "model_7000.pt"
    rsl_ref_ckpt = (
        real_ppo_ckpt
        if real_ppo_ckpt.is_file()
        else _make_synthetic_rsl_ckpt(tmp_dir / "synthetic_rsl_ref_v3.pt", PRIVILEGED_OBS_DIM)
    )
    rsl_trk_ckpt = _make_synthetic_rsl_ckpt(tmp_dir / "synthetic_rsl_trk.pt", TRACKER_OBS_DIM)
    obs_890 = torch.randn(1, PRIVILEGED_OBS_DIM)
    obs_510 = torch.randn(1, TRACKER_OBS_DIM)

    for ckpt_p, exp_dim, obs in (
        (rsl_ref_ckpt, PRIVILEGED_OBS_DIM, obs_890),
        (pm_ref_ckpt, PRIVILEGED_OBS_DIM, obs_890),
        (rsl_trk_ckpt, TRACKER_OBS_DIM, obs_510),
        (pm_trk_ckpt, TRACKER_OBS_DIM, obs_510),
    ):
        pol = _load_rsl_rl_policy(ckpt_p, exp_dim)
        act = pol.act_mean(obs)
        assert act.shape == (1, 29) and torch.isfinite(act).all(), f"Bad MuJoCo act_mean for {ckpt_p}"

    # Offline 200 Hz MuJoCo smoke verification on CarryBoxUnified_v6 with EncDec EMA checkpoints
    v6_test_dir = REPO_ROOT / "data" / "CarryBoxUnified_v6" / "test"
    if v6_test_dir.is_dir():
        for ckpt_p, stg in ((pm_ref_ckpt, "refiner"), (pm_trk_ckpt, "tracker")):
            res = resolve_model_input(ckpt_p, strict_integrity=False)
            assert res.kind == stg, f"Expected kind={stg} for {ckpt_p}, got {res.kind}"
            res.reference_dir = v6_test_dir
            bs_cand = v6_test_dir.parent / "box_spec.json"
            if bs_cand.is_file():
                res.box_spec_path = bs_cand
            rep = run_mujoco_verification(
                res,
                MuJoCoVerifyConfig(
                    stage=stg,
                    headless=True,
                    max_steps=20,
                    clip_name="data_184",
                ),
            )
            assert rep["control_steps"] == 20 and math.isfinite(rep["tracking"]["mean_obj_pos_err_m"])

    print("[PASS] Test 3: Offline MuJoCo `_load_rsl_rl_policy` & v6 closed-loop smoke (Refiner 890-D & Tracker 510-D)")


def test_4_pipeline_dry_run(tmp_dir: pathlib.Path) -> None:
    py = sys.executable
    script = str(REPO_ROOT / "scripts" / "sugar_rl" / "run_sugar_baseline_pipeline.py")

    def _run_dry(name: str, extra: list[str]) -> dict:
        wdir = tmp_dir / name
        cmd = [
            py,
            script,
            "--dataset-dir",
            "data/CarryBoxUnified_v6",
            "--work-dir",
            str(wdir),
            "--dry-run",
            *extra,
        ]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
        assert res.returncode == 0
        return json.loads((wdir / "baseline_metrics.json").read_text(encoding="utf-8"))

    def _cmd_str(cmd_list: list[str]) -> str:
        return " ".join(cmd_list).replace("\\", "/")

    # 1. Default on carrybox-v6-partymimic: both PartyMimic (1000 Refiner, 2000 Tracker, 400/1100 BC)
    m_pm_default = _run_dry("pm_default_2gpu", ["--num-gpus", "2"])
    assert m_pm_default["algo"] == {"refiner": "partymimic", "tracker": "partymimic"}
    assert m_pm_default["schedules"] == {
        "refiner_iters": 1000,
        "tracker_iters": 2000,
        "bc_warmup_iters": 400,
        "bc_anneal_iters": 1100,
    }
    ref_cmd_str = _cmd_str(m_pm_default["stages"]["refiner"]["command"])
    trk_cmd_str = _cmd_str(m_pm_default["stages"]["tracker"]["command"])
    assert "scripts/supermimic/train.py" in ref_cmd_str and "--max_iterations 1000" in ref_cmd_str and "--pipeline" in ref_cmd_str
    assert (
        "scripts/supermimic/train.py" in trk_cmd_str
        and "--max_iterations 2000" in trk_cmd_str
        and "--bc_warmup_iters 400" in trk_cmd_str
        and "--bc_anneal_iters 1100" in trk_cmd_str
        and "--pipeline" in trk_cmd_str
    )
    assert "scripts/supermimic/play.py" in _cmd_str(m_pm_default["stages"]["refiner_rollout"]["commands"][0])
    assert "--num_envs 1000" in _cmd_str(m_pm_default["stages"]["refiner_rollout"]["commands"][0])
    assert "scripts/supermimic/play.py" in _cmd_str(m_pm_default["stages"]["tracker_rollout"]["commands"][0])
    assert "--num_envs 1000" in _cmd_str(m_pm_default["stages"]["tracker_rollout"]["commands"][0])
    assert "num_epochs=1000" in _cmd_str(m_pm_default["stages"]["generator"]["command"])

    # 2. Explicit PPO fallback
    m_ppo = _run_dry("ppo_explicit", ["--rl-algo", "ppo"])
    assert m_ppo["algo"] == {"refiner": "ppo", "tracker": "ppo"}
    assert "scripts/sugar_rl/train.py" in _cmd_str(m_ppo["stages"]["refiner"]["command"])
    assert "scripts/sugar_rl/train.py" in _cmd_str(m_ppo["stages"]["tracker"]["command"])
    assert m_ppo["stages"]["tracker_rollout"]["perturbed_rollout_passes"] == 0
    assert len(m_ppo["stages"]["tracker_rollout"]["commands"]) == 2

    # 3. Optional perturbed tracker rollout pass
    m_pert = _run_dry("pm_perturbed_1", ["--perturbed-rollout-passes", "1"])
    assert m_pert["stages"]["tracker_rollout"]["perturbed_rollout_passes"] == 1
    pert_cmds = m_pert["stages"]["tracker_rollout"]["commands"]
    assert len(pert_cmds) == 3
    assert "Sugar-G129dof-CarryBoxUnified-Tracker-Rollout-Perturbed" in _cmd_str(pert_cmds[1])
    assert "--extra_data_dir" in _cmd_str(pert_cmds[2])

    # 4. Mixed mode: PartyMimic Refiner + PPO Tracker
    m_mix = _run_dry("mixed_pm_refiner_ppo_tracker", ["--refiner-algo", "partymimic", "--tracker-algo", "ppo", "--num-gpus", "2"])
    assert m_mix["algo"] == {"refiner": "partymimic", "tracker": "ppo"}
    assert "scripts/supermimic/train.py" in _cmd_str(m_mix["stages"]["refiner"]["command"])
    assert "scripts/sugar_rl/train.py" in _cmd_str(m_mix["stages"]["tracker"]["command"])
    assert "scripts/sugar_rl/play.py" in _cmd_str(m_mix["stages"]["tracker_rollout"]["commands"][0])

    print("[PASS] Test 4: `run_sugar_baseline_pipeline.py --dry-run` (default partymimic / ppo / mixed) verified")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        pm_ref, pm_trk = test_1_partymimic_unified_refiner_and_tracker_resume(tmp)
        test_2_cross_format_teacher_distillation(tmp, pm_ref)
        test_3_mujoco_verify_policy_loader(tmp, pm_ref, pm_trk)
        test_4_pipeline_dry_run(tmp)
    print("\nALL 4 PARTYMIMIC REFINER+TRACKER INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    main()
