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
from sugar_rl.supermimic.env_bridge import MotionReferenceAdapter  # noqa: E402
from sugar_rl.mujoco_verify.sim_runner import _load_rsl_rl_policy  # noqa: E402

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


def test_1_partymimic_unified_refiner_and_tracker_resume(tmp_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    torch.manual_seed(11)

    # 1. Verify CarryBoxUnified profile adds box_level_weight=0.35 & box_clearance_weight=0.25 with valid gradients
    prof_u = resolve_task_profile("Sugar-G129dof-CarryBoxUnified-Refiner")
    assert abs(prof_u.box_level_weight - 0.35) < 1e-6 and abs(prof_u.box_clearance_weight - 0.25) < 1e-6
    prof_c = resolve_task_profile("Sugar-G129dof-CarryBox-Refiner")
    assert prof_c.box_level_weight == 0.0 and prof_c.box_clearance_weight == 0.0

    ref_bridge = _SyntheticUnifiedBridge(stage="refiner", num_envs=16, device=DEVICE)
    s_req = ref_bridge.state.clone().detach().requires_grad_(True)
    ref_cur = ref_bridge.motion_ref.get_frame(ref_bridge.m_ids, ref_bridge.t_steps)
    rew_u, _, _ = ref_bridge.task.compute_reward_and_termination(
        ref_bridge.state, s_req, ref_bridge.last_act, ref_bridge.last_act, ref_cur=ref_cur
    )
    rew_u.sum().backward()
    assert s_req.grad is not None and torch.isfinite(s_req.grad).all() and s_req.grad[:, 71:78].abs().sum().item() > 0

    # 2. Train Stage 1 PartyMimic Refiner (EncDecSuperMimicPolicy, 890-D) + auto_resume (tests compile fallback + fused AdamW resume)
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
    ckpt_ref_2 = t_ref.learn(max_iterations=3)
    assert ckpt_ref_2.is_file()

    # Resume with fused_adamw + compile fallback
    t_ref_res = SuperMimicTrainer(ref_bridge, log_dir=ref_dir, cfg=cfg_pm)
    resumed_path = t_ref_res.auto_resume()
    assert resumed_path is not None and t_ref_res.current_iter == 3
    ckpt_ref = t_ref_res.learn(max_iterations=4)
    assert ckpt_ref.is_file()

    # 3. Train Stage 2 PartyMimic Tracker (510-D) distilling from Stage 1 PartyMimic Refiner + WM warm-start
    trk_bridge = _SyntheticUnifiedBridge(stage="tracker", num_envs=16, device=DEVICE)
    trk_dir = tmp_dir / "pm_tracker"
    t_trk = SuperMimicTrainer(trk_bridge, log_dir=trk_dir, cfg=cfg_pm, teacher_ckpt=ckpt_ref)
    assert t_trk.stage == "tracker" and t_trk.teacher_policy is not None and t_trk.wm_warm_started_from_teacher
    ckpt_trk = t_trk.learn(max_iterations=3)
    assert ckpt_trk.is_file()

    print(f"[PASS] Test 1: PartyMimic CarryBoxUnified Refiner (890-D) -> auto_resume -> Tracker (510-D) on {DEVICE}")
    return ckpt_ref, ckpt_trk


def test_2_cross_format_teacher_distillation(tmp_dir: pathlib.Path, pm_ref_ckpt: pathlib.Path) -> None:
    _ensure_rsl_rl_stub()
    from sugar_rl.utils.rsl_rl_bcppo import build_teacher

    rsl_ref_ckpt = REPO_ROOT / "logs" / "crarrybox_90659e1" / "stage1_refiner" / "model_5000.pt"
    assert rsl_ref_ckpt.is_file(), f"Missing real RSL-RL refiner ckpt: {rsl_ref_ckpt}"

    # 1. BCPPO.build_teacher loads BOTH RSL-RL Refiner AND PartyMimic Refiner
    obs_priv = torch.randn(4, PRIVILEGED_OBS_DIM, device=DEVICE)
    for label, ckpt_p in (("RSL-RL", rsl_ref_ckpt), ("PartyMimic", pm_ref_ckpt)):
        payload = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        teacher_mod, teacher_std = build_teacher(payload, DEVICE)
        out = teacher_mod(obs_priv)
        assert out.shape == (4, 29) and torch.isfinite(out).all(), f"{label} teacher output invalid"
        assert teacher_std.shape == (29,) and (teacher_std > 0).all()
        assert all(not p.requires_grad for p in teacher_mod.parameters())

    # 2. SuperMimicTrainer Tracker can also distill from real RSL-RL Refiner (`model_5000.pt`)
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


def test_3_mujoco_verify_policy_loader(pm_ref_ckpt: pathlib.Path, pm_trk_ckpt: pathlib.Path) -> None:
    rsl_ref_ckpt = REPO_ROOT / "logs" / "crarrybox_90659e1" / "stage1_refiner" / "model_5000.pt"
    rsl_trk_ckpt = REPO_ROOT / "logs" / "carrybox_bc3d5ce_3" / "tracker" / "model_9999.pt"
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

    print("[PASS] Test 3: Offline MuJoCo `_load_rsl_rl_policy` supports RSL-RL & PartyMimic (Refiner 890-D & Tracker 510-D)")


def test_4_pipeline_dry_run(tmp_dir: pathlib.Path) -> None:
    py = sys.executable
    script = str(REPO_ROOT / "scripts" / "sugar_rl" / "run_sugar_baseline_pipeline.py")

    def _run_dry(name: str, extra: list[str]) -> dict:
        wdir = tmp_dir / name
        cmd = [
            py,
            script,
            "--dataset-dir",
            "data/CarryBoxUnified_v5",
            "--work-dir",
            str(wdir),
            "--max-iterations",
            "3000",
            "--dry-run",
            *extra,
        ]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
        assert res.returncode == 0
        return json.loads((wdir / "baseline_metrics.json").read_text(encoding="utf-8"))

    def _cmd_str(cmd_list: list[str]) -> str:
        return " ".join(cmd_list).replace("\\", "/")

    m_ppo = _run_dry("ppo_default", [])
    assert m_ppo["algo"] == {"refiner": "ppo", "tracker": "ppo"}
    assert "scripts/sugar_rl/train.py" in _cmd_str(m_ppo["stages"]["refiner"]["command"])
    assert "scripts/sugar_rl/train.py" in _cmd_str(m_ppo["stages"]["tracker"]["command"])
    assert m_ppo["stages"]["tracker_rollout"]["perturbed_rollout_passes"] == 0
    assert len(m_ppo["stages"]["tracker_rollout"]["commands"]) == 2
    assert "Tracker-Rollout-Perturbed" not in _cmd_str(m_ppo["stages"]["tracker_rollout"]["commands"][0])

    m_pert = _run_dry("ppo_perturbed_1", ["--perturbed-rollout-passes", "1"])
    assert m_pert["stages"]["tracker_rollout"]["perturbed_rollout_passes"] == 1
    pert_cmds = m_pert["stages"]["tracker_rollout"]["commands"]
    assert len(pert_cmds) == 3
    assert "Sugar-G129dof-CarryBoxUnified-Tracker-Rollout-Perturbed" in _cmd_str(pert_cmds[1])
    assert "--extra_data_dir" in _cmd_str(pert_cmds[2])

    m_pm = _run_dry("both_pm_2gpu", ["--rl-algo", "partymimic", "--num-gpus", "2"])
    assert m_pm["algo"] == {"refiner": "partymimic", "tracker": "partymimic"}
    ref_cmd_str = _cmd_str(m_pm["stages"]["refiner"]["command"])
    trk_cmd_str = _cmd_str(m_pm["stages"]["tracker"]["command"])
    assert "scripts/supermimic/train.py" in ref_cmd_str and "--pipeline" in ref_cmd_str
    assert "scripts/supermimic/train.py" in trk_cmd_str and "--pipeline" in trk_cmd_str
    assert "scripts/supermimic/play.py" in _cmd_str(m_pm["stages"]["refiner_rollout"]["commands"][0])
    assert "scripts/supermimic/play.py" in _cmd_str(m_pm["stages"]["tracker_rollout"]["commands"][0])

    m_mix = _run_dry("mixed_pm_refiner_ppo_tracker", ["--refiner-algo", "partymimic", "--tracker-algo", "ppo", "--num-gpus", "2"])
    assert m_mix["algo"] == {"refiner": "partymimic", "tracker": "ppo"}
    assert "scripts/supermimic/train.py" in _cmd_str(m_mix["stages"]["refiner"]["command"])
    assert "scripts/sugar_rl/train.py" in _cmd_str(m_mix["stages"]["tracker"]["command"])
    assert "scripts/sugar_rl/play.py" in _cmd_str(m_mix["stages"]["tracker_rollout"]["commands"][0])

    print("[PASS] Test 4: `run_sugar_baseline_pipeline.py --dry-run` (ppo / partymimic / mixed) verified")


def test_5_p1_upper_limb_anti_jitter_regularization() -> None:
    cfg = SuperMimicTrainCfg()
    assert abs(cfg.arm_explore_std_init - 0.18) < 1e-6
    assert abs(cfg.explore_std_final_scale - 0.22) < 1e-6
    assert abs(cfg.residual_rate_weight - 0.07) < 1e-6
    assert abs(cfg.residual_jerk_weight - 0.08) < 1e-6
    assert abs(cfg.palm_slip_weight - 0.50) < 1e-6

    fk = FastTreeKinematics(device=DEVICE)
    task = SugarHOITask(fk, "Sugar-G129dof-CarryBoxUnified-Refiner", stage="refiner")
    assert abs(task.palm_slip_weight - 0.50) < 1e-6

    expected_extra_rate = {
        "left_elbow_joint": 1.8,
        "left_shoulder_pitch_joint": 1.4,
        "left_wrist_roll_joint": 1.5,
        "left_wrist_pitch_joint": 1.5,
        "left_ankle_roll_joint": 1.2,
        "left_hip_pitch_joint": 0.0,
    }
    expected_res_smooth = {
        "left_elbow_joint": 1.6,
        "left_shoulder_pitch_joint": 1.35,
        "left_wrist_roll_joint": 1.25,
        "left_wrist_pitch_joint": 1.0,
        "left_ankle_roll_joint": 1.0,
        "left_hip_pitch_joint": 1.0,
    }
    for jname, exp_er in expected_extra_rate.items():
        j_idx = fk.env_joint_names.index(jname)
        assert abs(float(task._extra_rate_weights[0, j_idx].item()) - exp_er) < 1e-6, f"{jname} extra_rate mismatch"
        assert abs(float(task._res_smooth_joint_weights[0, j_idx].item()) - expected_res_smooth[jname]) < 1e-6, (
            f"{jname} res_smooth mismatch"
        )

    # Verify imagination_shaping=False parity (zeroing _extra_rate_weights must not change non-imagination reward),
    # while imagination_shaping=True strictly penalizes an elbow action jump via _extra_rate_weights.
    bridge = _SyntheticUnifiedBridge(stage="refiner", num_envs=2, device=DEVICE)
    ref_cur = bridge.motion_ref.get_frame(bridge.m_ids, bridge.t_steps)
    elb_idx = fk.env_joint_names.index("left_elbow_joint")
    hip_idx = fk.env_joint_names.index("left_hip_pitch_joint")
    prev_a = torch.zeros(2, 29, device=DEVICE)
    cur_a = torch.zeros(2, 29, device=DEVICE)
    cur_a[:, elb_idx] = 0.5
    cur_a[:, hip_idx] = 0.5

    r_no_img_1, _, _ = bridge.task.compute_reward_and_termination(
        bridge.state, bridge.state, cur_a, prev_a, ref_cur=ref_cur, imagination_shaping=False
    )
    r_img_1, _, _ = bridge.task.compute_reward_and_termination(
        bridge.state, bridge.state, cur_a, prev_a, ref_cur=ref_cur, imagination_shaping=True
    )

    saved_w = bridge.task._extra_rate_weights.clone()
    bridge.task._extra_rate_weights.zero_()
    r_no_img_0, _, _ = bridge.task.compute_reward_and_termination(
        bridge.state, bridge.state, cur_a, prev_a, ref_cur=ref_cur, imagination_shaping=False
    )
    r_img_0, _, _ = bridge.task.compute_reward_and_termination(
        bridge.state, bridge.state, cur_a, prev_a, ref_cur=ref_cur, imagination_shaping=True
    )
    bridge.task._extra_rate_weights.copy_(saved_w)

    assert torch.max(torch.abs(r_no_img_1 - r_no_img_0)).item() == 0.0, "imagination_shaping=False reward altered!"
    assert (r_img_0 - r_img_1).min().item() > 1e-4, "extra_rate_weights did not penalize elbow jump!"

    # Verify anisotropic box-frame palm lock: +4 cm vertical Z box shift incurs strictly larger
    # reward drop than +4 cm lateral Y shift during contact (c_label=1.0), while imagination_shaping=False
    # stays invariant to extra_rate/palm shaping differences.
    from sugar_rl.supermimic.hoi_task import RefFrame

    ref_c1 = RefFrame(
        joint_pos=ref_cur.joint_pos,
        joint_vel=ref_cur.joint_vel,
        body_pos_w=ref_cur.body_pos_w,
        body_quat_w=ref_cur.body_quat_w,
        body_lin_vel_w=ref_cur.body_lin_vel_w,
        body_ang_vel_w=ref_cur.body_ang_vel_w,
        obj_pos_w=ref_cur.obj_pos_w,
        obj_quat_w=ref_cur.obj_quat_w,
        obj_lin_vel_w=ref_cur.obj_lin_vel_w,
        obj_ang_vel_w=ref_cur.obj_ang_vel_w,
        contact_label=torch.ones_like(ref_cur.contact_label),
    )
    s_aligned = SugarHOITask.pack_state(
        ref_c1.body_pos_w[:, 0],
        ref_c1.body_quat_w[:, 0],
        ref_c1.joint_pos,
        ref_c1.body_lin_vel_w[:, 0],
        ref_c1.body_ang_vel_w[:, 0],
        ref_c1.joint_vel,
        ref_c1.obj_pos_w,
        ref_c1.obj_quat_w,
        ref_c1.obj_lin_vel_w,
        ref_c1.obj_ang_vel_w,
    )
    s_shift_y = s_aligned.clone()
    s_shift_y[:, 72] = s_shift_y[:, 72] + 0.04
    s_shift_z = s_aligned.clone()
    s_shift_z[:, 73] = s_shift_z[:, 73] + 0.04

    r_base_no, _, _ = bridge.task.compute_reward_and_termination(
        s_aligned, s_aligned, prev_a, prev_a, ref_cur=ref_c1, imagination_shaping=False
    )
    r_dy_no, _, _ = bridge.task.compute_reward_and_termination(
        s_shift_y, s_shift_y, prev_a, prev_a, ref_cur=ref_c1, imagination_shaping=False
    )
    r_base_img, _, _ = bridge.task.compute_reward_and_termination(
        s_aligned, s_aligned, prev_a, prev_a, ref_cur=ref_c1, imagination_shaping=True
    )
    r_dy_img, _, _ = bridge.task.compute_reward_and_termination(
        s_shift_y, s_shift_y, prev_a, prev_a, ref_cur=ref_c1, imagination_shaping=True
    )
    r_dz_img, _, _ = bridge.task.compute_reward_and_termination(
        s_shift_z, s_shift_z, prev_a, prev_a, ref_cur=ref_c1, imagination_shaping=True
    )
    drop_y = (r_base_img - r_dy_img).mean().item()
    drop_z = (r_base_img - r_dz_img).mean().item()
    assert torch.isfinite(r_base_no).all() and torch.isfinite(r_dy_no).all()
    assert drop_z > drop_y > 0.0, f"Expected vertical Z palm penalty > Y pinch penalty, got Z={drop_z:.6f}, Y={drop_y:.6f}"

    # Verify reference-acceleration-exempt `step_res_jerk` in SuperMimicTrainer._img_step_core:
    # when policy tracks ref_da accurately across steps with nonzero reference acceleration, jerk_diff == 0.
    with tempfile.TemporaryDirectory() as j_tmp:
        j_cfg = SuperMimicTrainCfg(
            steps_per_env=8,
            replay_capacity=16,
            wm_hidden_dims=(64, 64),
            policy_arch="mlp",
            policy_hidden_dims=(64, 32),
            save_interval=2,
            enable_tensorboard=False,
            compile_models=False,
        )
        j_trainer = SuperMimicTrainer(bridge, log_dir=pathlib.Path(j_tmp), cfg=j_cfg)

        class _RefStepPolicy(nn.Module):
            use_ref_residual = False

            def __init__(self, a_scale: torch.Tensor):
                super().__init__()
                self.a_scale = a_scale
                self.step_vel = torch.zeros(2, 29, device=a_scale.device)
                self.cur_res = torch.zeros(2, 29, device=a_scale.device)

            def forward_mean_and_residual(self, _obs, update_rms: bool = False):
                self.cur_res = self.cur_res + (self.step_vel * 0.02) / self.a_scale.clamp_min(1e-4).unsqueeze(0)
                return self.cur_res, self.cur_res

        ref_pol = _RefStepPolicy(j_trainer._learner_fk.action_scale)
        j_trainer._raw_policy = ref_pol
        s_0 = bridge.state.clone()
        fk_0 = j_trainer._learner_task.run_fk(s_0, with_quat=False, with_anchor_quat=False)
        prev_a_j = torch.zeros(2, 29, device=DEVICE)
        prev_res_j = torch.zeros(2, 29, device=DEVICE)
        prev_rd_j = torch.zeros(2, 29, device=DEVICE)
        air_j = torch.zeros(2, 2, device=DEVICE)
        pfg_j = torch.ones(2, 2, device=DEVICE)
        xi_j = bridge.extract_xi()
        fut_jpos = ref_c1.joint_pos.unsqueeze(1).expand(-1, 8, -1)
        fut_jvel = ref_c1.joint_vel.unsqueeze(1).expand(-1, 8, -1)
        fut_anc_pos = ref_c1.body_pos_w[:, 7].unsqueeze(1).expand(-1, 8, -1)
        fut_anc_quat = ref_c1.body_quat_w[:, 7].unsqueeze(1).expand(-1, 8, -1)
        fut_obj_pos = ref_c1.obj_pos_w.unsqueeze(1).expand(-1, 8, -1)
        fut_obj_quat = ref_c1.obj_quat_w.unsqueeze(1).expand(-1, 8, -1)
        fut_obj_v = ref_c1.obj_lin_vel_w.unsqueeze(1).expand(-1, 8, -1)
        fut_obj_w = ref_c1.obj_ang_vel_w.unsqueeze(1).expand(-1, 8, -1)

        fk_tpos, fk_tmat = fk_0.tracked_pos_w, fk_0.tracked_rotmat_w
        fk_tvel, fk_tang = fk_0.tracked_lin_vel_w, fk_0.tracked_ang_vel_w
        fk_cpos, fk_cvel = fk_0.contact_pos_w, fk_0.contact_lin_vel_w
        fk_rmat = fk_0.root_rotmat_w

        jerk_vals = []
        rate_vals = []
        for tau, vel_scale in enumerate((0.5, 1.0, 2.0)):  # nonzero reference acceleration between tau=1 and tau=2
            step_jvel = torch.full_like(ref_c1.joint_vel, vel_scale)
            ref_pol.step_vel = step_jvel
            out_step = j_trainer._img_step_core(
                s_0, prev_a_j, fk_tpos, fk_tmat, fk_tvel, fk_tang, fk_cpos, fk_cvel, fk_rmat,
                prev_res_j, prev_rd_j,
                j_trainer._learner_one_scalar if tau == 0 else j_trainer._learner_zero_scalar,
                j_trainer._learner_one_scalar if tau >= 2 else j_trainer._learner_zero_scalar,
                air_j, pfg_j, torch.full((2,), tau, dtype=torch.long, device=DEVICE), xi_j,
                ref_c1.joint_pos, step_jvel,
                ref_c1.body_pos_w, ref_c1.body_quat_w, None, ref_c1.body_lin_vel_w, ref_c1.body_ang_vel_w,
                ref_c1.obj_pos_w, ref_c1.obj_quat_w, ref_c1.obj_lin_vel_w, ref_c1.obj_ang_vel_w,
                ref_c1.contact_label, None, None, None,
                fut_jpos, fut_jvel, fut_anc_pos, fut_anc_quat, fut_obj_pos, fut_obj_quat, fut_obj_v, fut_obj_w,
                skip_step_reward=True,
            )
            prev_a_j, prev_res_j, prev_rd_j = out_step[9], out_step[10], out_step[11]
            rate_vals.append(float(out_step[17].max().item()))
            jerk_vals.append(float(out_step[18].max().item()))
        assert rate_vals[1] < 1e-10 and rate_vals[2] < 1e-10, f"Expected zero rate_diff along ref vel, got {rate_vals}"
        assert jerk_vals[2] < 1e-10, f"Expected zero step_res_jerk along ref acc, got {jerk_vals}"

    # Verify .to(cpu) moves _res_smooth_joint_weights cleanly for 2-GPU pipeline transfer
    task.to("cpu")
    assert task._res_smooth_joint_weights.device.type == "cpu"

    print("[PASS] Test 5: P1 anti-jitter + vertical palm lock + ref-acc-exempt jerk + .to(device) verified")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        pm_ref, pm_trk = test_1_partymimic_unified_refiner_and_tracker_resume(tmp)
        test_2_cross_format_teacher_distillation(tmp, pm_ref)
        test_3_mujoco_verify_policy_loader(pm_ref, pm_trk)
        test_4_pipeline_dry_run(tmp)
    test_5_p1_upper_limb_anti_jitter_regularization()
    print("\nALL 5 PARTYMIMIC REFINER+TRACKER INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    main()
