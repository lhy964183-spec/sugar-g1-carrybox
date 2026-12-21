"""Regression & parity tests for carrybox-v6 PPO Sim2Real export, obs, MuJoCo D435i & Python 3.8 compatibility."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _rel in ("source/sugar_rl", "source/sugar_il", "."):
    _p = str(_REPO_ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)


class TestSim2RealPPOExportAndObs(unittest.TestCase):
    def test_python38_ast_and_lf_scripts(self) -> None:
        py_files = sorted((_REPO_ROOT / "scripts" / "sim2real").glob("*.py")) + [
            _REPO_ROOT / "tests" / "test_depth_equivalence.py",
            _REPO_ROOT / "tests" / "test_onboard_faults.py",
            _REPO_ROOT / "tests" / "test_real_entry.py",
            _REPO_ROOT / "tests" / "test_yoloe_pickup.py",
        ]
        self.assertGreater(len(py_files), 10)
        for fp in py_files:
            src = fp.read_text(encoding="utf-8")
            ast.parse(src, filename=str(fp), feature_version=(3, 8))

        for sh_rel in ("run_real.sh", "sim2real/exports/v6.0_onboard/build_trt85_engines.sh"):
            raw = (_REPO_ROOT / sh_rel).read_bytes()
            self.assertNotIn(b"\r", raw, f"CRLF found in {sh_rel}")

    def test_rubber_palm_fk_torch_vs_numpy_and_buffer(self) -> None:
        import torch
        from sugar_rl.dynamimic.sim2real_obs import (
            Sim2RealActorObsBuffer,
            estimate_box_pose_b_from_rubber_palms_torch,
        )
        from scripts.sim2real.kinematics_np import (
            G1_29DOF_SDK_JOINT_NAMES,
            G1NumpyKinematics,
            quat_to_rotmat_np,
            rotmat_to_quat_np,
            rpy_to_rotmat_np,
            sugar_rot6d_from_rotmat_np,
        )

        kin = G1NumpyKinematics()
        rng = np.random.default_rng(7)
        for trial in range(5):
            q_sdk = rng.uniform(-0.25, 0.25, size=29).astype(np.float64)
            # Symmetric forward arm pose so palms face inward stably
            q_sdk[G1_29DOF_SDK_JOINT_NAMES.index("left_shoulder_pitch_joint")] = -0.35 + 0.05 * trial
            q_sdk[G1_29DOF_SDK_JOINT_NAMES.index("right_shoulder_pitch_joint")] = -0.35 + 0.05 * trial
            q_sdk[G1_29DOF_SDK_JOINT_NAMES.index("left_elbow_joint")] = 0.65
            q_sdk[G1_29DOF_SDK_JOINT_NAMES.index("right_elbow_joint")] = 0.65

            R_pel = rpy_to_rotmat_np(0.05 * trial, 0.12, -0.2 * trial)
            q_pel_wxyz = rotmat_to_quat_np(R_pel)
            p_pel_w = np.array([0.4, -0.2, 0.76], dtype=np.float64)

            pos_p, rot_p = kin.forward_kinematics_in_pelvis(q_sdk)
            st = kin.compute_state(q_sdk, pelvis_quat_wxyz=q_pel_wxyz)

            torso_pos_w = p_pel_w + R_pel @ pos_p["torso_link"]
            torso_quat_w = rotmat_to_quat_np(R_pel @ rot_p["torso_link"])
            lw_pos_w = p_pel_w + R_pel @ pos_p["left_wrist_yaw_link"]
            lw_quat_w = rotmat_to_quat_np(R_pel @ rot_p["left_wrist_yaw_link"])
            rw_pos_w = p_pel_w + R_pel @ pos_p["right_wrist_yaw_link"]
            rw_quat_w = rotmat_to_quat_np(R_pel @ rot_p["right_wrist_yaw_link"])

            palm_pos_t, palm_6d_t = estimate_box_pose_b_from_rubber_palms_torch(
                torch.tensor(torso_pos_w, dtype=torch.float64).unsqueeze(0),
                torch.tensor(torso_quat_w, dtype=torch.float64).unsqueeze(0),
                torch.tensor(lw_pos_w, dtype=torch.float64).unsqueeze(0),
                torch.tensor(lw_quat_w, dtype=torch.float64).unsqueeze(0),
                torch.tensor(rw_pos_w, dtype=torch.float64).unsqueeze(0),
                torch.tensor(rw_quat_w, dtype=torch.float64).unsqueeze(0),
            )
            np.testing.assert_allclose(palm_pos_t[0].numpy(), st.palm_box_pos_b, atol=1e-5)
            np.testing.assert_allclose(palm_6d_t[0].numpy(), st.palm_box_ori_6d, atol=1e-5)

            # Check C4 branch selection chooses identity when ref == uncanonicalized rotmat
            R_palm_b = quat_to_rotmat_np(st.palm_box_quat_b)
            R_c4 = R_palm_b @ rpy_to_rotmat_np(0.0, 0.0, 0.5 * math.pi)
            _, palm_6d_c4 = estimate_box_pose_b_from_rubber_palms_torch(
                torch.tensor(torso_pos_w, dtype=torch.float64).unsqueeze(0),
                torch.tensor(torso_quat_w, dtype=torch.float64).unsqueeze(0),
                torch.tensor(lw_pos_w, dtype=torch.float64).unsqueeze(0),
                torch.tensor(lw_quat_w, dtype=torch.float64).unsqueeze(0),
                torch.tensor(rw_pos_w, dtype=torch.float64).unsqueeze(0),
                torch.tensor(rw_quat_w, dtype=torch.float64).unsqueeze(0),
                ref_rotmat_b=torch.tensor(R_c4, dtype=torch.float64).unsqueeze(0),
            )
            np.testing.assert_allclose(palm_6d_c4[0].numpy(), sugar_rot6d_from_rotmat_np(R_c4), atol=1e-5)

        # Test ZOH + <0.36m contact FK blindspot switching in Sim2RealActorObsBuffer
        buf = Sim2RealActorObsBuffer(
            2,
            "cpu",
            cam_delay_probs=(1.0, 0.0, 0.0),
            cam_pos_bias_lim_m=0.0,
            cam_ori_bias_lim_rad=0.0,
            imu_grav_bias_lim=0.0,
            fk_occlusion_prob=0.0,
        )
        buf.reset()
        eye_R = torch.eye(3).unsqueeze(0).expand(2, 3, 3)
        palm_p = torch.tensor([[0.25, 0.0, -0.10], [0.25, 0.0, -0.10]])
        palm_o = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 2)
        true_p = torch.tensor([[0.30, 0.0, -0.15], [0.80, 0.0, -0.60]])
        contact = torch.tensor([True, True])
        out_p, _ = buf.step_and_get(0, true_p, eye_R, palm_p, palm_o, contact)
        # Env 0 (< 0.36m in contact -> distance 0.335m) switches to palm_p; Env 1 stays vision
        np.testing.assert_allclose(out_p[0].numpy(), palm_p[0].numpy(), atol=1e-6)
        np.testing.assert_allclose(out_p[1].numpy(), true_p[1].numpy(), atol=1e-6)

    def test_mujoco_d435_camera_pose_and_iss05_ground_calib(self) -> None:
        import mujoco
        from sugar_rl.dynamimic.names import BoxSpec
        from sugar_rl.mujoco_verify.scene_builder import build_carrybox_mjcf_xml
        from scripts.sim2real.depth_box_perception import (
            DepthIntrinsics,
            calibrate_d435_from_ground_plane,
        )
        from scripts.sim2real.kinematics_np import (
            G1_29DOF_SDK_JOINT_NAMES,
            G1NumpyKinematics,
            build_d435_optical_to_torso,
            mujoco_d435_camera_pose_in_torso,
            mujoco_gemini335_camera_pose_in_torso,
        )

        xml = build_carrybox_mjcf_xml(BoxSpec.default_carrybox())
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "d435_depth")
        gem_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "gemini335_color")
        torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.assertGreaterEqual(cam_id, 0)
        self.assertGreaterEqual(gem_cam_id, 0)
        self.assertGreaterEqual(torso_bid, 0)

        R_w_torso = np.asarray(data.xmat[torso_bid], dtype=np.float64).reshape(3, 3)
        p_w_torso = np.asarray(data.xpos[torso_bid], dtype=np.float64)
        R_w_cam = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        p_w_cam = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)

        pos_rel = R_w_torso.T @ (p_w_cam - p_w_torso)
        R_rel = R_w_torso.T @ R_w_cam

        ref_pos, ref_x, ref_y = mujoco_d435_camera_pose_in_torso()
        np.testing.assert_allclose(pos_rel, ref_pos, atol=1e-5)
        np.testing.assert_allclose(R_rel[:, 0], ref_x, atol=1e-5)
        np.testing.assert_allclose(R_rel[:, 1], ref_y, atol=1e-5)

        R_w_gem = np.asarray(data.cam_xmat[gem_cam_id], dtype=np.float64).reshape(3, 3)
        p_w_gem = np.asarray(data.cam_xpos[gem_cam_id], dtype=np.float64)
        gem_pos_rel = R_w_torso.T @ (p_w_gem - p_w_torso)
        gem_R_rel = R_w_torso.T @ R_w_gem
        gem_ref_pos, gem_ref_x, gem_ref_y = mujoco_gemini335_camera_pose_in_torso()
        np.testing.assert_allclose(gem_pos_rel, gem_ref_pos, atol=1e-5)
        np.testing.assert_allclose(gem_R_rel[:, 0], gem_ref_x, atol=1e-5)
        np.testing.assert_allclose(gem_R_rel[:, 1], gem_ref_y, atol=1e-5)

        # Synthetic ISS-05 floor plane calibration with non-zero waist pitch (12 deg)
        kin_np = G1NumpyKinematics()
        q_sdk = np.zeros(29, dtype=np.float64)
        q_sdk[G1_29DOF_SDK_JOINT_NAMES.index("waist_pitch_joint")] = math.radians(12.0)
        kin = kin_np.compute_state(q_sdk)
        intr = DepthIntrinsics.from_fovy(424, 240, 58.0)

        true_err_rpy = (math.radians(0.7), math.radians(-3.5), 0.0)
        T_t_opt_true = build_d435_optical_to_torso(calib_rpy_rad=true_err_rpy)
        R_gt_opt = kin.R_g_torso @ T_t_opt_true[:3, :3]
        cam_gt = kin.R_g_torso @ T_t_opt_true[:3, 3]

        vs, us = np.meshgrid(np.arange(intr.height, dtype=np.float64), np.arange(intr.width, dtype=np.float64), indexing="ij")
        rays_opt = np.stack([(us - intr.cx) / intr.fx, (vs - intr.cy) / intr.fy, np.ones_like(us)], axis=-1)
        rays_gt = rays_opt @ R_gt_opt.T
        dz = rays_gt[..., 2]
        depth_m = np.zeros((intr.height, intr.width), dtype=np.float64)
        valid_ray = dz < -1e-3
        d_raw = np.where(valid_ray, (kin.z_floor_in_g_torso - cam_gt[2]) / np.where(valid_ray, dz, -1.0), 0.0)
        mask = valid_ray & (d_raw >= 0.45) & (d_raw <= 2.0)
        depth_m[mask] = d_raw[mask]

        rep1 = calibrate_d435_from_ground_plane(depth_m, intr, kin, build_d435_optical_to_torso())
        self.assertTrue(rep1.valid)
        self.assertGreater(rep1.tilt_error_deg, 2.5)
        corr_rad = tuple(math.radians(v) for v in rep1.suggested_calib_delta_rpy_deg)
        rep2 = calibrate_d435_from_ground_plane(depth_m, intr, kin, build_d435_optical_to_torso(calib_rpy_rad=corr_rad))
        self.assertTrue(rep2.valid)
        self.assertLess(rep2.tilt_error_deg, 0.1)

    def test_export_ppo_onboard_opset16_zero_layernorm_and_parity(self) -> None:
        import onnx
        from sugar_rl.dynamimic.names import JOINT_ISAACLAB_BFS_NAMES
        from scripts.sim2real.export_ppo_onboard import export_generator_onboard, export_tracker_ppo

        trk_ckpt = _REPO_ROOT / "logs" / "ppo" / "8679315" / "stage2_tracker" / "model_5000.pt"
        gen_ckpt = _REPO_ROOT / "logs" / "ppo" / "8679315" / "stage3_generator" / "epoch_checkpoints" / "epoch=250.ckpt"
        if not trk_ckpt.is_file() or not gen_ckpt.is_file():
            self.skipTest("logs/ppo/8679315 reference checkpoints not present locally")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            rep_trk = export_tracker_ppo(trk_ckpt, out_dir, opset_version=16)
            rep_gen = export_generator_onboard(gen_ckpt, out_dir, ddim_steps=8, opset_version=16)

            self.assertEqual(rep_trk["onnx"]["opset"], 16)
            self.assertEqual(rep_trk["onnx"]["layernorm_nodes"], 0)
            self.assertLess(rep_trk["max_abs_err"], 1e-4)

            self.assertEqual(rep_gen["ddim_steps"], 8)
            self.assertEqual(rep_gen["encoder_onnx"]["opset"], 16)
            self.assertEqual(rep_gen["denoiser_onnx"]["opset"], 16)
            self.assertEqual(rep_gen["encoder_onnx"]["layernorm_nodes"], 0)
            self.assertEqual(rep_gen["denoiser_onnx"]["layernorm_nodes"], 0)
            self.assertLess(rep_gen["max_abs_err"], 1e-4)

            meta = json.loads((out_dir / "tracker_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["joint_names"], list(JOINT_ISAACLAB_BFS_NAMES))
            for fn in ("tracker_510d.onnx", "generator_obs_encoder.onnx", "generator_denoiser_step.onnx"):
                m = onnx.load(str(out_dir / fn))
                self.assertEqual({n.op_type for n in m.graph.node}.intersection({"LayerNormalization"}), set())

    def test_sensor_hud_and_pip_overlay(self) -> None:
        from types import SimpleNamespace
        from scripts.sim2real.depth_box_perception import DepthIntrinsics
        from scripts.sim2real.kinematics_np import build_d435_optical_to_torso
        from sugar_rl.mujoco_verify.sensor_hud import overlay_sensor_pip_rgb, render_onboard_sensor_hud

        intr = DepthIntrinsics.from_fovy(424, 240, 58.0)
        depth_m = np.full((240, 424), 1.15, dtype=np.float64)
        depth_m[80:160, 170:250] = 0.72
        T_t_opt = build_d435_optical_to_torso()
        kin = SimpleNamespace(palm_span_m=0.33, pelvis_height_above_floor_m=0.72)
        vis_det = SimpleNamespace(valid=True, mode="top_rect", confidence=0.92, num_cluster_points=420)
        T_W_torso = np.eye(4, dtype=np.float64)
        T_W_torso[:3, 3] = [0.1, 0.2, 0.9]
        rgb_frame = np.full((240, 424, 3), (45, 70, 95), dtype=np.uint8)
        rgb_frame[80:160, 170:250] = (180, 130, 80)
        lidar_pts_w = np.array(
            [[0.9, 0.0, 0.14], [1.0, 0.1, 0.14], [0.5, -0.9, 0.0], [1.4, 0.8, 0.0]],
            dtype=np.float64,
        )
        lidar_is_box = np.array([True, True, False, False], dtype=bool)
        lio_trail_xy = np.array([[0.0, 0.0], [0.05, 0.1], [0.1, 0.2]], dtype=np.float64)
        base_ang_vel = np.array([0.12, -0.25, 0.40], dtype=np.float64)
        prev_hud = None
        for state in ("VISION_TRACK", "NEAR_APPROACH_HOLD", "BLIND_FK_LOCK", "RELEASE_HOLD"):
            fused = SimpleNamespace(
                state=state,
                tracker_obj_pos_b=np.array([0.72 if state != "BLIND_FK_LOCK" else 0.31, 0.0, -0.58], dtype=np.float64),
                tracker_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                gen_obj_pos_b=np.array([0.72, 0.0, -0.58], dtype=np.float64),
            )
            hud = render_onboard_sensor_hud(
                depth_m=depth_m,
                intr=intr,
                T_torso_from_opt=T_t_opt,
                box_dims_xyz=(0.34, 0.30, 0.28),
                vis_det=vis_det,
                fused=fused,
                kin=kin,
                proj_grav_pelvis=np.array([0.05, -0.03, -0.998], dtype=np.float64),
                T_W_torso=T_W_torso,
                target_pos_w=np.array([1.2, 0.0, 0.14], dtype=np.float64),
                contact_intent=1.0 if state == "BLIND_FK_LOCK" else 0.0,
                safety_mode="ACTIVE",
                step_idx=42,
                last_step_ms=11.4,
                p95_step_ms=14.2,
                gen_infer_ms=47.5,
                async_planner=True,
                has_lifted=(state == "BLIND_FK_LOCK"),
                task_latched=False,
                rgb_frame=rgb_frame,
                lidar_pts_w=lidar_pts_w,
                lidar_is_box=lidar_is_box,
                lio_trail_xy=lio_trail_xy,
                base_ang_vel=base_ang_vel,
                recarry_wakeups=1,
            )
            self.assertEqual(hud.shape, (520, 848, 3))
            self.assertEqual(hud.dtype, np.uint8)
            self.assertGreater(float(hud.std()), 15.0)
            if prev_hud is not None:
                self.assertGreater(int(np.count_nonzero(hud != prev_hud)), 500)
            prev_hud = hud

        frame_rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
        out_rgb = overlay_sensor_pip_rgb(frame_rgb, prev_hud, margin=14)
        self.assertIs(out_rgb, frame_rgb)
        self.assertGreater(int(out_rgb[14:284, 1280 - 14 - 440 : 1280 - 14].sum()), 1000)

        from scripts.sim2real.kinematics_np import build_gemini335_color_to_torso

        gem_intr = DepthIntrinsics.from_fovy(640, 480, 55.101427)
        gem_depth = np.full((480, 640), 1.15, dtype=np.float64)
        gem_depth[160:320, 240:400] = 0.72
        gem_rgb = np.full((480, 640, 3), (45, 70, 95), dtype=np.uint8)
        gem_rgb[160:320, 240:400] = (180, 130, 80)
        gem_fused = SimpleNamespace(
            state="VISION_TRACK",
            tracker_obj_pos_b=np.array([0.72, 0.0, -0.58], dtype=np.float64),
            tracker_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            gen_obj_pos_b=np.array([0.72, 0.0, -0.58], dtype=np.float64),
        )
        gem_hud = render_onboard_sensor_hud(
            depth_m=gem_depth,
            intr=gem_intr,
            T_torso_from_opt=build_gemini335_color_to_torso(),
            box_dims_xyz=(0.34, 0.30, 0.28),
            vis_det=vis_det,
            fused=gem_fused,
            kin=kin,
            proj_grav_pelvis=np.array([0.05, -0.03, -0.998], dtype=np.float64),
            T_W_torso=T_W_torso,
            target_pos_w=np.array([1.2, 0.0, 0.14], dtype=np.float64),
            contact_intent=0.0,
            safety_mode="ACTIVE",
            step_idx=42,
            rgb_frame=gem_rgb,
            lidar_pts_w=lidar_pts_w,
            lidar_is_box=lidar_is_box,
            lio_trail_xy=lio_trail_xy,
            base_ang_vel=base_ang_vel,
            camera_label="Gemini 335",
        )
        self.assertEqual(gem_hud.shape, (520, 848, 3))
        self.assertEqual(gem_hud.dtype, np.uint8)
        self.assertGreater(float(gem_hud.std()), 15.0)

        from sugar_rl.mujoco_verify.sensor_hud import prepare_viewer_overlay_rgb

        ov_720 = prepare_viewer_overlay_rgb(prev_hud, 0, 0, 1280, 720)
        self.assertIsNotNone(ov_720)
        l7, b7, w7, h7, rgb7 = ov_720
        self.assertEqual(rgb7.shape, (h7, w7, 3))
        self.assertEqual(rgb7.dtype, np.uint8)
        self.assertGreaterEqual(l7, 0)
        self.assertGreaterEqual(b7, 0)
        self.assertLessEqual(l7 + w7, 1280)
        self.assertLessEqual(b7 + h7, 720)
        self.assertEqual(l7 + w7, 1280 - 12)
        self.assertEqual(b7 + h7, 720 - 12)
        self.assertAlmostEqual(w7 / float(h7), 848.0 / 520.0, delta=0.02)

        ov_1080 = prepare_viewer_overlay_rgb(prev_hud, 0, 0, 1920, 1080)
        self.assertIsNotNone(ov_1080)
        l10, b10, w10, h10, rgb10 = ov_1080
        self.assertEqual(rgb10.shape, (h10, w10, 3))
        self.assertLessEqual(w10, 848)
        self.assertLessEqual(h10, 520)
        self.assertGreaterEqual(w10, 800)
        self.assertEqual(l10 + w10, 1920 - 12)
        self.assertEqual(b10 + h10, 1080 - 12)

        self.assertIsNone(prepare_viewer_overlay_rgb(prev_hud, 0, 0, 0, 0))

        # Regression test: mjr_overlay must run before mjr_drawPixels so GL_DEPTH_TEST is disabled
        # and the embedded HUD is not depth-culled by the 3D floor plane when side panels are hidden.
        try:
            import mujoco

            ctx = mujoco.GLContext(1280, 720)
        except Exception:
            ctx = None
        if ctx is not None:
            try:
                ctx.make_current()
                xml = (
                    '<mujoco><visual><global offwidth="1280" offheight="720"/></visual>'
                    '<worldbody><geom type="plane" size="5 5 0.1" rgba="0.18 0.28 0.38 1"/></worldbody></mujoco>'
                )
                m_gl = mujoco.MjModel.from_xml_string(xml)
                d_gl = mujoco.MjData(m_gl)
                mujoco.mj_forward(m_gl, d_gl)
                scn = mujoco.MjvScene(m_gl, maxgeom=32)
                cam = mujoco.MjvCamera()
                opt = mujoco.MjvOption()
                con = mujoco.MjrContext(m_gl, mujoco.mjtFontScale.mjFONTSCALE_150)
                mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con)
                vp_gl = mujoco.MjrRect(0, 0, 1280, 720)
                mujoco.mjv_updateScene(m_gl, d_gl, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
                mujoco.mjr_render(vp_gl, scn, con)
                bg_buf = np.zeros((720, 1280, 3), dtype=np.uint8)
                mujoco.mjr_readPixels(bg_buf, None, vp_gl, con)

                mujoco.mjr_overlay(
                    mujoco.mjtFontScale.mjFONTSCALE_100,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    vp_gl,
                    "G1 Onboard Quad-Sensor | Tab / Shift+Tab: Side UI",
                    "",
                    con,
                )
                flipped_ov = np.ascontiguousarray(np.flip(rgb7, axis=0))
                mujoco.mjr_drawPixels(flipped_ov.reshape(-1), None, mujoco.MjrRect(l7, b7, w7, h7), con)
                fg_buf = np.zeros((720, 1280, 3), dtype=np.uint8)
                mujoco.mjr_readPixels(fg_buf, None, vp_gl, con)

                diff_patch = np.any(fg_buf[b7 : b7 + h7, l7 : l7 + w7] != bg_buf[b7 : b7 + h7, l7 : l7 + w7], axis=2)
                vis_frac = float(np.mean(diff_patch))
                self.assertGreater(vis_frac, 0.95, f"HUD occluded by GL_DEPTH_TEST (visible={vis_frac:.3f})")
            finally:
                ctx.free()

        import time
        from sugar_rl.mujoco_verify.sensor_hud import LiveSensorWindow

        win = LiveSensorWindow(title="Test G1 Quad-Sensor HUD", refresh_ms=20)
        try:
            self.assertTrue(win.opened, f"LiveSensorWindow failed to open: {win.error}")
            win.update(prev_hud)
            time.sleep(0.08)
            win.update(prev_hud)
            time.sleep(0.12)
            self.assertEqual(win.error, "")
            self.assertGreaterEqual(win.frames_displayed, 1)
        finally:
            win.close()

    def test_sim2real_obs_cam_dropout_hold(self):
        import torch
        from sugar_rl.dynamimic.sim2real_obs import Sim2RealActorObsBuffer

        eye = torch.eye(3).unsqueeze(0)
        zeros = torch.zeros(1, 3)
        ori6 = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
        no_contact = torch.tensor([False])

        buf_drop = Sim2RealActorObsBuffer(
            1,
            "cpu",
            cam_zoh_period=1,
            cam_delay_probs=(1.0, 0.0, 0.0),
            cam_pos_bias_lim_m=0.0,
            cam_ori_bias_lim_rad=0.0,
            cam_dropout_prob=1.0,
            cam_dropout_hold_max=4,
        )
        buf_clean = Sim2RealActorObsBuffer(
            1,
            "cpu",
            cam_zoh_period=1,
            cam_delay_probs=(1.0, 0.0, 0.0),
            cam_pos_bias_lim_m=0.0,
            cam_ori_bias_lim_rad=0.0,
            cam_dropout_prob=0.0,
        )

        p0 = torch.tensor([[0.80, 0.0, -0.60]])
        p1 = torch.tensor([[0.95, 0.10, -0.60]])
        d0, _ = buf_drop.step_and_get(0, p0, eye, zeros, ori6, no_contact)
        d1, _ = buf_drop.step_and_get(1, p1, eye, zeros, ori6, no_contact)
        c0, _ = buf_clean.step_and_get(0, p0, eye, zeros, ori6, no_contact)
        c1, _ = buf_clean.step_and_get(1, p1, eye, zeros, ori6, no_contact)

        self.assertTrue(torch.allclose(d0, p0))
        self.assertTrue(torch.allclose(d1, p0))
        self.assertTrue(torch.allclose(c0, p0))
        self.assertTrue(torch.allclose(c1, p1))


if __name__ == "__main__":
    unittest.main()
