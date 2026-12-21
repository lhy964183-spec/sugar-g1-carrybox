"""Offline regression tests. No robot, camera, model files or network required."""

from __future__ import annotations

import math
import sys
import time
import unittest
import tempfile
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sim2real import deploy_g1_onboard as app
from scripts.sim2real import fastlio_udp_bridge as lio
from scripts.sim2real.kinematics_np import (
    G1_ISAACLAB_BFS_JOINT_NAMES,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
    rpy_to_rotmat_np,
)

Q = np.zeros(29)
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
G = np.array([0.0, 0.0, -1.0])


class ControlFaults(unittest.TestCase):
    def guard(self, **overrides):
        guard = app.SafetyGuard(
            app.SafetyConfig(startup_ramp_sec=0),
            default_q_sdk=Q,
            kp_sdk=Q + 40,
            kd_sdk=Q + 2,
            soft_lower_sdk=Q - 1,
            soft_upper_sdk=Q + 1,
        )
        args = dict(
            now_sec=1.0,
            last_lowstate_sec=1.0,
            q_measured_sdk=Q,
            qd_measured_sdk=Q,
            proj_grav_pelvis=G,
            pelvis_height_fk_m=0.75,
            q_policy_target_sdk=Q,
        )
        return guard.filter_command(**{**args, **overrides})

    def test_nonfinite_input_finite_damping(self):
        for field, value in [
            ("qd_measured_sdk", Q + np.nan),
            ("proj_grav_pelvis", G + np.nan),
            ("pelvis_height_fk_m", np.nan),
            ("q_measured_sdk", Q + np.nan),
            ("last_lowstate_sec", np.nan),
        ]:
            with self.subTest(field=field):
                c = self.guard(**{field: value})
                self.assertEqual(c.mode, "DAMPING_FAULT")
                self.assertTrue(np.isfinite(c.q_cmd_sdk).all())
                self.assertFalse(c.kp_cmd_sdk.any())

    def test_hanging_only_skips_height(self):
        g = np.array([0.0, -np.sin(np.radians(50)), -np.cos(np.radians(50))])
        self.assertEqual(
            self.guard(allow_ground_checks=False, proj_grav_pelvis=g).mode,
            "DAMPING_FAULT",
        )
        self.assertEqual(
            self.guard(allow_ground_checks=False, pelvis_height_fk_m=0.1).mode, "ACTIVE"
        )

    def test_motion_switcher_must_confirm_idle(self):
        for reply, release in [
            ((1, None), 0),
            ((0, {}), 0),
            ((0, {"name": "busy"}), 1),
            ((0, {"name": "busy"}), 0),
        ]:
            m = Mock()
            m.CheckMode.return_value = reply
            m.ReleaseMode.return_value = (release, None)
            with self.assertRaises(RuntimeError):
                app.require_idle_controller(m, True)
        m.CheckMode.side_effect = [(0, {"name": "busy"}), (0, {"name": ""})]
        app.require_idle_controller(m, True)

    def test_stall_latches_even_when_control_resumes(self):
        bridge = app.UnitreeG1LowLevelBridge(dry_run=True)
        bridge.send_command(Q, Q + 40, Q + 2)
        bridge._last_cmd_refresh_sec -= 0.1
        bridge._write_lowcmd_once()
        bridge.send_command(Q, Q + 40, Q + 2)
        self.assertFalse(bridge.last_tx_kp_sdk.any())

    def test_failed_writes_are_not_counted(self):
        b = app.UnitreeG1LowLevelBridge()
        b._lowcmd_active = True
        b._sdk_pub = Mock()
        b._sdk_pub.Write.return_value = False
        b._sdk_cmd = SimpleNamespace(motor_cmd=[SimpleNamespace() for _ in range(29)])
        b._crc_fn = lambda _: 0
        self.assertEqual(b.enter_damping_and_hold(0.008), 0)
        self.assertTrue(b.fault_reason)

    def test_truncated_joint_feedback(self):
        with self.assertRaises(ValueError):
            app.validate_lowstate(Q[:-1], Q, IDENTITY, G)

    def test_invalid_imu_before_normalizing(self):
        for quat in (Q[:4], Q[:4] + np.nan):
            with self.assertRaises(ValueError):
                app.validate_lowstate(Q, Q, quat, Q[:3])


class InferenceFaults(unittest.TestCase):
    def test_cuda_context_released_on_error(self):
        from scripts.sim2real.generator_numpy_runtime import TensorRT85EngineWrapper

        engine = TensorRT85EngineWrapper.__new__(TensorRT85EngineWrapper)
        engine.cuda_context = Mock()
        engine._cuda = Mock()
        engine.context = Mock()
        engine.context.execute_async_v2.return_value = False
        engine.bindings = []
        engine.stream = Mock()
        engine.output_names = []
        with self.assertRaises(RuntimeError):
            engine.run({})
        engine.cuda_context.push.assert_called_once()
        engine.cuda_context.pop.assert_called_once()


class SensorFaults(unittest.TestCase):
    def setUp(self):
        self.kin = app.G1NumpyKinematics().compute_state(Q, pelvis_quat_wxyz=IDENTITY)
        self.det = app.BoxDetectionResult(
            True,
            np.array([0.6, 0.0, self.kin.z_floor_in_g_torso + 0.14]),
            IDENTITY,
            np.eye(3)[:, :2].flatten(),
            0.95,
            120,
            "top_rect",
        )

    def observe_heading(self, fsm, degrees, *, new=True, contact=1.0, heading=0.0):
        T = np.eye(4)
        T[:3, :3] = rpy_to_rotmat_np(0, 0, np.radians(heading)) @ self.kin.R_g_torso
        R = T[:3, :3].T @ rpy_to_rotmat_np(0, 0, np.radians(degrees))
        self.det.obj_quat_b = rotmat_to_quat_np(R)
        self.det.obj_ori_6d = R[:, :2].flatten()
        self.det.R_g_torso_at_capture = self.kin.R_g_torso
        out = fsm.update(
            vision_det=self.det, has_new_vision_frame=new, kin=self.kin,
            contact_intent=contact, T_W_torso=T,
        )
        def world_yaw(q):
            R_wb = T[:3, :3] @ quat_to_rotmat_np(q)
            return np.degrees(np.arctan2(R_wb[1, 0], R_wb[0, 0]))
        return world_yaw(out.tracker_obj_quat_b), world_yaw(out.gen_obj_quat_b)

    def test_grasp_occlusion_cannot_rotate_box_by_quarter_turn(self):
        # Rounded 25 Hz depth headings from the two failed first lifts.
        for headings in ([1, 33, 40, 40, 47, 41, 49, 91, 88, 89],
                         [1, 33, 36, 35, 41, 42, 49, 48, 90, 87]):
            with self.subTest(headings=headings):
                fsm = app.BoxPoseFusionFSM()
                readings = []
                for angle in headings:
                    readings.append(self.observe_heading(fsm, angle))
                    readings.append(self.observe_heading(fsm, angle, new=False))
                self.assertLess(np.max(np.abs(readings)), 10)
                self.assertEqual(fsm.state, "VISION_TRACK")

    def test_rejected_yaw_tracks_torso_motion_and_keeps_fresh_position(self):
        fsm = app.BoxPoseFusionFSM()
        for _ in range(4):
            self.observe_heading(fsm, 8)
        self.det.obj_pos_b[0] += 0.04
        for heading in (10, 20, 30):
            tracker, _ = self.observe_heading(fsm, 44, heading=heading)
            self.assertAlmostEqual(tracker, 8)
        np.testing.assert_allclose(fsm._last_pos_b, self.det.obj_pos_b)
        tracker, _ = self.observe_heading(fsm, 12, heading=30)
        self.assertAlmostEqual(tracker, 12)

    def test_repeated_ambiguous_yaw_times_out_and_recovers(self):
        fsm = app.BoxPoseFusionFSM(max_vision_dropout_steps=6)
        self.observe_heading(fsm, 0)
        self.observe_heading(fsm, 40)
        for tick in range(6):
            out = fsm.update(
                vision_det=self.det, has_new_vision_frame=bool(tick % 2),
                kin=self.kin, contact_intent=1.0, T_W_torso=np.eye(4),
            )
        self.assertTrue(out.vision_lost_timeout)
        self.observe_heading(fsm, 2)
        out = fsm.update(
            vision_det=self.det, has_new_vision_frame=True, kin=self.kin,
            contact_intent=1.0, T_W_torso=np.eye(4),
        )
        self.assertFalse(out.vision_lost_timeout)

    def test_continuous_rotation_through_diagonal_is_preserved(self):
        fsm = app.BoxPoseFusionFSM()
        for angle in range(0, 100, 5):
            tracker, _ = self.observe_heading(fsm, angle)
            self.assertAlmostEqual(tracker, angle)

    def test_camera_heartbeat_independent_of_box_visibility(self):
        cam = SimpleNamespace(error="", last_capture_sec=1.0)
        self.assertEqual(app.camera_fault(cam, 1.02, 0.4), "")
        self.assertEqual(app.camera_fault(cam, 1.41, 0.4), "camera_timeout")
        cam.error = "failed"
        self.assertEqual(app.camera_fault(cam, 1.02, 0.4), "failed")

    def test_no_new_camera_frames_times_out(self):
        fsm = app.BoxPoseFusionFSM()
        for i in range(22):
            out = fsm.update(
                vision_det=self.det,
                has_new_vision_frame=i == 0,
                kin=self.kin,
                contact_intent=0.0,
            )
        self.assertTrue(out.vision_lost_timeout)

    def test_initial_region_and_height(self):
        spec = app.load_onboard_yaml_config(app.DEFAULT_CONFIG_YAML)["box_spec"]
        self.assertTrue(app.valid_start_box(self.det, self.kin, spec))
        self.det.obj_pos_b[0] = 1.55
        self.assertFalse(app.valid_start_box(self.det, self.kin, spec))
        self.det.obj_pos_b[0] = 0.7
        self.det.obj_pos_b[2] -= 0.16
        self.assertFalse(app.valid_start_box(self.det, self.kin, spec))

    def test_side_rest_needs_matching_top_face_and_height(self):
        est = app.DepthBoxEstimator()
        face = np.array([[0.0, 0.0], [0.30, 0.0], [0.30, 0.28], [0.0, 0.28]])
        self.assertAlmostEqual(est.side_rest_center_z(0.34, face), 0.17)
        self.assertIsNone(est.side_rest_center_z(0.40, face))
        self.assertIsNone(est.side_rest_center_z(0.34, face * 0.6))
        self.assertIsNone(est.side_rest_center_z(0.34, face * [1.0, 0.34 / 0.28]))

    def test_side_rest_height_only_after_release(self):
        self.det.obj_pos_b[2] += 0.06
        self.det.side_rest_center_z_m = 0.17
        fsm = app.BoxPoseFusionFSM()

        def observe(contact):
            return fsm.update(
                vision_det=self.det,
                has_new_vision_frame=True,
                kin=self.kin,
                contact_intent=contact,
            ).est_obj_z_above_floor_m

        self.assertAlmostEqual(observe(0.0), 0.20)
        self.assertAlmostEqual(observe(1.0), 0.20)
        self.assertAlmostEqual(observe(0.0), 0.17)

    def test_gemini335_near_approach_bottom_blind_zone_bridge(self):
        from scripts.sim2real import depth_box_perception as dbp
        from scripts.sim2real import kinematics_np as knp

        intr = dbp.DepthIntrinsics.for_gemini335(640, 480, aligned_to_color=True)
        T_t_c = knp.build_camera_optical_to_torso("gemini335")
        kin = knp.G1NumpyKinematics().compute_state(Q)
        z_floor = float(kin.z_floor_in_g_torso)
        box_w = np.array([1.00, 0.0, 0.14], dtype=np.float64)

        def torso_pose(tx: float, ty: float = 0.0) -> np.ndarray:
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [tx, ty, -z_floor]
            return T

        fsm = app.BoxPoseFusionFSM(
            box_rest_z_m=0.14,
            max_vision_dropout_steps=20,
            camera_intr=intr,
            T_torso_from_opt=T_t_c,
            near_approach_max_dist_xy_m=0.72,
            near_approach_dropout_steps=125,
            near_approach_border_margin_px=24.0,
            near_approach_entry_dropout_steps=4,
        )

        # 1) Initial visible lock at x=0.90 m in front of torso
        T0 = torso_pose(0.10, 0.0)
        det_ok = dbp.BoxDetectionResult(
            valid=True,
            obj_pos_b=box_w - T0[:3, 3],
            obj_quat_b=IDENTITY.copy(),
            obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
            confidence=0.95,
            num_cluster_points=120,
            mode="top_rect",
            R_g_torso_at_capture=kin.R_g_torso.copy(),
        )
        for _ in range(3):
            out = fsm.update(
                vision_det=det_ok,
                has_new_vision_frame=True,
                kin=kin,
                contact_intent=0.0,
                T_W_torso=T0,
            )
        self.assertEqual(out.state, "VISION_TRACK")

        # 2) Walk close so box drops below Gemini 335 35-deg bottom FOV (matches screenshot: +0.45, -0.20)
        T_near = torso_pose(0.55, 0.20)
        det_miss = dbp.BoxDetectionResult(
            valid=False,
            obj_pos_b=np.zeros(3),
            obj_quat_b=IDENTITY.copy(),
            obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
            confidence=0.0,
            num_cluster_points=0,
            mode="none",
        )
        for _ in range(50):
            out = fsm.update(
                vision_det=det_miss,
                has_new_vision_frame=True,
                kin=kin,
                contact_intent=0.0,
                T_W_torso=T_near,
            )
        self.assertEqual(out.state, "NEAR_APPROACH_HOLD")
        self.assertFalse(out.vision_lost_timeout)
        np.testing.assert_allclose(out.tracker_obj_pos_b, box_w - T_near[:3, 3], atol=0.01)

        # 3) Clamping while inside NEAR_APPROACH_HOLD transitions straight to BLIND_FK_LOCK
        kin_clamp = SimpleNamespace(
            R_g_torso=kin.R_g_torso,
            z_floor_in_g_torso=kin.z_floor_in_g_torso,
            palm_box_pos_b=box_w - T_near[:3, 3],
            palm_box_quat_b=IDENTITY.copy(),
            palm_span_m=0.33,
        )
        out_fk = fsm.update(
            vision_det=det_miss,
            has_new_vision_frame=True,
            kin=kin_clamp,
            contact_intent=1.0,
            T_W_torso=T_near,
        )
        self.assertEqual(out_fk.state, "BLIND_FK_LOCK")
        self.assertFalse(out_fk.vision_lost_timeout)

        # Release back & re-enter NEAR_APPROACH_HOLD, then verify frozen camera still trips timeout
        fsm.reset(init_pos_b=box_w - T0[:3, 3], init_quat_b=IDENTITY, ref_forward_quat_b=IDENTITY)
        for _ in range(3):
            fsm.update(vision_det=det_ok, has_new_vision_frame=True, kin=kin, contact_intent=0.0, T_W_torso=T0)
        for _ in range(5):
            out = fsm.update(vision_det=det_miss, has_new_vision_frame=True, kin=kin, contact_intent=0.0, T_W_torso=T_near)
        self.assertEqual(out.state, "NEAR_APPROACH_HOLD")
        for _ in range(20):
            out = fsm.update(vision_det=None, has_new_vision_frame=False, kin=kin, contact_intent=0.0, T_W_torso=T_near)
        self.assertTrue(out.vision_lost_timeout)

        # 4) Exceeding near_approach_dropout_steps trips timeout
        fsm.reset(init_pos_b=box_w - T0[:3, 3], init_quat_b=IDENTITY, ref_forward_quat_b=IDENTITY)
        for _ in range(3):
            fsm.update(vision_det=det_ok, has_new_vision_frame=True, kin=kin, contact_intent=0.0, T_W_torso=T0)
        for _ in range(126):
            out = fsm.update(vision_det=det_miss, has_new_vision_frame=True, kin=kin, contact_intent=0.0, T_W_torso=T_near)
        self.assertEqual(out.state, "NEAR_APPROACH_HOLD")
        self.assertTrue(out.vision_lost_timeout)

        # 5) Backing away into open FOV without detection exits NEAR_APPROACH_HOLD and trips strict timeout
        fsm.reset(init_pos_b=box_w - T0[:3, 3], init_quat_b=IDENTITY, ref_forward_quat_b=IDENTITY)
        for _ in range(3):
            fsm.update(vision_det=det_ok, has_new_vision_frame=True, kin=kin, contact_intent=0.0, T_W_torso=T0)
        for _ in range(10):
            out = fsm.update(vision_det=det_miss, has_new_vision_frame=True, kin=kin, contact_intent=0.0, T_W_torso=T_near)
        self.assertEqual(out.state, "NEAR_APPROACH_HOLD")
        T_far = torso_pose(0.0, 0.0)  # box at x=+1.0 m, squarely inside open FOV
        for _ in range(12):
            out = fsm.update(vision_det=det_miss, has_new_vision_frame=True, kin=kin, contact_intent=0.0, T_W_torso=T_far)
        self.assertEqual(out.state, "VISION_TRACK")
        self.assertTrue(out.vision_lost_timeout)

        # 6) Regaining 2 valid frames inside NEAR_APPROACH_HOLD returns cleanly to VISION_TRACK
        fsm.reset(init_pos_b=box_w - T0[:3, 3], init_quat_b=IDENTITY, ref_forward_quat_b=IDENTITY)
        for _ in range(3):
            fsm.update(vision_det=det_ok, has_new_vision_frame=True, kin=kin, contact_intent=0.0, T_W_torso=T0)
        for _ in range(6):
            out = fsm.update(vision_det=det_miss, has_new_vision_frame=True, kin=kin, contact_intent=0.0, T_W_torso=T_near)
        self.assertEqual(out.state, "NEAR_APPROACH_HOLD")
        det_re = dbp.BoxDetectionResult(
            valid=True,
            obj_pos_b=box_w - T_near[:3, 3],
            obj_quat_b=IDENTITY.copy(),
            obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
            confidence=0.92,
            num_cluster_points=100,
            mode="top_rect",
            R_g_torso_at_capture=kin.R_g_torso.copy(),
        )
        for _ in range(2):
            out = fsm.update(vision_det=det_re, has_new_vision_frame=True, kin=kin, contact_intent=0.0, T_W_torso=T_near)
        self.assertEqual(out.state, "VISION_TRACK")
        self.assertFalse(out.vision_lost_timeout)

    def test_lio_invalid_packets(self):
        for t, p, q in [
            (np.nan, Q[:3], IDENTITY),
            (1.0, Q[:3] + np.nan, IDENTITY),
            (1.0, Q[:3], Q[:4]),
        ]:
            self.assertIsNone(
                lio.unpack_lio_udp_packet(lio.pack_lio_udp_packet(t, p, q))
            )

    def test_imu_origin_conversion(self):
        np.testing.assert_allclose(
            lio.lidar_origin(Q[:3], IDENTITY, "imu"), lio.LIVOX_MID360_EXT_T_IMU
        )
        np.testing.assert_allclose(lio.lidar_origin(Q[:3], IDENTITY, "lidar"), Q[:3])

    def test_older_lio_is_ignored(self):
        packets = [
            lio.pack_lio_udp_packet(t, Q[:3], IDENTITY) for t in (20.0, 19.0, 20.0)
        ]
        sock = Mock()
        sock.recvfrom.side_effect = [(p, None) for p in packets] + [BlockingIOError()]
        self.assertIsNone(app.read_new_lio(sock, 20.0))

    def test_ros2_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = lio.emit_g1_fastlio_config_yaml(
                Path(tmp) / "test.yaml", ros_version="ros2"
            )
            params = yaml.safe_load(path.read_text(encoding="utf8"))["/**"][
                "ros__parameters"
            ]
            self.assertEqual(params["preprocess"]["blind"], 0.65)
            self.assertEqual(params["preprocess"]["timestamp_unit"], 3)
            self.assertEqual(params["preprocess"]["scan_rate"], 10)
            self.assertFalse(params["pcd_save"]["pcd_save_en"])
        with patch.object(sys, "argv", ["fastlio_udp_bridge.py"]):
            self.assertEqual(lio._parse_args().odom_frame, "imu")

    def test_remote_l2_b_and_motor_fault_decode(self):
        raw_l2b = bytes([0x55, 0x51, 0x20, 0x02]) + bytes(36)
        self.assertEqual(app.decode_remote_mask(raw_l2b) & app.REMOTE_L2_B_MASK, app.REMOTE_L2_B_MASK)
        self.assertEqual(app.decode_remote_mask(bytes([0x00, 0x00, 0x20, 0x02])), -1)
        motors = [SimpleNamespace(motorstate=0) for _ in range(29)]
        motors[4].motorstate = 0x400
        self.assertEqual(app.extract_motor_fault_indices(motors, 29), [4])

    def test_userctrl_7110_standby_before_switch_and_passive_restore(self):
        events = []

        class FakeSub:
            def __init__(self, topic, msg_type):
                self.topic = topic

            def Init(self, cb, depth):
                events.append(("sub", self.topic))

        class FakePub:
            def __init__(self, topic, msg_type):
                self.topic = topic

            def Init(self):
                events.append(("pub_init", self.topic))

            def Write(self, cmd):
                events.append(("pub_write", float(cmd.motor_cmd[0].kp)))
                return True

        class FakeLoco:
            def SetTimeout(self, t):
                pass

            def Init(self):
                events.append(("loco_init",))

            def _Call(self, api_id, body):
                events.append(("loco_call", int(api_id)))
                if api_id == 7001:
                    return (0, '{"data":1000}')
                return (0, "{}")

            def SwitchToInternalCtrl(self, mode):
                events.append(("switch_passive",))
                return 0

        fake_cmd = lambda: SimpleNamespace(
            mode_pr=0,
            mode_machine=5,
            crc=0,
            motor_cmd=[SimpleNamespace(mode=0, q=0.0, dq=0.0, kp=0.0, kd=0.0, tau=0.0) for _ in range(29)],
        )
        fake_crc = lambda: SimpleNamespace(Crc=lambda _c: 0)
        fake_mods = {
            "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": SimpleNamespace(MotionSwitcherClient=Mock),
            "unitree_sdk2py.core.channel": SimpleNamespace(ChannelPublisher=FakePub, ChannelSubscriber=FakeSub),
            "unitree_sdk2py.idl.default": SimpleNamespace(unitree_hg_msg_dds__LowCmd_=fake_cmd),
            "unitree_sdk2py.idl.unitree_hg.msg.dds_": SimpleNamespace(LowCmd_=object),
            "unitree_sdk2py.utils.crc": SimpleNamespace(CRC=fake_crc),
            "unitree_sdk2py.g1.loco.g1_loco_client": SimpleNamespace(LocoClient=FakeLoco),
            "unitree_sdk2py.g1.loco.g1_loco_api": SimpleNamespace(InternalFsmMode=SimpleNamespace(PASSIVE=1)),
        }
        bridge = app.UnitreeG1LowLevelBridge(dry_run=False, lowcmd_protocol="userctrl_7110", tx_hz=100.0)
        bridge._lowstate_connected = True
        with patch.dict(sys.modules, fake_mods):
            bridge.activate_lowcmd(release_motion_switcher=True)
            try:
                pub_write_idx = next(i for i, e in enumerate(events) if e[0] == "pub_write")
                call_7110_idx = next(i for i, e in enumerate(events) if e == ("loco_call", 7110))
                self.assertLess(pub_write_idx, call_7110_idx, "Standby damping must stream BEFORE API 7110")
                self.assertEqual(events[pub_write_idx][1], 0.0)
            finally:
                bridge.enter_damping_and_hold(0.01)
                bridge.stop()
        self.assertIn(("switch_passive",), events)

    def test_gemini335_calibration_snapshot_and_pack_lf(self):
        import base64
        import cv2
        import math
        from scripts.sim2real import depth_box_perception as dbp
        from scripts.sim2real import kinematics_np as knp
        from scripts.sim2real import pack_g1_runner as pgr

        T = knp.T_TORSO_GEMINI335_COLOR
        R = T[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)
        np.testing.assert_allclose(T[:3, 3], [0.101633, 0.0, 0.402900], atol=1e-6)

        intr = dbp.DepthIntrinsics.for_gemini335(640, 480, aligned_to_color=True)
        self.assertAlmostEqual(intr.fx, 459.826782, places=5)
        self.assertAlmostEqual(intr.cy, 239.922607, places=5)
        with self.assertRaises(ValueError):
            dbp.DepthIntrinsics.for_gemini335(424, 240)

        # Undistort table sanity check
        m1, m2 = dbp.build_undistort_maps(intr, knp.GEMINI335_COLOR_DIST_COEFFS)
        rgb = np.full((480, 640, 3), 128, dtype=np.uint8)
        self.assertEqual(dbp.undistort_rgb(rgb, m1, m2).shape, (480, 640, 3))

        # Decode service snapshot payload (16-bit PNG depth in mm + JPEG RGB)
        dep_mm = np.full((480, 640), 750, dtype=np.uint16)
        ok_p, enc_p = cv2.imencode(".png", dep_mm)
        ok_j, enc_j = cv2.imencode(".jpg", rgb)
        self.assertTrue(ok_p and ok_j)
        payload = {
            "head_depth_png": base64.b64encode(enc_p.tobytes()).decode("ascii"),
            "head_color_jpg": base64.b64encode(enc_j.tobytes()).decode("ascii"),
            "head_stamp_sec": 123.45,
        }
        dep_m, rgb_out, stamp = app.decode_service_snapshot(payload, depth_scale_m=0.001)
        self.assertEqual(dep_m.shape, (480, 640))
        np.testing.assert_allclose(dep_m[10, 10], 0.75, atol=1e-4)
        self.assertEqual(rgb_out.shape, (480, 640, 3))
        self.assertAlmostEqual(stamp, 123.45, places=6)

        # Ground-plane extrinsic check with Gemini 335 calibrated matrix
        kin = knp.G1NumpyKinematics().compute_state(Q)
        T_t_c = knp.build_camera_optical_to_torso("gemini335")
        vs, us = np.meshgrid(np.arange(480, dtype=np.float64), np.arange(640, dtype=np.float64), indexing="ij")
        rays_c = np.stack([(us - intr.cx) / intr.fx, (vs - intr.cy) / intr.fy, np.ones_like(us)], axis=-1)
        rays_gt = rays_c @ (kin.R_g_torso @ T_t_c[:3, :3]).T
        cam_gt = kin.R_g_torso @ T_t_c[:3, 3]
        dz = rays_gt[..., 2]
        valid = dz < -1e-3
        d_raw = np.where(valid, (kin.z_floor_in_g_torso - cam_gt[2]) / np.where(valid, dz, -1.0), 0.0)
        syn_dep = np.where(valid & (d_raw >= 0.45) & (d_raw <= 2.1), d_raw, 0.0)
        rep = dbp.calibrate_d435_from_ground_plane(syn_dep, intr, kin, T_t_c)
        self.assertTrue(rep.valid)
        self.assertLess(rep.tilt_error_deg, 0.1)
        self.assertLess(abs(rep.height_error_m), 0.01)

        # Verify LF-only .sha256 sidecar writer pattern
        with tempfile.TemporaryDirectory() as td:
            out_tar = Path(td) / "test_bundle.tar.gz"
            pgr.build_runner_tarball(out_tar)
            sha_bytes = out_tar.with_name(out_tar.name + ".sha256").read_bytes()
            self.assertNotIn(b"\r", sha_bytes)
            self.assertTrue(sha_bytes.endswith(b"  test_bundle.tar.gz\n"))
            self.assertGreater(math.isfinite(out_tar.stat().st_size), 0)

    def test_gemini335_frustum_clip_and_diagnostics(self):
        import base64
        import cv2
        from scripts.sim2real import depth_box_perception as dbp
        from scripts.sim2real import kinematics_np as knp
        from scripts.sim2real import orin_check

        intr = dbp.DepthIntrinsics.for_gemini335(640, 480, aligned_to_color=True)
        T_t_c = knp.build_camera_optical_to_torso("gemini335")
        kin = knp.G1NumpyKinematics().compute_state(Q)
        est = dbp.DepthBoxEstimator(box_dims_xyz=(0.34, 0.30, 0.28), T_torso_from_opt=T_t_c, stride=3)

        # (a) Bottom-frustum-clipped boxes (x < 0.72 m) must keep XY error < 2.5 cm when tracking
        for bx, by, yaw_deg in ((0.55, 0.0, 0.0), (0.62, 0.0, 0.0), (0.62, 0.05, 20.0)):
            dep = orin_check._ray_trace_gemini335_box_depth(intr, kin, T_t_c, (bx, by), math.radians(yaw_deg))
            gt_gt = np.array([bx, by, kin.z_floor_in_g_torso + 0.14], dtype=np.float64)
            gt_b = kin.R_g_torso.T @ gt_gt
            det = est.detect(dep, intr, kin, prev_obj_pos_b=gt_b)
            self.assertTrue(det.valid)
            det_gt = kin.R_g_torso @ det.obj_pos_b
            self.assertLess(float(np.linalg.norm(det_gt[:2] - gt_gt[:2])), 0.025)

        # (b) Near-field lens obstruction is diagnosed even on early return
        occ_dep = np.full((480, 640), 0.18, dtype=np.float32)
        rep = dbp.calibrate_d435_from_ground_plane(occ_dep, intr, kin, T_t_c)
        self.assertFalse(rep.valid)
        self.assertTrue(rep.near_occlusion_detected)
        self.assertLess(rep.depth_p05_m, 0.35)

        # (c) Service snapshot resolution auto-adaptation (640x480 -> 848x480) + undistortion
        dep_848 = np.full((480, 848), 750, dtype=np.uint16)
        rgb_848 = np.full((480, 848, 3), 128, dtype=np.uint8)
        ok_p, enc_p = cv2.imencode(".png", dep_848)
        ok_j, enc_j = cv2.imencode(".jpg", rgb_848)
        self.assertTrue(ok_p and ok_j)
        payload = {
            "head_depth_png": base64.b64encode(enc_p.tobytes()).decode("ascii"),
            "head_color_jpg": base64.b64encode(enc_j.tobytes()).decode("ascii"),
            "head_stamp_sec": 456.78,
            "rgb_undistorted": False,
        }
        cam = app.RealSenseDepthThread(
            width=640,
            height=480,
            camera_type="gemini335",
            camera_source="service",
            snapshot_fetcher=lambda _t: payload,
        )
        cam.start()
        try:
            self.assertTrue(cam._frame_ready.wait(timeout=2.0))
            self.assertEqual(cam.active_backend, "gemini335_service")
            self.assertEqual(cam.intr.width, 848)
            self.assertAlmostEqual(cam.intr.cx, 425.798218, places=3)
        finally:
            cam.stop()

        # (d) userctrl_7110 zero-gap standby damping handoff into send_command()
        bridge = app.UnitreeG1LowLevelBridge("lo", dry_run=True)
        bridge._standby_damping = True
        bridge._cmd_armed = True
        bridge._last_cmd_refresh_sec = time.monotonic() - 0.2
        bridge.send_command(np.zeros(29), np.full(29, 20.0), np.full(29, 1.0))
        self.assertFalse(bridge._standby_damping)
        self.assertFalse(bridge._damping_latched)
        self.assertEqual(bridge.fault_reason, "")
        self.assertGreater(bridge.tx_packet_count, 0)

        # (e) orin_check Gemini 335 10-frame depth screen
        res = orin_check.benchmark_gemini335_depth()
        self.assertEqual(res["frames"], 10)
        self.assertEqual(res["invalid_indices"], [])
        self.assertLess(res["max_pos_err_m"], 0.03)
        self.assertTrue(res["passed"])


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.obs = app.RuntimeObservation(
            Q[:3],
            G,
            Q,
            Q,
            Q[:3],
            Q[:6],
            Q[:3],
            IDENTITY,
            Q[:3],
            IDENTITY,
            0.75,
            0.04,
            0.14,
            0.0,
            0.8,
        )
        self.plan = np.zeros((1, 36, 36), np.float32)
        self.plan[:, :, 29] = 0.25
        self.rt = app.PolicyRuntime(
            app.RuntimeConfig(),
            policy_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES,
            default_joint_pos_pol=Q,
            action_scale_pol=Q + 1,
            tracker_infer_fn=lambda _: Q,
            generator_infer_fn=lambda *_: self.plan,
        )
        self.rt.reset(self.obs)
        self.pending = []

        def submit(fn, buf, seed):
            future = Future()
            self.pending.append((self.rt.step_count, future))
            return future

        self.pool = SimpleNamespace(submit=submit)

    def test_off_target_drop_stops_replanning_and_cannot_complete_task(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        self.obs.obj_z_m = 0.23
        for _ in range(6):
            self.rt.current_cmd_36_bfs[35] = 1.0
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.obs.obj_z_m = 0.14
        for _ in range(self.rt.cfg.settle_latch_frames - 1):
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertFalse(self.rt.is_safe_standing)
        self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertTrue(self.rt.is_safe_standing)
        self.assertEqual(planner.error, "box_released_off_target")
        for _ in range(25):
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertFalse(self.pending)

    def test_single_height_spike_does_not_confirm_lift(self):
        self.obs.obj_z_m = 0.25
        self.rt.current_cmd_36_bfs[35] = 1.0
        self.rt.advance_after_step(self.obs, Q)
        self.obs.obj_z_m = 0.14
        for _ in range(12):
            self.rt.advance_after_step(self.obs, Q)
        self.assertFalse(self.rt.has_lifted_box)
        self.assertFalse(self.rt.is_safe_standing)

    def test_single_submission_per_period(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        for step in range(1, 56):
            if self.pending and step - self.pending[-1][0] == 3:
                self.pending[-1][1].set_result((self.plan, 0.06))
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertEqual([s for s, _ in self.pending], [20, 40])

    def test_worker_failure_or_malformed_plan_cannot_be_installed(self):
        for value in (RuntimeError("offline"), self.plan * np.nan, self.plan[:, :1]):
            planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
            planner.request(0, {}, 0)
            f = self.pending[-1][1]
            if isinstance(value, Exception):
                f.set_exception(value)
            else:
                f.set_result((value, 0.06))
            self.assertIsNone(planner.poll(1, 36))
            self.assertTrue(planner.error)

    def test_worker_over_budget_even_if_control_clock_lags(self):
        def submit(fn, obs, seed):
            f = Future()
            f.set_result(fn(obs, seed))
            return f

        planner = app.AsyncPlanner(
            SimpleNamespace(submit=submit), self.rt.generator_infer_fn, 4
        )
        with patch("scripts.sim2real.policy_runtime.time") as clock:
            clock.monotonic.side_effect = [1.0, 1.085, 1.086]
            planner.request(0, {}, 0)
            self.assertIsNone(planner.poll(4, 36))
            self.assertEqual(planner.error, "planner_timeout")

    def test_late_result_is_discarded(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        planner.request(0, {}, 0)
        f = self.pending[-1][1]
        self.assertIsNone(planner.poll(5, 36))
        f.set_result((self.plan, 0.06))
        self.assertIsNone(planner.poll(6, 36))
        self.assertEqual(planner.error, "planner_timeout")

    def test_stuck_worker_stops_before_plan_expires(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        for step in range(40):
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertTrue(self.rt.is_safe_standing)
        self.assertAlmostEqual(self.rt.current_cmd_36_pol[29], 0.0)


if __name__ == "__main__":
    unittest.main()
