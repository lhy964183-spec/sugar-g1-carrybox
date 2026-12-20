"""Unit tests for CarryBoxUnified_v7 tri-alignment, balanced pose generation, and physics synthesis."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SUGAR_RL_SRC = _REPO_ROOT / "source" / "sugar_rl"
_SCRIPTS_RL = _REPO_ROOT / "scripts" / "sugar_rl"
_SCRIPTS_MJ = _REPO_ROOT / "scripts" / "mujoco"
for _p in (str(_REPO_ROOT), str(_SUGAR_RL_SRC), str(_SCRIPTS_RL), str(_SCRIPTS_MJ)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_carrybox_v7_dataset import check_palm_collider_tri_alignment  # noqa: E402
from build_carrybox_v7_dataset import (  # noqa: E402
    _compute_pose_distribution_stats,
    generate_v7_gap_fill_poses,
    stratified_split_poses_v7,
)
from sugar_rl.dynamimic.names import BoxSpec, CTRL_DT, JOINT_SDK_NAMES, NUM_JOINTS  # noqa: E402
from sugar_rl.dynamimic.retarget import synthesize_sugar_posed_carrybox_clip  # noqa: E402
from sugar_rl.mujoco_verify.scene_builder import build_carrybox_mjcf_xml  # noqa: E402
from sugar_rl.mujoco_verify.sim_runner import _extract_substep_contacts  # noqa: E402


class TestCarryBoxV7Dataset(unittest.TestCase):
    def test_palm_collider_tri_alignment(self) -> None:
        res = check_palm_collider_tri_alignment()
        self.assertTrue(res["aligned"], f"Tri-alignment failed: {res}")
        self.assertAlmostEqual(res["fk_default_palm_offset_y_m"], -0.0350, places=4)
        self.assertAlmostEqual(res["urdf_wrist_y_m"], -0.0350, places=4)
        self.assertAlmostEqual(res["mujoco_palm_wrist_y_m"], -0.0350, places=4)
        self.assertAlmostEqual(res["mujoco_fingers_wrist_y_m"], -0.0350, places=4)

    def test_v7_gap_fill_and_disjoint_stratified_split(self) -> None:
        spec = BoxSpec.default_carrybox()
        v6_pose_path = _REPO_ROOT / "configs" / "sugar_carrybox_v6_poses.json"
        if v6_pose_path.is_file():
            orig = [{**p, "stratum": "sugar_orig"} for p in json.loads(v6_pose_path.read_text(encoding="utf-8"))["poses"]]
        else:
            orig = []
        gap = generate_v7_gap_fill_poses(spec, seed=2027)
        self.assertEqual(len(gap), 102)
        if orig:
            all_poses = orig + gap
            self.assertEqual(len(all_poses), 200)
            splits = stratified_split_poses_v7(all_poses, seed=2027)
            self.assertEqual(len(splits["train"]), 160)
            self.assertEqual(len(splits["val"]), 20)
            self.assertEqual(len(splits["test"]), 20)

            p_tr = {p["source_clip"] for p in splits["train"]}
            p_va = {p["source_clip"] for p in splits["val"]}
            p_te = {p["source_clip"] for p in splits["test"]}
            self.assertFalse(p_tr & p_va)
            self.assertFalse(p_tr & p_te)
            self.assertFalse(p_va & p_te)

            st_all = _compute_pose_distribution_stats(all_poses)
            st_tr = _compute_pose_distribution_stats(splits["train"])
            st_va = _compute_pose_distribution_stats(splits["val"])
            st_te = _compute_pose_distribution_stats(splits["test"])
            self.assertGreaterEqual(st_all["forward_carry_pct"], 40.0)
            self.assertGreaterEqual(st_all["straight_forward_30deg_pct"], 15.0)
            self.assertGreaterEqual(st_all["safe_initial_workspace_pct"], 30.0)
            self.assertGreaterEqual(st_all["gemini335_fov_pct"], 55.0)
            self.assertGreaterEqual(st_all["near_approach_050_100_pct"], 22.0)
            self.assertGreaterEqual(st_all["short_carry_lt075_pct"], 14.0)
            self.assertLessEqual(abs(st_tr["forward_carry_pct"] - st_va["forward_carry_pct"]), 12.0)
            self.assertLessEqual(abs(st_tr["forward_carry_pct"] - st_te["forward_carry_pct"]), 12.0)

    def test_v7_edge_case_synthesis_and_continuous_contact(self) -> None:
        import mujoco

        spec = BoxSpec.default_carrybox()
        xml = build_carrybox_mjcf_xml(
            spec,
            box_start_pos=(0.0, 0.0, spec.half_extents[2]),
            target_pos=(1.0, 0.0, spec.half_extents[2]),
            target_quat=(1.0, 0.0, 0.0, 0.0),
            robot_start_pos=(0.0, 0.0, 0.728),
            render_quality="fast",
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        bq_adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "carry_box_free")])
        rob_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
        if rob_jid < 0:
            rob_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot_root_free")
        rq_adr = int(m.jnt_qposadr[rob_jid])
        jq = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in JOINT_SDK_NAMES]
        c_bids = {
            b: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
            for b in ("carry_box", "left_ankle_roll_link", "right_ankle_roll_link", "left_rubber_hand", "right_rubber_hand")
        }

        cases = [
            ("short_fwd", (0.0, 0.0), 0.0, (0.65, 0.0), 0.0, (0.95, 0.0), 0.0),
            ("short_lat", (0.0, 0.0), 0.0, (0.75, 0.15), 0.15, (0.85, -0.18), -0.25),
            ("near_turn", (0.0, 0.0), 0.0, (0.64, 0.0), 0.0, (1.60, 0.30), 1.20),
        ]
        for name, r0, ry, b0, by, b1, ty in cases:
            sc = synthesize_sugar_posed_carrybox_clip(
                name,
                spec,
                robot_start_xy=r0,
                robot_start_yaw=ry,
                box_start_xy=b0,
                box_start_yaw=by,
                box_target_xy=b1,
                box_target_yaw=ty,
                clamp_preload_m=0.0115,
                n_init_stand=4,
                n_rest=12,
                n_stand=42,
                regime_name="sugar_v7",
                seed=42,
            )
            self.assertEqual(sc.feasible_ratio, 1.0)
            self.assertEqual(sc.metadata["regime"], "sugar_v7")
            jp = np.asarray(sc.joint_pos, dtype=np.float64)
            bp = np.asarray(sc.body_pos_w, dtype=np.float64)
            bq = np.asarray(sc.body_quat_w, dtype=np.float64)
            op = np.asarray(sc.obj_pos_w, dtype=np.float64)
            oq = np.asarray(sc.obj_quat_w, dtype=np.float64)
            ph = np.asarray(sc.phase_ids, dtype=np.int32)

            knee_qdd = float(np.max(np.abs(np.diff(jp, 2, axis=0) / (CTRL_DT ** 2))[:, [3, 9]]))
            pelvis_z_dd = float(np.max(np.abs(np.diff(bp[:, 0, 2], 2) / (CTRL_DT ** 2))))
            self.assertLess(knee_qdd, 60.0)
            self.assertLess(pelvis_z_dd, 3.0)
            self.assertEqual(float(np.max(np.abs(np.asarray(sc.joint_vel[-10:])))), 0.0)

            min_f = 999.0
            fb_max = 0.0
            for t in range(len(jp)):
                d.qpos[rq_adr : rq_adr + 3] = bp[t, 0]
                d.qpos[rq_adr + 3 : rq_adr + 7] = bq[t, 0]
                for j in range(NUM_JOINTS):
                    d.qpos[jq[j]] = jp[t, j]
                d.qpos[bq_adr : bq_adr + 3] = op[t]
                d.qpos[bq_adr + 3 : bq_adr + 7] = oq[t]
                d.qvel[:] = 0.0
                mujoco.mj_forward(m, d)
                pf, fb, _ = _extract_substep_contacts(m, d, c_bids)
                fb_max = max(fb_max, fb)
                if int(ph[t]) in (2, 3, 4):
                    min_f = min(min_f, float(np.linalg.norm(pf[2])), float(np.linalg.norm(pf[3])))
            self.assertLess(fb_max, 1.0, f"{name}: forbid_box={fb_max}")
            self.assertGreaterEqual(min_f, 20.0, f"{name}: min_grip={min_f}")


if __name__ == "__main__":
    unittest.main()
