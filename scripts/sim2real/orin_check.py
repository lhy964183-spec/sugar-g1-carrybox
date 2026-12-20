"""Orin offline screen. No hardware publishers, sensors or motion options."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from . import deploy_g1_onboard as app
from .real_test import ROOT, EXPORT, YOLO


def collect_host_warnings():
    """Non-destructive Orin NX host checks (`ISS-03` videohub_pc4, `ISS-06` clocks, `ISS-11` UDP)."""
    warnings = []
    try:
        ps = subprocess.run(["pgrep", "-af", "videohub_pc4"], capture_output=True, text=True, timeout=2)
        if ps.returncode == 0 and ps.stdout.strip():
            warnings.append("videohub_pc4 is running and may split D435i /dev/video nodes (ISS-03); stop it before vision.")
    except OSError:
        pass
    try:
        ps_srv = subprocess.run(["pgrep", "-af", "g1_onboard_server"], capture_output=True, text=True, timeout=2)
        if ps_srv.returncode == 0 and ps_srv.stdout.strip():
            warnings.append(
                "g1_onboard_server.py is running (~160% CPU); Gemini 335 should use service mode or stop server before real control."
            )
    except OSError:
        pass
    gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov_path.is_file():
        gov = gov_path.read_text(encoding="utf-8", errors="ignore").strip()
        if gov and gov != "performance":
            warnings.append(f"CPU governor is '{gov}' (ISS-06); run `sudo jetson_clocks` before real tests.")
    rmem_path = Path("/proc/sys/net/core/rmem_max")
    if rmem_path.is_file():
        try:
            rmem = int(rmem_path.read_text(encoding="utf-8").strip())
            if rmem < 8388608:
                warnings.append(f"net.core.rmem_max={rmem} < 8MB (ISS-11); set >=26214400 to prevent UDP drops.")
        except ValueError:
            pass
    dds_uri = os.environ.get("CYCLONEDDS_URI", "").strip()
    if dds_uri:
        xml_path = Path(dds_uri[7:] if dds_uri.startswith("file://") else dds_uri)
        if xml_path.is_file():
            txt = xml_path.read_text(encoding="utf-8", errors="ignore")
            if 'Id="any"' in txt or "Id='any'" in txt:
                warnings.append(
                    "CYCLONEDDS_URI contains Domain Id='any' (ISS-04); isolate ROS2 domain 42 and unset CYCLONEDDS_URI for Unitree control."
                )
    return warnings


def check(out):
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        raise SystemExit("check requires Linux aarch64 on the target Orin. For offline use: dry-hanging")
    if sys.version_info < (3, 8):
        raise SystemExit("Python 3.8+ required")
    for name in ("unitree_sdk2py", "onnxruntime", "tensorrt", "pycuda.driver"):
        if importlib.util.find_spec(name) is None:
            raise SystemExit(f"Missing {name} in the current environment")
    has_rs = importlib.util.find_spec("pyrealsense2") is not None
    has_ob = importlib.util.find_spec("pyorbbecsdk") is not None
    if not (has_rs or has_ob):
        raise SystemExit("Missing camera SDK (need pyorbbecsdk for Gemini 335 or pyrealsense2 for D435i)")
    import tensorrt as trt
    if not str(trt.__version__).startswith("8.5."):
        raise SystemExit("Check the board version. This deployment targets TensorRT 8.5.x")
    if (ROOT / "SHA256SUMS").is_file():
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=ROOT, check=True)
    for test in ("test_onboard_faults", "test_yoloe_pickup", "test_real_entry", "test_depth_equivalence"):
        print("Offline tests:", test)
        subprocess.run([sys.executable, "-B", str(ROOT / "tests" / (test + ".py"))],
                       stdout=subprocess.DEVNULL, check=True)
    app.CartonMasks(YOLO)
    if not (EXPORT / "sim_depth.npz").is_file():
        raise SystemExit("Use the deployment bundle with sim_depth.npz in the export directory")
    engines = [EXPORT / (name + "_fp16.engine") for name in ("generator_obs_encoder", "generator_denoiser_step")]
    if not all(e.is_file() and e.stat().st_size for e in engines):
        subprocess.run(["bash", str(EXPORT / "build_trt85_engines.sh")], check=True)
    if not all(e.is_file() and e.stat().st_size for e in engines):
        raise SystemExit("Incomplete TensorRT build. Rebuild in a fresh bundle.")
    report = {
        "tensorrt": str(trt.__version__),
        "camera_sdks": {"pyorbbecsdk": has_ob, "pyrealsense2": has_rs},
        "offline_screen_pass": False,
        "host_warnings": collect_host_warnings(),
    }
    for w in report["host_warnings"]:
        print("[HOST WARNING]", w)
    try:
        measure(out, report)
        if not all(report["checks"].values()):
            raise SystemExit("Offline budget or output check failed")
        report["offline_screen_pass"] = True
    finally:
        text = json.dumps(report, indent=2, allow_nan=False)
        (out / "orin_summary.json").write_text(text, encoding="utf-8")
        print(text)


def valid_depth_sample(det):
    """All 40 bundled frames contain a trackable visible box."""
    return (det is not None and det.valid and 0.35 <= det.confidence <= 1.0
            and np.isfinite(det.obj_pos_b).all() and np.isfinite(det.obj_quat_b).all())


def _ray_trace_gemini335_box_depth(
    intr,
    kin,
    T_t_c: np.ndarray,
    box_xy_gt: tuple[float, float],
    yaw_rad: float,
    box_dims_xyz: tuple[float, float, float] = (0.34, 0.30, 0.28),
) -> np.ndarray:
    """Deterministic optical-Z ray-AABB depth image for a grounded box + flat floor."""
    H, W = int(intr.height), int(intr.width)
    vs, us = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    rays_opt = np.stack([(us - intr.cx) / intr.fx, (vs - intr.cy) / intr.fy, np.ones_like(us)], axis=-1)
    R_gt_opt = kin.R_g_torso @ T_t_c[:3, :3]
    p_cam_gt = kin.R_g_torso @ T_t_c[:3, 3]
    rays_gt = rays_opt @ R_gt_opt.T

    # Floor plane z = z_floor_in_g_torso
    dz_gt = rays_gt[..., 2]
    floor_mask = dz_gt < -1e-4
    t_floor = np.where(floor_mask, (kin.z_floor_in_g_torso - p_cam_gt[2]) / np.where(floor_mask, dz_gt, -1.0), np.inf)
    dep = np.where(floor_mask & (t_floor >= 0.25) & (t_floor <= 2.40), t_floor, 0.0)

    # Box AABB slab intersection in box local frame
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    R_b_gt = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    center_gt = np.array([box_xy_gt[0], box_xy_gt[1], kin.z_floor_in_g_torso + 0.5 * box_dims_xyz[2]], dtype=np.float64)
    orig_b = R_b_gt @ (p_cam_gt - center_gt)
    dir_b = rays_gt @ R_b_gt.T
    half = 0.5 * np.asarray(box_dims_xyz, dtype=np.float64)

    t_lo = np.full((H, W), -np.inf, dtype=np.float64)
    t_hi = np.full((H, W), np.inf, dtype=np.float64)
    for ax in range(3):
        d = dir_b[..., ax]
        o = orig_b[ax]
        parallel = np.abs(d) < 1e-9
        outside_par = parallel & (abs(o) > half[ax])
        inv_d = np.where(parallel, 1.0, 1.0 / np.where(parallel, 1.0, d))
        t1 = (-half[ax] - o) * inv_d
        t2 = (half[ax] - o) * inv_d
        a_lo = np.where(parallel, -np.inf, np.minimum(t1, t2))
        a_hi = np.where(parallel, np.inf, np.maximum(t1, t2))
        t_lo = np.where(outside_par, np.inf, np.maximum(t_lo, a_lo))
        t_hi = np.where(outside_par, -np.inf, np.minimum(t_hi, a_hi))

    hit = (t_lo <= t_hi) & (t_lo >= 0.20) & (t_lo <= 2.40) & (t_lo < t_floor)
    dep = np.where(hit, t_lo, dep)
    return dep.astype(np.float32)


def benchmark_gemini335_depth() -> dict:
    """Deterministic 10-frame Gemini 335 (640x480 stride=3) accuracy & latency screen."""
    intr = app.DepthIntrinsics.for_gemini335(640, 480, aligned_to_color=True)
    T_t_c = app.build_camera_optical_to_torso("gemini335")
    est = app.DepthBoxEstimator(box_dims_xyz=(0.34, 0.30, 0.28), T_torso_from_opt=T_t_c, stride=3)
    kin = app.G1NumpyKinematics().compute_state(np.zeros(29, dtype=np.float64))
    z_c = kin.z_floor_in_g_torso + 0.14

    cases = [
        # Bottom-frustum-clipped tracking poses (x < 0.72 m)
        (0.55, 0.0, 0.0, True),
        (0.62, 0.05, np.deg2rad(20.0), True),
        (0.60, -0.06, np.deg2rad(-25.0), True),
        (0.65, 0.0, 0.0, True),
        # Unclipped startup / mid-range poses (prev_obj_pos_b=None)
        (0.78, 0.0, 0.0, False),
        (0.85, 0.0, 0.0, False),
        (0.95, 0.10, np.deg2rad(30.0), False),
        (1.10, -0.12, np.deg2rad(-35.0), False),
        (1.25, 0.0, 0.0, False),
        (1.45, 0.05, np.deg2rad(15.0), False),
    ]
    # Precompute synthetic depth images outside timer so timing measures estimator only
    imgs = [_ray_trace_gemini335_box_depth(intr, kin, T_t_c, (bx, by), yaw) for bx, by, yaw, _ in cases]
    # Warm up estimator once
    est.detect(imgs[5], intr, kin, prev_obj_pos_b=None)

    times_ms = []
    errs_m = []
    invalid = []
    for idx, ((bx, by, _, use_prior), dep) in enumerate(zip(cases, imgs)):
        gt_gt = np.array([bx, by, z_c], dtype=np.float64)
        gt_b = kin.R_g_torso.T @ gt_gt
        prior = gt_b if use_prior else None
        t0 = time.perf_counter()
        det = est.detect(dep, intr, kin, prev_obj_pos_b=prior)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        if not valid_depth_sample(det):
            invalid.append(idx)
            errs_m.append(999.0)
        else:
            errs_m.append(float(np.linalg.norm(det.obj_pos_b - gt_b)))
    med_ms = float(np.median(times_ms))
    max_ms = float(max(times_ms))
    max_err = float(max(errs_m))
    return {
        "frames": len(cases),
        "invalid_indices": invalid,
        "median_ms": med_ms,
        "max_ms": max_ms,
        "max_pos_err_m": max_err,
        "passed": (not invalid) and (max_ms < 12.0) and (max_err < 0.03),
    }


def measure(out, report):
    export = EXPORT
    meta, tracker, gen, _ = app.build_inference_backends(export, None, None, True)
    tracker_obs = np.zeros((1, 510), dtype=np.float32)
    times = []
    for _ in range(500):
        start = time.perf_counter()
        y = tracker(tracker_obs)
        times.append((time.perf_counter() - start) * 1000)
        if not np.isfinite(y).all():
            raise RuntimeError("Invalid tracker output")
    report["tracker_dummy_p99_ms"] = float(np.percentile(times, 99))
    enc, den = app._load_onnxruntime_generator_fns(
        export / "generator_obs_encoder.onnx", export / "generator_denoiser_step.onnx"
    )
    ref = app.NumpyDDIMGeneratorRuntime(
        export / "generator_norm_cfg.npz", encode_fn=enc, denoise_step_fn=den
    )

    def v(x):
        return np.asarray(x, np.float32).reshape(1, 1, -1)

    max_err = 0.0
    times = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(gen.worker_warmup).result(timeout=30)
        for k, p in enumerate(
            ([0.55, 0.0, -0.63], [0.4, 0.05, -0.1], [0.5, -0.08, -0.58])
        ):
            obs = dict(
                obj_pos_b=v(p),
                obj_ori_b=v([1, 0, 0, 0]),
                joint_pos=v(meta["default_joint_pos"]),
                project_gravity=v([0, 0, -1]),
                target_obj_pos_b=v([1.25, 0, -0.63]),
                target_obj_ori_b=v([1, 0, 0, 0]),
                last_command=v(np.zeros(36)),
            )
            pred = pool.submit(gen, obs, 42 + k).result(timeout=30)
            ref_pred = ref.predict(obs, seed=42 + k)
            if (
                pred.shape != (1, 36, 36)
                or not np.isfinite(pred).all()
                or not np.isfinite(ref_pred).all()
            ):
                raise RuntimeError("Invalid plan")
            max_err = max(max_err, float(np.max(abs(pred - ref_pred))))
        for _ in range(30):
            times.append(pool.submit(gen.worker_warmup).result(timeout=30) * 1000)
    report["plan_max_abs_error_3_probes"] = max_err
    report["generator_dummy_max_ms"] = max(times)
    cam = app.RealSenseDepthThread(
        width=424, height=240, fps=30, box_estimator=app.DepthBoxEstimator()
    )
    kin = app.G1NumpyKinematics()
    depths = []
    invalid = []
    with np.load(export / "sim_depth.npz", allow_pickle=False) as samples:
        for i, (img, q, quat, hint) in enumerate(
            zip(*(samples[n] for n in ("depth", "q", "quat", "hint")))
        ):
            state = kin.compute_state(q, pelvis_quat_wxyz=quat)
            cam.update_kinematics(state, prev_obj_pos_b=hint if i >= 3 else None)
            if not valid_depth_sample(cam.process_frame_once(img)):
                invalid.append(i)
            depths.append(cam.read_latest_detection()[2])
    report["synthetic_depth_frames"] = len(depths)
    report["synthetic_depth_invalid_indices"] = invalid
    report["synthetic_depth_median_ms"] = float(np.median(depths))
    report["synthetic_depth_p99_ms"] = float(np.percentile(depths, 99))
    report["synthetic_depth_max_ms"] = float(max(depths))
    g335 = benchmark_gemini335_depth()
    report["gemini335_depth_frames"] = int(g335["frames"])
    report["gemini335_depth_invalid_indices"] = list(g335["invalid_indices"])
    report["gemini335_depth_median_ms"] = float(g335["median_ms"])
    report["gemini335_depth_max_ms"] = float(g335["max_ms"])
    report["gemini335_depth_max_pos_err_m"] = float(g335["max_pos_err_m"])

    logfile = out / "dry_auto.npz"
    app.main(["--dry_run", "--level", "4_autonomous", "--max_steps", "200", "--log_out", str(logfile)])
    with np.load(logfile, allow_pickle=False) as data:
        report.update(fault_reason=str(data["fault_reason"]), ticks=int(data["t"].size),
                      loop_compute_p99_ms=float(np.percentile(data["loop_dt_ms"], 99)),
                      plans_delivered=int(data["planner_delivery_ms"].size),
                      max_worker_ms=float(max(data["planner_worker_ms"], default=0.0)),
                      active_frames=int(np.sum(data["fsm_state"] == "VISION_TRACK")))
    checks = {
        "tracker": report["tracker_dummy_p99_ms"] < 3.5,
        "generator": max(times) < 80 and report["max_worker_ms"] < 80,
        "trajectory": max_err < 0.005,
        "depth": len(depths) == 40 and not invalid and all(0 < dt < 12 for dt in depths),
        "gemini335_depth": bool(g335["passed"]),
        "loop": report["loop_compute_p99_ms"] < 5,
        "dry_run": report["ticks"] == 200
        and not report["fault_reason"]
        and report["plans_delivered"] >= 2
        and report["active_frames"] > 0,
    }
    report["checks"] = checks
