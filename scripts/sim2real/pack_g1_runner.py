"""Package carrybox-v6 PPO Sim2Real runtime, configs, tests & ONNX exports for G1 PC2 (Orin NX)."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]

_RUNTIME_SCRIPTS: tuple[str, ...] = (
    "scripts/__init__.py",
    "scripts/sim2real/__init__.py",
    "scripts/sim2real/deploy_g1_onboard.py",
    "scripts/sim2real/depth_box_perception.py",
    "scripts/sim2real/fastlio_udp_bridge.py",
    "scripts/sim2real/generator_numpy_runtime.py",
    "scripts/sim2real/kinematics_np.py",
    "scripts/sim2real/orin_check.py",
    "scripts/sim2real/policy_runtime.py",
    "scripts/sim2real/pose_fusion_fsm.py",
    "scripts/sim2real/real_localization.py",
    "scripts/sim2real/real_test.py",
    "scripts/sim2real/safety_guard.py",
    "scripts/sim2real/yoloe_pickup.py",
)

_BOARD_TESTS: tuple[str, ...] = (
    "tests/test_depth_equivalence.py",
    "tests/test_onboard_faults.py",
    "tests/test_real_entry.py",
    "tests/test_yoloe_pickup.py",
)

_EXPORT_FILES: tuple[str, ...] = (
    "sim2real/exports/yoloe-11s-seg.onnx",
    "sim2real/exports/v6.0_onboard/build_trt85_engines.sh",
    "sim2real/exports/v6.0_onboard/tracker_510d.onnx",
    "sim2real/exports/v6.0_onboard/tracker_meta.json",
    "sim2real/exports/v6.0_onboard/generator_obs_encoder.onnx",
    "sim2real/exports/v6.0_onboard/generator_denoiser_step.onnx",
    "sim2real/exports/v6.0_onboard/generator_norm_cfg.npz",
    "sim2real/exports/v6.0_onboard/sim_depth.npz",
)

_EXTRA_FILES: tuple[str, ...] = (
    "run_real.sh",
    "docs/G1_REAL_STEPS.md",
    "docs/G1_YOLOE_PICKUP.md",
    "sim2real/configs/g1edu_u2_ppo_onboard.yaml",
    "sim2real/configs/g1edu_u2_v6_onboard.yaml",
)


def _git_revision(repo_root: Path) -> str:
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root, text=True
        ).strip()
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
        return f"branch={branch}\ncommit={sha}\ncreated_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
    except Exception:
        return f"created_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"


def build_runner_tarball(
    out_tar: Path,
    *,
    repo_root: Path = REPO_ROOT,
    bundle_prefix: str = "sugar-g1-runner",
) -> Path:
    all_rel = list(_EXTRA_FILES) + list(_RUNTIME_SCRIPTS) + list(_BOARD_TESTS) + list(_EXPORT_FILES)
    entries: list[tuple[str, bytes, int]] = []
    sha_lines: list[str] = []

    for rel in sorted(all_rel):
        src = repo_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Required bundle file missing: {src}")
        raw = src.read_bytes()
        is_sh = rel.endswith(".sh")
        if is_sh:
            raw = raw.replace(b"\r\n", b"\n")
        mode = 0o755 if is_sh else 0o644
        digest = hashlib.sha256(raw).hexdigest()
        sha_lines.append(f"{digest}  {rel}")
        entries.append((rel, raw, mode))

    rev_bytes = _git_revision(repo_root).encode("utf-8")
    rev_sha = hashlib.sha256(rev_bytes).hexdigest()
    sha_lines.append(f"{rev_sha}  REVISION.txt")
    sha_lines.sort(key=lambda s: s.split("  ", 1)[1])

    entries.append(("REVISION.txt", rev_bytes, 0o644))
    entries.append(("SHA256SUMS", ("\n".join(sha_lines) + "\n").encode("utf-8"), 0o644))

    out_tar = out_tar.resolve()
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    prefix = bundle_prefix.strip("/")

    with tarfile.open(out_tar, "w:gz") as tf:
        for rel, payload, mode in entries:
            ti = tarfile.TarInfo(name=f"{prefix}/{rel}")
            ti.size = len(payload)
            ti.mode = mode
            ti.mtime = int(time.time())
            tf.addfile(ti, io.BytesIO(payload))

    tar_sha = hashlib.sha256(out_tar.read_bytes()).hexdigest()
    sha_file = out_tar.with_name(out_tar.name + ".sha256")
    with sha_file.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{tar_sha}  {out_tar.name}\n")
    return out_tar


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Bundle carrybox-v6 Sim2Real runner & ONNX exports into a tar.gz.")
    p.add_argument("--out", type=Path, default=Path("sugar-g1-runner.tar.gz"))
    p.add_argument("--prefix", type=str, default="sugar-g1-runner")
    args = p.parse_args(argv)
    tar_path = build_runner_tarball(args.out, bundle_prefix=args.prefix)
    print(f"[PACK] Built {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB) + .sha256")


if __name__ == "__main__":
    main()
