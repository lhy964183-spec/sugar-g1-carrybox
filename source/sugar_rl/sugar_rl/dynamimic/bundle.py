"""Offline verification bundle builder, SHA-256 validator & single-path model resolver.

Zero ``isaaclab``/``omni``/``torch`` dependencies so local Windows MuJoCo verification
scripts can inspect, validate, and resolve bundles purely offline.

Implements Section 5.4 & 7.2 of ``dynamimic_g1_carrybox_colab_mujoco_full_plan.md``:
- Standard bundle layout:
  ``bundle_manifest.json``, ``metadata/``, ``assets/``, ``references/``,
  ``ckpts/``, ``parity/``, ``logs/``, ``videos/``
- SHA-256 integrity checks across all bundled files
- Single-path ``resolve_model_input(path)`` supporting:
  1. Complete verification bundle directory (``bundle_manifest.json``)
  2. Reference trajectory directory (``robot_50hz.npz`` or ``data_*``)
  3. Individual checkpoint file (Refiner / Tracker / Generator)
- Strict mismatch refusal when Tracker or BoxSpec versions disagree (never silently
  falling back to an older Tracker when verifying a Generator checkpoint).
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sugar_rl.dynamimic.names import BoxSpec, sha256_file

BUNDLE_MANIFEST_FILENAME = "bundle_manifest.json"
BUNDLE_SUBDIRS = ("metadata", "assets", "references", "ckpts", "parity", "logs", "videos")


@dataclass
class ResolvedModelInput:
    """Resolved verification target from a single user-supplied ``MODEL_PATH``."""

    input_path: Path
    kind: str                                  # bundle | reference | refiner | tracker | generator
    box_spec_path: Path | None = None
    box_spec_sha256: str | None = None
    urdf_path: Path | None = None
    reference_dir: Path | None = None
    refiner_ckpt: Path | None = None
    tracker_ckpt: Path | None = None
    generator_ckpt: Path | None = None
    parity_dir: Path | None = None
    manifest: dict[str, Any] = field(default_factory=dict)

    def available_stages(self) -> list[str]:
        stages: list[str] = []
        if self.reference_dir is not None and self.reference_dir.exists():
            stages.append("reference")
        if self.refiner_ckpt is not None and self.refiner_ckpt.is_file():
            stages.append("refiner")
        if self.tracker_ckpt is not None and self.tracker_ckpt.is_file():
            stages.append("tracker")
        if self.generator_ckpt is not None and self.generator_ckpt.is_file():
            stages.append("generator")
        return stages


def _copy_if_exists(src: Path | None, dst: Path) -> Path | None:
    if src is None or not src.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    return dst


def _hash_tree(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != BUNDLE_MANIFEST_FILENAME:
            rel = p.relative_to(root).as_posix()
            hashes[rel] = sha256_file(p)
    return hashes


def create_verification_bundle(
    bundle_dir: str | Path,
    box_spec_path: str | Path,
    *,
    urdf_path: str | Path | None = None,
    reference_dir: str | Path | None = None,
    refiner_ckpt: str | Path | None = None,
    tracker_ckpt: str | Path | None = None,
    generator_ckpt: str | Path | None = None,
    wm_ckpt: str | Path | None = None,
    parity_files: dict[str, str | Path] | None = None,
    metadata_files: dict[str, str | Path] | None = None,
    log_files: dict[str, str | Path] | None = None,
    video_files: dict[str, str | Path] | None = None,
    run_id: str = "",
    git_commit: str = "",
    dataset_version: str = "v4",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a self-contained offline MuJoCo verification bundle with SHA-256 manifest."""
    root = Path(bundle_dir)
    root.mkdir(parents=True, exist_ok=True)
    for sub in BUNDLE_SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)

    box_spec_src = Path(box_spec_path)
    box_spec = BoxSpec.load(box_spec_src)
    dst_box_spec = root / "metadata" / "box_spec.json"
    _copy_if_exists(box_spec_src, dst_box_spec)

    artifacts: dict[str, str | None] = {
        "box_spec": "metadata/box_spec.json",
        "urdf": None,
        "references": None,
        "refiner_ckpt": None,
        "tracker_ckpt": None,
        "generator_ckpt": None,
        "wm_ckpt": None,
    }

    if urdf_path is not None:
        up = Path(urdf_path)
        if up.is_file():
            dst = root / "assets" / up.name
            _copy_if_exists(up, dst)
            artifacts["urdf"] = dst.relative_to(root).as_posix()

    if reference_dir is not None:
        rp = Path(reference_dir)
        if rp.exists():
            dst = root / "references" / rp.name
            _copy_if_exists(rp, dst)
            artifacts["references"] = dst.relative_to(root).as_posix()

    ckpt_map = {
        "refiner_ckpt": (refiner_ckpt, "refiner.pt"),
        "tracker_ckpt": (tracker_ckpt, "tracker.pt"),
        "generator_ckpt": (generator_ckpt, "generator.ckpt"),
        "wm_ckpt": (wm_ckpt, "wm_dynamimic.pt"),
    }
    for key, (src_opt, default_name) in ckpt_map.items():
        if src_opt is not None:
            sp = Path(src_opt)
            if sp.is_file():
                dst = root / "ckpts" / (sp.name if sp.suffix else default_name)
                _copy_if_exists(sp, dst)
                artifacts[key] = dst.relative_to(root).as_posix()

    for bucket, mapping in (
        ("parity", parity_files),
        ("metadata", metadata_files),
        ("logs", log_files),
        ("videos", video_files),
    ):
        if not mapping:
            continue
        for label, src_p in mapping.items():
            sp = Path(src_p)
            if sp.exists():
                dst = root / bucket / label
                _copy_if_exists(sp, dst)

    # Record paired tracker SHA for generator strict dependency validation
    tracker_sha = (
        sha256_file(root / artifacts["tracker_ckpt"])
        if artifacts["tracker_ckpt"] is not None
        else None
    )

    file_hashes = _hash_tree(root)
    manifest: dict[str, Any] = {
        "schema_version": "carrybox_verify_bundle_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": run_id or root.name,
        "git_commit": git_commit,
        "dataset_version": dataset_version,
        "box_spec_sha256": box_spec.sha256(),
        "tracker_sha256": tracker_sha,
        "artifacts": artifacts,
        "files_sha256": file_hashes,
        "extra": extra_meta or {},
    }
    manifest_path = root / BUNDLE_MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def validate_bundle_integrity(bundle_dir: str | Path) -> dict[str, Any]:
    """Verify every file listed in ``bundle_manifest.json`` against its recorded SHA-256."""
    root = Path(bundle_dir)
    manifest_path = root / BUNDLE_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {BUNDLE_MANIFEST_FILENAME} in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    missing: list[str] = []
    mismatched: list[dict[str, str]] = []
    checked = 0
    for rel, expected in manifest.get("files_sha256", {}).items():
        fp = root / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        actual = sha256_file(fp)
        checked += 1
        if actual != expected:
            mismatched.append({"file": rel, "expected": expected, "actual": actual})

    # Verify box_spec semantic SHA matches manifest
    box_spec_rel = manifest.get("artifacts", {}).get("box_spec")
    box_spec_ok = True
    if box_spec_rel:
        bs_path = root / box_spec_rel
        if bs_path.is_file():
            bs = BoxSpec.load(bs_path)
            if manifest.get("box_spec_sha256") and bs.sha256() != manifest["box_spec_sha256"]:
                box_spec_ok = False
                mismatched.append(
                    {
                        "file": f"{box_spec_rel}:semantic_sha256",
                        "expected": str(manifest["box_spec_sha256"]),
                        "actual": bs.sha256(),
                    }
                )

    passed = (len(missing) == 0) and (len(mismatched) == 0) and box_spec_ok
    return {
        "passed": passed,
        "checked_files": checked,
        "missing": missing,
        "mismatched": mismatched,
        "manifest": manifest,
    }


def _detect_checkpoint_kind(ckpt_path: Path) -> str:
    name = ckpt_path.name.lower()
    if ckpt_path.suffix.lower() == ".ckpt" or "generator" in name:
        return "generator"
    if "tracker" in name:
        return "tracker"
    if "refiner" in name or "teacher" in name:
        return "refiner"
    # Fallback: check parent folder names (list() for Python 3.9 Path.parents compatibility)
    parents = " ".join(p.name.lower() for p in list(ckpt_path.parents)[:3])
    if "generator" in parents or "sugar_il" in parents:
        return "generator"
    if "tracker" in parents:
        return "tracker"
    if "refiner" in parents or "teacher" in parents:
        return "refiner"
    # Metadata fallback for generically named `.pt` files (SuperMimic / RSL-RL)
    try:
        import torch

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            stage = str(payload.get("stage", "")).lower()
            if stage in ("tracker", "refiner", "generator"):
                return stage
            obs_dim = payload.get("obs_dim")
            if obs_dim is not None:
                if int(obs_dim) == 510:
                    return "tracker"
                if int(obs_dim) == 890:
                    return "refiner"
            sd = payload.get("model_state_dict")
            if isinstance(sd, dict):
                w0 = sd.get("actor.0.weight")
                if w0 is not None and len(getattr(w0, "shape", ())) == 2:
                    if int(w0.shape[1]) == 510:
                        return "tracker"
                    if int(w0.shape[1]) == 890:
                        return "refiner"
    except Exception:
        pass
    return "refiner"


def resolve_model_input(
    model_path: str | Path,
    *,
    strict_integrity: bool = True,
    require_tracker_for_generator: bool = True,
    explicit_tracker_path: str | Path | None = None,
    explicit_box_spec_path: str | Path | None = None,
) -> ResolvedModelInput:
    """Resolve a single ``MODEL_PATH`` (bundle dir, reference dir, or single ckpt).

    Enforces Plan §7.2 strict refusal rules:
    - Bundle SHA-256 integrity must pass when ``strict_integrity=True``
    - Generator verification MUST have a paired Tracker whose version/SHA matches;
      never silently falls back to an unrelated Tracker checkpoint.
    - If ``explicit_box_spec_path`` disagrees with bundle ``box_spec_sha256``, raises ``ValueError``.
    """
    p = Path(model_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"MODEL_PATH does not exist: {p}")

    # Case 1: Complete offline verification bundle directory
    if p.is_dir() and (p / BUNDLE_MANIFEST_FILENAME).is_file():
        report = validate_bundle_integrity(p)
        if strict_integrity and not report["passed"]:
            raise ValueError(
                f"Bundle integrity check failed for {p}: "
                f"missing={report['missing']}, mismatched={report['mismatched']}"
            )
        manifest = report["manifest"]
        art = manifest.get("artifacts", {})

        def _rel(key: str) -> Path | None:
            v = art.get(key)
            return (p / v) if v else None

        box_spec_p = _rel("box_spec")
        if explicit_box_spec_path is not None:
            exp_bs = BoxSpec.load(explicit_box_spec_path)
            if manifest.get("box_spec_sha256") and exp_bs.sha256() != manifest["box_spec_sha256"]:
                raise ValueError(
                    f"BoxSpec SHA-256 mismatch: explicit={exp_bs.sha256()} != bundle={manifest['box_spec_sha256']}"
                )
            box_spec_p = Path(explicit_box_spec_path).resolve()

        tracker_p = _rel("tracker_ckpt")
        if explicit_tracker_path is not None:
            exp_t = Path(explicit_tracker_path).resolve()
            if manifest.get("tracker_sha256") and sha256_file(exp_t) != manifest["tracker_sha256"]:
                raise ValueError(
                    "Refusing mismatched Tracker checkpoint: explicit Tracker SHA-256 does not match "
                    f"bundle tracker_sha256 ({manifest['tracker_sha256']})."
                )
            tracker_p = exp_t

        gen_p = _rel("generator_ckpt")
        if gen_p is not None and require_tracker_for_generator and (tracker_p is None or not tracker_p.is_file()):
            raise ValueError(
                f"Bundle {p} includes a Generator checkpoint ({gen_p.name}) without a paired Tracker checkpoint."
            )

        return ResolvedModelInput(
            input_path=p,
            kind="bundle",
            box_spec_path=box_spec_p,
            box_spec_sha256=manifest.get("box_spec_sha256"),
            urdf_path=_rel("urdf"),
            reference_dir=_rel("references"),
            refiner_ckpt=_rel("refiner_ckpt"),
            tracker_ckpt=tracker_p,
            generator_ckpt=gen_p,
            parity_dir=(p / "parity") if (p / "parity").is_dir() else None,
            manifest=manifest,
        )

    # Case 2: Reference trajectory folder (single clip with robot_50hz.npz or parent dir with data_* / train/data_*)
    if p.is_dir():
        has_single = (p / "robot_50hz.npz").is_file()
        has_clips = any(p.glob("data_*")) or any(
            (p / sp).is_dir() and any((p / sp).glob("data_*")) for sp in ("train", "val", "test")
        )
        if has_single or has_clips:
            bs_p = Path(explicit_box_spec_path).resolve() if explicit_box_spec_path else None
            if bs_p is None:
                for cand in (p / "box_spec.json", p.parent / "box_spec.json"):
                    if cand.is_file():
                        bs_p = cand
                        break
            bs_sha = BoxSpec.load(bs_p).sha256() if (bs_p and bs_p.is_file()) else None
            return ResolvedModelInput(
                input_path=p,
                kind="reference",
                box_spec_path=bs_p,
                box_spec_sha256=bs_sha,
                reference_dir=p,
            )
        raise ValueError(
            f"Directory {p} is neither a verification bundle ({BUNDLE_MANIFEST_FILENAME}) "
            "nor a CarryBox reference directory (robot_50hz.npz / data_*)."
        )

    # Case 3: Individual checkpoint file
    kind = _detect_checkpoint_kind(p)
    bs_p = Path(explicit_box_spec_path).resolve() if explicit_box_spec_path else None
    if bs_p is None:
        for cand in (p.parent / "box_spec.json", p.parent.parent / "metadata" / "box_spec.json"):
            if cand.is_file():
                bs_p = cand
                break

    # If file resides inside a bundle's ckpts/ folder, load companion manifest for strict pairing!
    parent_bundle_manifest = p.parent.parent / BUNDLE_MANIFEST_FILENAME
    manifest: dict[str, Any] = {}
    paired_tracker: Path | None = Path(explicit_tracker_path).resolve() if explicit_tracker_path else None
    ref_dir: Path | None = None
    urdf_p: Path | None = None
    if parent_bundle_manifest.is_file():
        manifest = json.loads(parent_bundle_manifest.read_text(encoding="utf-8"))
        art = manifest.get("artifacts", {})
        broot = parent_bundle_manifest.parent
        if bs_p is None and art.get("box_spec"):
            bs_p = broot / art["box_spec"]
        if art.get("references"):
            ref_dir = broot / art["references"]
        if art.get("urdf"):
            urdf_p = broot / art["urdf"]
        if paired_tracker is None and art.get("tracker_ckpt"):
            paired_tracker = broot / art["tracker_ckpt"]
        elif paired_tracker is not None and manifest.get("tracker_sha256"):
            if sha256_file(paired_tracker) != manifest["tracker_sha256"]:
                raise ValueError(
                    "Refusing mismatched Tracker checkpoint: SHA-256 disagrees with bundle manifest."
                )

    if kind == "generator" and require_tracker_for_generator and (paired_tracker is None or not paired_tracker.is_file()):
        raise ValueError(
            f"Generator checkpoint {p} requires a paired Tracker checkpoint (either inside a bundle with "
            f"{BUNDLE_MANIFEST_FILENAME} or via --tracker). Refusing to guess an unverified Tracker."
        )

    bs_sha = BoxSpec.load(bs_p).sha256() if (bs_p and bs_p.is_file()) else manifest.get("box_spec_sha256")
    return ResolvedModelInput(
        input_path=p,
        kind=kind,
        box_spec_path=bs_p,
        box_spec_sha256=bs_sha,
        urdf_path=urdf_p,
        reference_dir=ref_dir,
        refiner_ckpt=p if kind == "refiner" else None,
        tracker_ckpt=p if kind == "tracker" else paired_tracker,
        generator_ckpt=p if kind == "generator" else None,
        manifest=manifest,
    )
