#!/usr/bin/env python3
"""Apply DiPLO-style bilateral XZ-plane mirror augmentation to any SUGAR CarryBox dataset folder.

Creates exact left-right mirrored twins (``y -> -y``, left<->right legs/arms swapped,
roll/yaw negated, box kept upright with ZERO face-flipping for 6-identical-face boxes)
inside a single flat SUGAR dataset directory (skipping already-mirrored clips).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _REPO_ROOT / "source" / "sugar_rl"
if str(_SUGAR_RL_SRC) not in sys.path:
    sys.path.insert(0, str(_SUGAR_RL_SRC))

from sugar_rl.dynamimic.mirror import mirror_clip_dir


def _is_already_mirrored(clip_dir: Path) -> bool:
    meta_p = clip_dir / "clip_meta.json"
    if meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("mirrored", False):
                return True
        except Exception:
            pass
    return clip_dir.name.endswith("_mirror")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DiPLO bilateral XZ-plane mirror augmentation for SUGAR CarryBox datasets (no box face flipping)."
    )
    parser.add_argument("--input-dir", type=str, default="data/CarryBoxUnified", help="Existing dataset directory containing data_* clips.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (defaults to in-place inside --input-dir).")
    parser.add_argument("--splits", type=str, default="all", help="Which splits to mirror when clip_meta.json has split info: 'all' or comma-separated (e.g. 'train,val').")
    args = parser.parse_args()

    in_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    allow_splits = None if args.splits.strip().lower() == "all" else {s.strip().lower() for s in args.splits.split(",") if s.strip()}

    clip_dirs = sorted(p for p in in_dir.glob("data_*") if (p / "robot_50hz.npz").is_file())
    if not clip_dirs:
        raise FileNotFoundError(f"No SUGAR data_* clips found in {in_dir}")

    # Determine starting index for newly appended mirrored clips in flat data_XXX numbering
    existing_nums = []
    for p in out_dir.glob("data_*"):
        suffix = p.name.replace("data_", "")
        if suffix.isdigit():
            existing_nums.append(int(suffix))
    next_idx = (max(existing_nums) + 1) if existing_nums else len(clip_dirs)

    created = 0
    skipped = 0
    for cd in clip_dirs:
        if _is_already_mirrored(cd):
            skipped += 1
            continue
        if allow_splits is not None and (cd / "clip_meta.json").is_file():
            meta = json.loads((cd / "clip_meta.json").read_text(encoding="utf-8"))
            if str(meta.get("split", "train")).lower() not in allow_splits:
                skipped += 1
                continue
        dst_name = f"data_{next_idx:03d}"
        next_idx += 1
        mirror_clip_dir(cd, out_dir / dst_name, new_clip_name=dst_name)
        created += 1

    print(
        f"[MirrorAugment] Source={in_dir} -> Output={out_dir} | "
        f"created={created} mirrored clips (box_face_flip=False), skipped={skipped}"
    )


if __name__ == "__main__":
    main()
