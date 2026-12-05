"""Frozen evaluation scenario registries & stratified domain-randomization tables.

Zero ``isaaclab``/``omni``/``torch`` dependencies so both Colab IsaacLab runners and
local Windows MuJoCo offline verifiers share identical scenario & DR definitions.

Implements Sections 3 & 8 of ``dynamimic_g1_carrybox_optimization_design.md``:
- Frozen scenarios: ``train_reference.json``, ``val_reference.json``,
  ``val_autonomous.json``, ``test_autonomous.json``
- Stratified DR table: deterministic paired samples across mass, friction,
  box start yaw/offset, and target distance/lateral offset so DynaMimic and
  SUGAR baseline are evaluated on identical physical conditions.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sugar_rl.dynamimic.names import BoxSpec


@dataclass(frozen=True)
class ScenarioSpec:
    """Single frozen CarryBox evaluation scenario (reference or autonomous)."""

    scenario_id: str
    split: str                                     # train_reference | val_reference | val_autonomous | test_autonomous
    mode: str                                      # reference | autonomous
    clip_name: str
    robot_start_pos: tuple[float, float, float]
    robot_start_yaw: float
    box_start_pos: tuple[float, float, float]
    box_start_yaw: float
    target_pos: tuple[float, float, float]
    target_yaw: float
    approach_dist_m: float
    carry_dist_m: float
    seed: int = 0
    parent_id: str = "canonical"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScenarioSpec":
        return cls(
            scenario_id=str(data["scenario_id"]),
            split=str(data["split"]),
            mode=str(data["mode"]),
            clip_name=str(data["clip_name"]),
            robot_start_pos=tuple(float(x) for x in data["robot_start_pos"]),
            robot_start_yaw=float(data["robot_start_yaw"]),
            box_start_pos=tuple(float(x) for x in data["box_start_pos"]),
            box_start_yaw=float(data["box_start_yaw"]),
            target_pos=tuple(float(x) for x in data["target_pos"]),
            target_yaw=float(data["target_yaw"]),
            approach_dist_m=float(data["approach_dist_m"]),
            carry_dist_m=float(data["carry_dist_m"]),
            seed=int(data.get("seed", 0)),
            parent_id=str(data.get("parent_id", "canonical")),
        )


@dataclass
class ScenarioRegistry:
    """Frozen scenario list persisted with a SHA-256 content hash."""

    name: str
    box_spec_sha256: str
    scenarios: list[ScenarioSpec] = field(default_factory=list)

    def sha256(self) -> str:
        payload = json.dumps(
            {
                "name": self.name,
                "box_spec_sha256": self.box_spec_sha256,
                "scenarios": [s.to_dict() for s in self.scenarios],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "box_spec_sha256": self.box_spec_sha256,
            "sha256": self.sha256(),
            "count": len(self.scenarios),
            "scenarios": [s.to_dict() for s in self.scenarios],
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ScenarioRegistry":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=str(raw["name"]),
            box_spec_sha256=str(raw["box_spec_sha256"]),
            scenarios=[ScenarioSpec.from_dict(s) for s in raw.get("scenarios", [])],
        )


@dataclass(frozen=True)
class StratifiedDREntry:
    """Single paired domain-randomization condition for DynaMimic vs SUGAR evaluation."""

    dr_id: int
    stratum: str                      # nominal | light_low_mu | heavy_low_mu | heavy_high_mu | yaw_perturbed
    mass_scale: float
    mass_kg: float
    static_friction: float
    dynamic_friction: float
    restitution: float
    box_yaw_offset_rad: float
    box_xy_offset_m: tuple[float, float]
    target_xy_offset_m: tuple[float, float]
    com_offset_m: tuple[float, float, float]
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StratifiedDREntry":
        return cls(
            dr_id=int(data["dr_id"]),
            stratum=str(data["stratum"]),
            mass_scale=float(data["mass_scale"]),
            mass_kg=float(data["mass_kg"]),
            static_friction=float(data["static_friction"]),
            dynamic_friction=float(data["dynamic_friction"]),
            restitution=float(data["restitution"]),
            box_yaw_offset_rad=float(data["box_yaw_offset_rad"]),
            box_xy_offset_m=(float(data["box_xy_offset_m"][0]), float(data["box_xy_offset_m"][1])),
            target_xy_offset_m=(float(data["target_xy_offset_m"][0]), float(data["target_xy_offset_m"][1])),
            com_offset_m=(
                float(data["com_offset_m"][0]),
                float(data["com_offset_m"][1]),
                float(data["com_offset_m"][2]),
            ),
            seed=int(data["seed"]),
        )


def generate_stratified_dr_table(
    box_spec: BoxSpec,
    num_samples: int = 24,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate a deterministic, balanced stratified DR table for paired evaluation.

    Strata cover:
    - ``nominal``: canonical calibrated parameters
    - ``light_low_mu``: lighter box (0.6-0.85x) with lower friction (0.35-0.55)
    - ``heavy_low_mu``: heavier box (1.15-1.50x) with lower friction (0.40-0.60)
    - ``heavy_high_mu``: heavier box (1.20-1.60x) with higher friction (0.75-1.05)
    - ``yaw_perturbed``: nominal mass/friction with larger initial box yaw (±0.35 rad)
    """
    rng = random.Random(seed)
    strata = ("nominal", "light_low_mu", "heavy_low_mu", "heavy_high_mu", "yaw_perturbed")
    entries: list[StratifiedDREntry] = []

    for idx in range(num_samples):
        stratum = strata[idx % len(strata)]
        if stratum == "nominal":
            m_scale = 1.0
            mu_s = box_spec.static_friction
            mu_d = box_spec.dynamic_friction
            rest = box_spec.restitution
            yaw_off = rng.uniform(-0.08, 0.08)
            box_xy = (rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03))
            tgt_xy = (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05))
        elif stratum == "light_low_mu":
            m_scale = rng.uniform(0.60, 0.85)
            mu_s = rng.uniform(0.35, 0.55)
            mu_d = mu_s * rng.uniform(0.85, 0.98)
            rest = rng.uniform(0.0, 0.08)
            yaw_off = rng.uniform(-0.15, 0.15)
            box_xy = (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05))
            tgt_xy = (rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10))
        elif stratum == "heavy_low_mu":
            m_scale = rng.uniform(1.15, 1.50)
            mu_s = rng.uniform(0.40, 0.60)
            mu_d = mu_s * rng.uniform(0.85, 0.98)
            rest = rng.uniform(0.0, 0.06)
            yaw_off = rng.uniform(-0.15, 0.15)
            box_xy = (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05))
            tgt_xy = (rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10))
        elif stratum == "heavy_high_mu":
            m_scale = rng.uniform(1.20, 1.60)
            mu_s = rng.uniform(0.75, 1.05)
            mu_d = mu_s * rng.uniform(0.85, 0.98)
            rest = rng.uniform(0.0, 0.05)
            yaw_off = rng.uniform(-0.15, 0.15)
            box_xy = (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05))
            tgt_xy = (rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10))
        else:  # yaw_perturbed
            m_scale = rng.uniform(0.85, 1.15)
            mu_s = rng.uniform(0.55, 0.85)
            mu_d = mu_s * rng.uniform(0.85, 0.98)
            rest = rng.uniform(0.0, 0.06)
            yaw_off = rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.35)
            box_xy = (rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08))
            tgt_xy = (rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15))

        com_off = (rng.uniform(-0.015, 0.015), rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02))
        entries.append(
            StratifiedDREntry(
                dr_id=idx,
                stratum=stratum,
                mass_scale=round(m_scale, 4),
                mass_kg=round(box_spec.mass_kg * m_scale, 4),
                static_friction=round(mu_s, 4),
                dynamic_friction=round(mu_d, 4),
                restitution=round(rest, 4),
                box_yaw_offset_rad=round(yaw_off, 4),
                box_xy_offset_m=(round(box_xy[0], 4), round(box_xy[1], 4)),
                target_xy_offset_m=(round(tgt_xy[0], 4), round(tgt_xy[1], 4)),
                com_offset_m=(round(com_off[0], 4), round(com_off[1], 4), round(com_off[2], 4)),
                seed=seed + idx * 17,
            )
        )

    payload = {
        "version": "1.0",
        "seed": seed,
        "box_spec_sha256": box_spec.sha256(),
        "num_samples": len(entries),
        "entries": [e.to_dict() for e in entries],
    }
    payload["sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


def save_stratified_dr_table(table: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(table, indent=2, sort_keys=True), encoding="utf-8")
    return p


def load_stratified_dr_table(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_default_autonomous_scenarios(
    box_spec: BoxSpec,
    split: str,
    clip_names: list[str],
    seed: int = 100,
) -> ScenarioRegistry:
    """Create frozen autonomous evaluation scenarios covering 1.0-2.5 m approach & carry."""
    rng = random.Random(seed)
    z_floor = box_spec.half_extents[2]
    standoff = box_spec.half_extents[0] + 0.34
    scenarios: list[ScenarioSpec] = []

    for idx, cname in enumerate(clip_names):
        approach_d = round(rng.uniform(1.0, 2.5), 3)
        carry_d = round(rng.uniform(1.0, 2.2), 3)
        carry_lat = round(rng.uniform(-0.5, 0.5), 3)
        box_yaw = round(rng.uniform(-0.30, 0.30), 3)
        target_yaw = round(box_yaw + rng.uniform(-0.25, 0.25), 3)
        box_x = approach_d + standoff
        box_y = round(rng.uniform(-0.20, 0.20), 3)
        scenarios.append(
            ScenarioSpec(
                scenario_id=f"{split}_{idx:03d}",
                split=split,
                mode="autonomous",
                clip_name=cname,
                robot_start_pos=(0.0, 0.0, 0.75),
                robot_start_yaw=0.0,
                box_start_pos=(round(box_x, 4), box_y, round(z_floor, 4)),
                box_start_yaw=box_yaw,
                target_pos=(round(box_x + carry_d, 4), round(box_y + carry_lat, 4), round(z_floor, 4)),
                target_yaw=target_yaw,
                approach_dist_m=approach_d,
                carry_dist_m=round(math.hypot(carry_d, carry_lat), 4),
                seed=seed + idx * 31,
            )
        )

    return ScenarioRegistry(name=split, box_spec_sha256=box_spec.sha256(), scenarios=scenarios)
