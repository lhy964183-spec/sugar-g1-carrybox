from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from isaaclab.assets.rigid_object.rigid_object_cfg import RigidObjectCfg
from isaaclab.sim.spawners.from_files import UsdFileCfg
import isaaclab.sim as sim_utils


BIGBOX_CFG = RigidObjectCfg(
    spawn=UsdFileCfg(
        usd_path="descriptions/objects/big_box/obj_aligned.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False
        ),
        scale=(1.0, 1.0, 1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.75),

    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0)
    )
)


CHAIR_CFG = RigidObjectCfg(
    spawn=UsdFileCfg(
        usd_path="descriptions/objects/chair/obj_aligned.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False
        ),
        scale=(1.0, 1.0, 1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=3.0),

    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0)
    )
)

BOTTLE_CFG = RigidObjectCfg(
    spawn=UsdFileCfg(
        usd_path="descriptions/objects/bottle/obj_aligned.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            angular_damping=0.2
        ),
        scale=(1.0, 1.0, 1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.75),

    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0)
    )
)

SMALLBOX_CFG = RigidObjectCfg(
    spawn=UsdFileCfg(
        usd_path="descriptions/objects/small_box/obj_aligned.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False
        ),
        scale=(1.0, 1.0, 1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.5),

    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0)
    )
)


def _spawn_usd_with_physics_material(prim_path: str, cfg: UsdFileCfg, translation=None, orientation=None, **kwargs):
    """Spawn a USD rigid object and bind its calibrated `RigidBodyMaterialCfg`."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    mat_cfg = getattr(cfg, "_unified_physics_material", None)
    if mat_cfg is not None:
        mat_path = f"{prim_path}/physicsMaterial"
        mat_cfg.func(mat_path, mat_cfg)
        sim_utils.bind_physics_material(prim_path, mat_path)
    return prim


def make_unified_box_cfg(box_spec=None) -> RigidObjectCfg:
    """Build the calibrated Unified CarryBox rigid-object config from ``BoxSpec``.

    Uses an exact solid cuboid collider matching ``BoxSpec.size_xyz`` with
    ``activate_contact_sensors=True`` so 200 Hz ``box_ground_forces`` and palm-box
    contact sensors work identically across IsaacLab and MuJoCo.
    """
    import os
    from sugar_rl.dynamimic.names import BoxSpec

    spec = box_spec if box_spec is not None else BoxSpec.default_carrybox()
    size_xyz = tuple(float(v) for v in spec.size_xyz)
    mat_cfg = sim_utils.RigidBodyMaterialCfg(
        static_friction=float(spec.static_friction),
        dynamic_friction=float(spec.dynamic_friction),
        restitution=float(spec.restitution),
        friction_combine_mode="average",
        restitution_combine_mode="multiply",
    )

    if spec.usd_path and os.path.isfile(spec.usd_path):
        spawn_cfg = UsdFileCfg(
            usd_path=spec.usd_path,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=float(spec.linear_damping),
                angular_damping=float(spec.angular_damping),
            ),
            scale=(1.0, 1.0, 1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=float(spec.mass_kg)),
        )
        spawn_cfg.func = _spawn_usd_with_physics_material
        spawn_cfg._unified_physics_material = mat_cfg
    else:
        spawn_cfg = sim_utils.CuboidCfg(
            size=size_xyz,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=float(spec.linear_damping),
                angular_damping=float(spec.angular_damping),
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=float(spec.mass_kg)),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=mat_cfg,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.76, 0.57, 0.36)),
        )

    return RigidObjectCfg(
        spawn=spawn_cfg,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, float(spec.half_extents[2]))
        ),
    )


UNIFIED_CARRYBOX_CFG = make_unified_box_cfg()


def apply_dataset_box_spec(env_cfg, *motion_folders: str | None) -> None:
    """Bind dataset `box_spec.json` cuboid/USD parameters onto `env_cfg.scene.obj` when present."""
    if not hasattr(env_cfg, "scene") or not hasattr(env_cfg.scene, "obj"):
        return
    from sugar_rl.dynamimic.names import BoxSpec

    for folder in motion_folders:
        if not folder:
            continue
        base = Path(folder)
        for cand in (
            base / "box_spec.json",
            base.parent / "box_spec.json",
            base / "obj_aligned.usda",
            base.parent / "obj_aligned.usda",
        ):
            if cand.name == "box_spec.json" and cand.is_file():
                spec = BoxSpec.load(cand)
                usda = cand.parent / "obj_aligned.usda"
                if usda.is_file():
                    spec = replace(spec, box_usd_path=str(usda))
                env_cfg.scene.obj = make_unified_box_cfg(spec).replace(prim_path="{ENV_REGEX_NS}/Obj")
                return
            if cand.name == "obj_aligned.usda" and cand.is_file():
                env_cfg.scene.obj = SMALLBOX_CFG.replace(prim_path="{ENV_REGEX_NS}/Obj")
                if hasattr(env_cfg.scene.obj.spawn, "usd_path"):
                    env_cfg.scene.obj.spawn.usd_path = str(cand)
                return
