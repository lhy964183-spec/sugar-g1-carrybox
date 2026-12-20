"""MJCF scene generator loading the REAL Unitree G1 29-DoF model & ``BoxSpec`` into MuJoCo.

STRICT ISOLATION: Pure Python stdlib + ``sugar_rl.dynamimic.names`` only (zero
``isaaclab``, ``omni``, ``torch``, or ``mujoco`` top-level imports).

Automatically locates ``descriptions/robots/g1/g1_29dof_rev_1_0.xml`` (with all 35
official Unitree G1 STL meshes including ``left_rubber_hand.STL`` & ``right_rubber_hand.STL``)
and composes it with:
- Exact 200 Hz simulation timestep (``0.005 s``) & gravity (``0 0 -9.81``)
- Calibrated joint armature & effort-limited actuators matching ``unitree.py``
- Collision-enabled ``left_rubber_hand`` / ``right_rubber_hand`` bodies for bilateral grasping
- Calibrated ``carry_box`` rigid body using exact ``BoxSpec.half_extents``, ``mass_kg``,
  ``inertia_diag``, 3-tuple friction, and visual orientation tape/front-face strips
- Studio checkerboard floor, lighting, tracking camera, and target destination marker.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

from sugar_rl.dynamimic.names import (
    BoxSpec,
    DEFAULT_ARMATURE_LIST,
    DEFAULT_EFFORT_LIMIT_LIST,
    JOINT_SDK_NAMES,
    SIM_DT,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_G1_MJCF_REL = Path("descriptions/robots/g1/g1_29dof_rev_1_0.xml")


def _fmt3(vals: tuple[float, float, float]) -> str:
    return f"{vals[0]:.6f} {vals[1]:.6f} {vals[2]:.6f}"


def _fmt4(vals: tuple[float, float, float, float]) -> str:
    return f"{vals[0]:.6f} {vals[1]:.6f} {vals[2]:.6f} {vals[3]:.6f}"


def _d435_camera_mjcf_attrs() -> dict[str, str]:
    """Return `<camera name='d435_depth'/>` MJCF attributes matching `mujoco_d435_camera_pose_in_torso()`."""
    p = 0.8307767239493009
    return {
        "name": "d435_depth",
        "pos": "0.057620 0.017530 0.429870",
        "xyaxes": f"0.000000 -1.000000 0.000000 {math.sin(p):.6f} 0.000000 {math.cos(p):.6f}",
        "fovy": "58",
    }


def _gemini335_camera_mjcf_attrs() -> dict[str, str]:
    """Return `<camera name='gemini335_color'/>` MJCF attributes matching `mujoco_gemini335_camera_pose_in_torso()`."""
    return {
        "name": "gemini335_color",
        "pos": "0.101633 0.000000 0.402900",
        "xyaxes": "0.000000 -1.000000 0.000000 0.5735761644 0.000000 0.8191522347",
        "fovy": "55.101427",
    }


def _resolve_box_mujoco_friction(box_spec: BoxSpec) -> tuple[float, float, float]:
    """Resolve 3-tuple MuJoCo friction `(sliding, torsional, rolling)` from `BoxSpec`."""
    mj_f = getattr(box_spec, "mujoco_friction", None)
    if mj_f is not None and len(mj_f) == 3:
        mu_slide, mu_tors, mu_roll = float(mj_f[0]), float(mj_f[1]), float(mj_f[2])
    else:
        mu_slide, mu_tors, mu_roll = float(box_spec.static_friction), 0.02, 0.001
    if abs(float(box_spec.static_friction) - 0.8) > 1e-6 and abs(mu_slide - 0.8) <= 1e-6:
        mu_slide = float(box_spec.static_friction)
    return mu_slide, mu_tors, mu_roll


def find_official_g1_mjcf(urdf_or_xml_hint: str | Path | None = None) -> Path | None:
    """Locate the official Unitree G1 29-DoF MJCF XML + STL meshes directory."""
    candidates: list[Path] = []
    if urdf_or_xml_hint:
        p = Path(urdf_or_xml_hint)
        if p.suffix.lower() == ".xml" and p.is_file():
            candidates.append(p)
        elif p.parent.is_dir():
            candidates.append(p.parent / "g1_29dof_rev_1_0.xml")
            candidates.append(p.parent / "g1_29dof.xml")
    candidates.extend(
        [
            _REPO_ROOT / DEFAULT_G1_MJCF_REL,
            Path.cwd() / DEFAULT_G1_MJCF_REL,
        ]
    )
    for cand in candidates:
        if cand.is_file() and (cand.parent / "meshes").is_dir():
            return cand.resolve()
    return None


def _hand_inertial_attrs(sign: float) -> dict[str, str]:
    """URDF-aligned rubber_hand inertial properties (`sign`: +1 left, -1 right)."""
    return {
        "pos": f"0.053613 {-0.002959 * sign:.6f} 0.002154",
        "mass": "0.170",
        "fullinertia": f"0.000101 0.000281 0.000219 {0.000036 * sign:.6f} -0.000001 {0.000003 * sign:.6f}",
    }


def _hand_collider_specs(side: str, sign: float, rgba: str = "0.18 0.72 0.95 0.45") -> list[dict[str, str]]:
    """Return 3 STL-fitted hand collision geoms (palm + fingers + thumb) preserving the y=±0.038 inner contact plane."""
    common = {
        "condim": "4",
        "friction": "0.95 0.020 0.0010",
        "solref": "0.010 1.0",
        "rgba": rgba,
        "group": "3",
    }
    return [
        {
            "name": f"{side}_palm_geom",
            "type": "box",
            "pos": f"0.049 {-0.0105 * sign:.4f} 0.001",
            "size": "0.043 0.0275 0.039",
            **common,
        },
        {
            "name": f"{side}_fingers_geom",
            "type": "box",
            "pos": f"0.111 {-0.0185 * sign:.4f} -0.002",
            "size": "0.021 0.0195 0.039",
            **common,
        },
        {
            "name": f"{side}_thumb_geom",
            "type": "capsule",
            "fromto": f"0.046 {-0.0030 * sign:.4f} 0.0380 0.0820 {-0.0170 * sign:.4f} 0.0520",
            "size": "0.0115",
            **common,
        },
    ]


def _compose_official_g1_scene_xml(
    g1_xml_path: Path,
    box_spec: BoxSpec,
    *,
    box_start_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
    target_quat: tuple[float, float, float, float],
    robot_start_pos: tuple[float, float, float],
    use_smooth_lod: bool = True,
    render_quality: str = "balanced",
) -> str:
    """Merge the official Unitree G1 29-DoF XML (with STL meshes) with the CarryBox scene."""
    q_mode = (render_quality or "balanced").lower()
    if q_mode == "high":
        shadow_size, n_slices, n_stacks, floor_refl, cast_shadow = "1024", "18", "10", "0.35", "true"
    elif q_mode == "medium":
        shadow_size, n_slices, n_stacks, floor_refl, cast_shadow = "512", "12", "8", "0.0", "true"
    elif q_mode == "fast":
        shadow_size, n_slices, n_stacks, floor_refl, cast_shadow = "0", "10", "6", "0.0", "false"
    else:  # balanced (default): full crisp G1 STL + studio lighting, single-pass OpenGL (~69 FPS @720p, locks 50 Hz live)
        shadow_size, n_slices, n_stacks, floor_refl, cast_shadow = "0", "14", "8", "0.0", "false"
    tree = ET.parse(str(g1_xml_path))
    root = tree.getroot()
    root.attrib["model"] = "sugar_g1_29dof_carrybox_unified"

    # 1. Compiler: prefer QEM normal-aware smooth LOD (~80k tris, 4.9x faster, zero armor crinkles)
    #    when generated via scripts/mujoco/build_smooth_lod.py; seamlessly fall back to official meshes/.
    official_meshes_dir = (g1_xml_path.parent / "meshes").resolve()
    smooth_lod_dir = (g1_xml_path.parent / "meshes_smooth_lod").resolve()
    used_stls = {el.attrib["file"] for el in root.findall("./asset/mesh") if el.attrib.get("file")}
    if (
        use_smooth_lod
        and smooth_lod_dir.is_dir()
        and used_stls
        and all((smooth_lod_dir / f).is_file() for f in used_stls)
    ):
        meshes_dir = smooth_lod_dir.as_posix()
    else:
        meshes_dir = official_meshes_dir.as_posix()

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.attrib["angle"] = "radian"
    compiler.attrib["meshdir"] = meshes_dir
    compiler.attrib["autolimits"] = "true"

    # 2. Physics option: exact 200 Hz (0.005 s) implicitfast solver
    option = root.find("option")
    if option is None:
        option = ET.Element("option")
        root.insert(0, option)
    option.attrib.update(
        {
            "timestep": f"{SIM_DT:.6f}",
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "iterations": "50",
            "ls_iterations": "10",
            "noslip_iterations": "5",
        }
    )

    # 3. Clean up default scene elements from upstream g1_29dof_rev_1_0.xml (we add our unified studio scene)
    for tag in ("visual", "statistic"):
        for el in list(root.findall(tag)):
            root.remove(el)

    # Tight scene statistic prevents infinite/large floor from inflating znear or shadow frustum
    ET.SubElement(root, "statistic", {"center": "0.5 0.0 0.7", "extent": "1.6"})

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", {"offwidth": "1280", "offheight": "720", "azimuth": "124", "elevation": "-41"})
    ET.SubElement(visual, "quality", {"shadowsize": shadow_size, "numslices": n_slices, "numstacks": n_stacks})
    ET.SubElement(
        visual,
        "map",
        {"fogstart": "4.5", "fogend": "14.5", "znear": "0.02", "zfar": "50.0", "shadowclip": "4.0"},
    )
    ET.SubElement(
        visual,
        "headlight",
        {"ambient": "0.32 0.32 0.32", "diffuse": "0.56 0.56 0.56", "specular": "0.28 0.28 0.28"},
    )
    ET.SubElement(visual, "rgba", {"haze": "0.18 0.28 0.38 1"})

    # 4. Merge all <asset> blocks into one and add glossy blue-slate studio floor/box/target materials
    asset_blocks = list(root.findall("asset"))
    main_asset = asset_blocks[0] if asset_blocks else ET.SubElement(root, "asset")
    for extra_a in asset_blocks[1:]:
        root.remove(extra_a)
    ET.SubElement(
        main_asset,
        "texture",
        {
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.18 0.28 0.38",
            "rgb2": "0.10 0.17 0.25",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        main_asset,
        "texture",
        {
            "name": "grid_tex",
            "type": "2d",
            "builtin": "checker",
            "mark": "edge",
            "width": "512",
            "height": "512",
            "rgb1": "0.215 0.340 0.455",
            "rgb2": "0.200 0.318 0.430",
            "markrgb": "0.55 0.69 0.81",
        },
    )
    ET.SubElement(
        main_asset,
        "material",
        {
            "name": "floor_mat",
            "texture": "grid_tex",
            "texuniform": "true",
            "texrepeat": "2 2",
            "rgba": "0.72 0.72 0.72 1",
            "reflectance": floor_refl,
            "shininess": "0.55" if floor_refl != "0.0" else "0.25",
            "specular": "0.32" if floor_refl != "0.0" else "0.18",
        },
    )
    ET.SubElement(
        main_asset,
        "material",
        {"name": "box_cardboard_mat", "rgba": "0.70 0.38 0.12 1", "specular": "0.12", "shininess": "0.15"},
    )
    ET.SubElement(
        main_asset,
        "material",
        {"name": "target_ring_mat", "rgba": "0.18 0.80 0.24 1", "specular": "0.18", "shininess": "0.28"},
    )
    ET.SubElement(main_asset, "material", {"name": "target_mat", "rgba": "0.18 0.80 0.24 0.0"})

    # 5. Merge all <worldbody> blocks; keep pelvis (the full Unitree G1 articulation) and drop old floor/light
    wb_blocks = list(root.findall("worldbody"))
    main_wb = wb_blocks[0] if wb_blocks else ET.SubElement(root, "worldbody")
    for extra_wb in wb_blocks[1:]:
        root.remove(extra_wb)
    for child in list(main_wb):
        if child.tag in ("light", "geom"):
            main_wb.remove(child)

    # Position pelvis, attach elevated 3/4 track_cam, preserve official Unitree G1 colors, inject exact armature
    arm_by_name = dict(zip(JOINT_SDK_NAMES, DEFAULT_ARMATURE_LIST))
    pelvis_el = main_wb.find("./body[@name='pelvis']")
    if pelvis_el is not None:
        pelvis_el.attrib["pos"] = _fmt3(robot_start_pos)
        ET.SubElement(
            pelvis_el,
            "camera",
            {
                "name": "track_cam",
                "mode": "trackcom",
                "pos": "1.20 -1.75 1.85",
                "xyaxes": "0.8247 0.5656 0.0000 -0.3547 0.5172 0.7789",
            },
        )
        for b_el in pelvis_el.iter("body"):
            # Identify meshes that already have a dedicated group="1" visual geom on this body
            vis_meshes = {
                g_el.attrib.get("mesh", "")
                for g_el in b_el.findall("geom")
                if g_el.attrib.get("group") == "1" and g_el.attrib.get("mesh")
            }
            for g_el in b_el.findall("geom"):
                mname = g_el.attrib.get("mesh", "")
                # Keep official g1_29dof_rev_1_0.xml rgba colors untouched; only hide duplicate
                # collision-only STL meshes in group="3" (physics unchanged; avoids z-fighting shimmer).
                if mname and mname in vis_meshes and g_el.attrib.get("group", "0") == "0":
                    g_el.attrib["group"] = "3"
            if b_el.attrib.get("name") == "torso_link":
                if b_el.find("./camera[@name='d435_depth']") is None:
                    ET.SubElement(b_el, "camera", _d435_camera_mjcf_attrs())
                if b_el.find("./camera[@name='gemini335_color']") is None:
                    ET.SubElement(b_el, "camera", _gemini335_camera_mjcf_attrs())
        for j_el in pelvis_el.iter("joint"):
            jname = j_el.attrib.get("name", "")
            if jname in arm_by_name:
                j_el.attrib["armature"] = f"{arm_by_name[jname]:.6f}"
                j_el.attrib.setdefault("damping", "0.1")

        # Promote left/right rubber hands into dedicated child bodies with real STL visual + palm collider
        for side, wrist_name, sign in (
            ("left", "left_wrist_yaw_link", 1.0),
            ("right", "right_wrist_yaw_link", -1.0),
        ):
            wrist_el = None
            for b_el in pelvis_el.iter("body"):
                if b_el.attrib.get("name") == wrist_name:
                    wrist_el = b_el
                    break
            if wrist_el is not None:
                # Preserve exact official rgba from inline rubber_hand geom before moving under child body
                hand_rgba = "0.7 0.7 0.7 1"
                for g_el in list(wrist_el.findall("geom")):
                    if g_el.attrib.get("mesh") == f"{side}_rubber_hand":
                        hand_rgba = g_el.attrib.get("rgba", hand_rgba)
                        wrist_el.remove(g_el)
                hand_body = ET.SubElement(
                    wrist_el,
                    "body",
                    {"name": f"{side}_rubber_hand", "pos": f"0.0415 {0.003 * sign:.4f} 0"},
                )
                ET.SubElement(hand_body, "inertial", _hand_inertial_attrs(sign))
                ET.SubElement(
                    hand_body,
                    "geom",
                    {
                        "name": f"{side}_rubber_hand_vis",
                        "type": "mesh",
                        "mesh": f"{side}_rubber_hand",
                        "contype": "0",
                        "conaffinity": "0",
                        "group": "1",
                        "rgba": hand_rgba,
                    },
                )
                for geom_attrs in _hand_collider_specs(side, sign):
                    ET.SubElement(hand_body, "geom", geom_attrs)

    # Add studio overhead key light (steep angle avoids grazing shadow-acne on box sides) + soft fill
    ET.SubElement(
        main_wb,
        "light",
        {
            "pos": "0.8 -0.6 5.0",
            "dir": "-0.12 0.10 -1.0",
            "diffuse": "0.70 0.70 0.70",
            "specular": "0.30 0.30 0.30",
            "directional": "true",
            "castshadow": cast_shadow,
        },
    )
    ET.SubElement(
        main_wb,
        "light",
        {
            "pos": "-2.2 2.2 3.8",
            "dir": "0.40 -0.40 -1.0",
            "diffuse": "0.24 0.28 0.32",
            "specular": "0.08 0.08 0.08",
            "directional": "true",
            "castshadow": "false",
        },
    )
    ET.SubElement(
        main_wb,
        "camera",
        {
            "name": "overview_cam",
            "pos": "2.4 -2.2 2.4",
            "xyaxes": "0.78 0.62 0.00 -0.44 0.56 0.70",
        },
    )
    ET.SubElement(
        main_wb,
        "geom",
        {
            "name": "ground",
            "type": "plane",
            "size": "0 0 0.05",
            "material": "floor_mat",
            "friction": "1.0 0.005 0.0001",
            "contype": "1",
            "conaffinity": "1",
        },
    )

    hx, hy, hz = box_spec.half_extents
    ix, iy, iz = box_spec.inertia_diag
    mu_slide, mu_tors, mu_roll = _resolve_box_mujoco_friction(box_spec)

    # Invisible semantic site preserved for API compatibility
    ET.SubElement(
        main_wb,
        "site",
        {
            "name": "target_site",
            "type": "sphere",
            "pos": _fmt3(target_pos),
            "quat": _fmt4(target_quat),
            "size": "0.010",
            "material": "target_mat",
        },
    )

    # Video-matched green beaded target ring + orthogonal crosshairs + center sphere (reflects on floor!)
    ring_r = 0.42
    ring_z = 0.012
    ring_body = ET.SubElement(
        main_wb,
        "body",
        {
            "name": "target_ring_body",
            "mocap": "true",
            "pos": f"{target_pos[0]:.6f} {target_pos[1]:.6f} 0.000000",
            "quat": _fmt4(target_quat),
        },
    )
    n_seg = 20
    for s_i in range(n_seg):
        a0 = 2.0 * math.pi * s_i / n_seg
        a1 = 2.0 * math.pi * (s_i + 1) / n_seg
        x0, y0 = ring_r * math.cos(a0), ring_r * math.sin(a0)
        x1, y1 = ring_r * math.cos(a1), ring_r * math.sin(a1)
        ET.SubElement(
            ring_body,
            "geom",
            {
                "name": f"target_ring_seg_{s_i:02d}",
                "type": "capsule",
                "fromto": f"{x0:.5f} {y0:.5f} {ring_z:.5f} {x1:.5f} {y1:.5f} {ring_z:.5f}",
                "size": "0.0055",
                "material": "target_ring_mat",
                "group": "2",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        if s_i % 2 == 0:
            ET.SubElement(
                ring_body,
                "geom",
                {
                    "name": f"target_ring_bead_{s_i:02d}",
                    "type": "sphere",
                    "pos": f"{x0:.5f} {y0:.5f} {ring_z:.5f}",
                    "size": "0.0095",
                    "material": "target_ring_mat",
                    "group": "2",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
    ET.SubElement(
        ring_body,
        "geom",
        {
            "name": "target_ring_cross_x",
            "type": "capsule",
            "fromto": f"{-ring_r:.5f} 0.00000 {ring_z:.5f} {ring_r:.5f} 0.00000 {ring_z:.5f}",
            "size": "0.0040",
            "material": "target_ring_mat",
            "group": "2",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        ring_body,
        "geom",
        {
            "name": "target_ring_cross_y",
            "type": "capsule",
            "fromto": f"0.00000 {-ring_r:.5f} {ring_z:.5f} 0.00000 {ring_r:.5f} {ring_z:.5f}",
            "size": "0.0040",
            "material": "target_ring_mat",
            "group": "2",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        ring_body,
        "geom",
        {
            "name": "target_ring_center",
            "type": "sphere",
            "pos": f"0.00000 0.00000 {ring_z + 0.006:.5f}",
            "size": "0.025",
            "material": "target_ring_mat",
            "group": "2",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        ring_body,
        "geom",
        {
            "name": "target_ring_heading_stem",
            "type": "capsule",
            "fromto": f"0.16000 0.00000 {ring_z:.5f} {ring_r + 0.14:.5f} 0.00000 {ring_z:.5f}",
            "size": "0.0070",
            "material": "target_ring_mat",
            "group": "2",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        ring_body,
        "geom",
        {
            "name": "target_ring_heading_tip",
            "type": "sphere",
            "pos": f"{ring_r + 0.14:.5f} 0.00000 {ring_z:.5f}",
            "size": "0.014",
            "material": "target_ring_mat",
            "group": "2",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    box_body = ET.SubElement(main_wb, "body", {"name": "carry_box", "pos": _fmt3(box_start_pos)})
    ET.SubElement(box_body, "freejoint", {"name": "carry_box_free"})
    ET.SubElement(
        box_body,
        "inertial",
        {"pos": "0 0 0", "mass": f"{box_spec.mass_kg:.6f}", "diaginertia": f"{ix:.6f} {iy:.6f} {iz:.6f}"},
    )
    ET.SubElement(
        box_body,
        "geom",
        {
            "name": "carry_box_geom",
            "type": "box",
            "size": f"{hx:.6f} {hy:.6f} {hz:.6f}",
            "material": "box_cardboard_mat",
            "priority": "1",
            "condim": "4",
            "friction": f"{mu_slide:.4f} {mu_tors:.5f} {mu_roll:.5f}",
            "solref": "0.010 1.0",
        },
    )

    # 6. Replace <actuator> with exact SDK-ordered effort-limited motors
    for old_act in list(root.findall("actuator")):
        root.remove(old_act)
    act_el = ET.SubElement(root, "actuator")
    for idx, jname in enumerate(JOINT_SDK_NAMES):
        eff = DEFAULT_EFFORT_LIMIT_LIST[idx]
        ET.SubElement(
            act_el,
            "motor",
            {
                "name": f"act_{jname}",
                "joint": jname,
                "ctrllimited": "true",
                "ctrlrange": f"{-eff:.3f} {eff:.3f}",
            },
        )

    return ET.tostring(root, encoding="unicode")


def build_carrybox_mjcf_xml(
    box_spec: BoxSpec,
    *,
    urdf_path: str | Path | None = None,
    box_start_pos: tuple[float, float, float] | None = None,
    target_pos: tuple[float, float, float] | None = None,
    target_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    robot_start_pos: tuple[float, float, float] = (0.0, 0.0, 0.78),
    allow_fallback: bool = True,
    use_smooth_lod: bool = True,
    render_quality: str = "balanced",
) -> str:
    """Build MuJoCo XML scene using the REAL Unitree G1 29-DoF STL model when installed."""
    hx, hy, hz = box_spec.half_extents
    b_pos = box_start_pos if box_start_pos is not None else (1.5, 0.0, hz)
    t_pos = target_pos if target_pos is not None else (2.8, 0.0, hz)

    g1_xml = find_official_g1_mjcf(urdf_path or box_spec.urdf_path)
    if g1_xml is not None:
        return _compose_official_g1_scene_xml(
            g1_xml,
            box_spec,
            box_start_pos=b_pos,
            target_pos=t_pos,
            target_quat=target_quat,
            robot_start_pos=robot_start_pos,
            use_smooth_lod=use_smooth_lod,
            render_quality=render_quality,
        )

    if not allow_fallback:
        raise FileNotFoundError(
            f"Official Unitree G1 MJCF/meshes not found at {DEFAULT_G1_MJCF_REL}."
        )

    # Procedural G1-proportioned fallback (only used if descriptions/robots/g1/ is absent)
    ix, iy, iz = box_spec.inertia_diag
    mu_slide, mu_tors, mu_roll = _resolve_box_mujoco_friction(box_spec)
    motor_lines = [
        f'    <motor name="act_{escape(jname)}" joint="{escape(jname)}" '
        f'ctrllimited="true" ctrlrange="{-DEFAULT_EFFORT_LIMIT_LIST[idx]:.3f} {DEFAULT_EFFORT_LIMIT_LIST[idx]:.3f}"/>'
        for idx, jname in enumerate(JOINT_SDK_NAMES)
    ]
    motors_xml = "\n".join(motor_lines)
    arm = DEFAULT_ARMATURE_LIST

    def _fallback_hand_body_xml(side: str, sign: float) -> str:
        in_a = _hand_inertial_attrs(sign)
        geoms_xml = "".join(
            "<geom "
            + " ".join(f'{k}="{escape(v)}"' for k, v in g.items() if k not in ("rgba", "group"))
            + ' material="robot_dark_mat"/>'
            for g in _hand_collider_specs(side, sign)
        )
        return (
            f'<body name="{side}_rubber_hand" pos="0.0415 {0.003 * sign:.4f} 0.0">'
            f'<inertial pos="{in_a["pos"]}" mass="{in_a["mass"]}" fullinertia="{in_a["fullinertia"]}"/>'
            f"{geoms_xml}</body>"
        )

    left_hand_xml = _fallback_hand_body_xml("left", 1.0)
    right_hand_xml = _fallback_hand_body_xml("right", -1.0)

    return f"""<mujoco model="sugar_g1_carrybox_unified_fallback">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{SIM_DT:.6f}" gravity="0 0 -9.81" integrator="implicitfast" iterations="50" ls_iterations="10"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.65 0.65 0.65" specular="0.2 0.2 0.2"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512" rgb1="0.88 0.90 0.92" rgb2="0.78 0.81 0.85"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="12 12" reflectance="0.08"/>
    <material name="robot_body_mat" rgba="0.7 0.7 0.7 1"/>
    <material name="robot_dark_mat" rgba="0.2 0.2 0.2 1"/>
    <material name="box_cardboard_mat" rgba="0.76 0.57 0.36 1"/>
    <material name="box_tape_mat" rgba="0.93 0.87 0.72 1"/>
    <material name="box_front_mat" rgba="0.82 0.24 0.18 1"/>
    <material name="target_mat" rgba="0.18 0.78 0.38 0.30"/>
  </asset>
  <worldbody>
    <light pos="2.0 -2.0 4.5" dir="-0.3 0.3 -1.0" directional="true" castshadow="true"/>
    <geom name="ground" type="plane" size="25 25 0.1" material="floor_mat" friction="1.0 0.005 0.0001"/>
    <site name="target_site" type="box" pos="{_fmt3(t_pos)}" quat="{_fmt4(target_quat)}" size="{hx:.5f} {hy:.5f} {hz:.5f}" material="target_mat"/>
    <body name="carry_box" pos="{_fmt3(b_pos)}">
      <freejoint name="carry_box_free"/>
      <inertial pos="0 0 0" mass="{box_spec.mass_kg:.6f}" diaginertia="{ix:.6f} {iy:.6f} {iz:.6f}"/>
      <geom name="carry_box_geom" type="box" size="{hx:.6f} {hy:.6f} {hz:.6f}" material="box_cardboard_mat" priority="1" condim="4" friction="{mu_slide:.4f} {mu_tors:.5f} {mu_roll:.5f}" solref="0.010 1.0"/>
      <geom name="carry_box_top_tape" type="box" pos="0 0 {hz + 0.001:.6f}" size="{hx * 0.92:.6f} {hy * 0.22:.6f} 0.001" material="box_tape_mat" contype="0" conaffinity="0"/>
      <geom name="carry_box_front_badge" type="box" pos="{-(hx + 0.001):.6f} 0 0" size="0.001 {hy * 0.45:.6f} {hz * 0.30:.6f}" material="box_front_mat" contype="0" conaffinity="0"/>
    </body>
    <body name="pelvis" pos="{_fmt3(robot_start_pos)}">
      <freejoint name="floating_base_joint"/>
      <camera name="track_cam" mode="trackcom" pos="0.3 -2.4 0.9" xyaxes="1 0 0 0 0.32 0.95"/>
      <inertial pos="0 0 0" mass="3.8" diaginertia="0.015 0.012 0.012"/>
      <geom type="box" size="0.075 0.10 0.055" material="robot_dark_mat"/>
      <body name="left_hip_pitch_link" pos="0.0 0.064452 -0.1027"><joint name="left_hip_pitch_joint" axis="0 1 0" range="-2.5307 2.8798" armature="{arm[0]:.5f}"/><inertial pos="0 0 0" mass="1.35" diaginertia="0.002 0.002 0.001"/>
        <body name="left_hip_roll_link" pos="0.0 0.052 -0.030465"><joint name="left_hip_roll_joint" axis="1 0 0" range="-0.5236 2.9671" armature="{arm[1]:.5f}"/><inertial pos="0 0 -0.05" mass="1.5" diaginertia="0.003 0.003 0.002"/><geom type="capsule" fromto="0 0 0 0 0 -0.24" size="0.042" material="robot_body_mat"/>
          <body name="left_hip_yaw_link" pos="0.025001 0.0 -0.12412"><joint name="left_hip_yaw_joint" axis="0 0 1" range="-2.7576 2.7576" armature="{arm[2]:.5f}"/><inertial pos="0 0 -0.05" mass="1.7" diaginertia="0.007 0.007 0.002"/>
            <body name="left_knee_link" pos="-0.078273 0.0021489 -0.17734"><joint name="left_knee_joint" axis="0 1 0" range="-0.087267 2.8798" armature="{arm[3]:.5f}"/><inertial pos="0 0 -0.12" mass="1.93" diaginertia="0.011 0.011 0.002"/><geom type="capsule" fromto="0 0 0 0 0 -0.28" size="0.036" material="robot_body_mat"/>
              <body name="left_ankle_pitch_link" pos="0.0 -9.4445e-05 -0.30001"><joint name="left_ankle_pitch_joint" axis="0 1 0" range="-0.87267 0.5236" armature="{arm[4]:.5f}"/><inertial pos="0 0 0" mass="0.074" diaginertia="0.0001 0.0001 0.0001"/>
                <body name="left_ankle_roll_link" pos="0.0 0.0 -0.017558"><joint name="left_ankle_roll_joint" axis="1 0 0" range="-0.2618 0.2618" armature="{arm[5]:.5f}"/><inertial pos="0.026 0 -0.016" mass="0.608" diaginertia="0.002 0.002 0.0003"/><geom name="left_foot_geom" type="box" pos="0.025 0 -0.015" size="0.085 0.035 0.015" material="robot_dark_mat"/></body>
              </body>
            </body>
          </body>
        </body>
      </body>
      <body name="right_hip_pitch_link" pos="0.0 -0.064452 -0.1027"><joint name="right_hip_pitch_joint" axis="0 1 0" range="-2.5307 2.8798" armature="{arm[6]:.5f}"/><inertial pos="0 0 0" mass="1.35" diaginertia="0.002 0.002 0.001"/>
        <body name="right_hip_roll_link" pos="0.0 -0.052 -0.030465"><joint name="right_hip_roll_joint" axis="1 0 0" range="-2.9671 0.5236" armature="{arm[7]:.5f}"/><inertial pos="0 0 -0.05" mass="1.5" diaginertia="0.003 0.003 0.002"/><geom type="capsule" fromto="0 0 0 0 0 -0.24" size="0.042" material="robot_body_mat"/>
          <body name="right_hip_yaw_link" pos="0.025001 0.0 -0.12412"><joint name="right_hip_yaw_joint" axis="0 0 1" range="-2.7576 2.7576" armature="{arm[8]:.5f}"/><inertial pos="0 0 -0.05" mass="1.7" diaginertia="0.007 0.007 0.002"/>
            <body name="right_knee_link" pos="-0.078273 -0.0021489 -0.17734"><joint name="right_knee_joint" axis="0 1 0" range="-0.087267 2.8798" armature="{arm[9]:.5f}"/><inertial pos="0 0 -0.12" mass="1.93" diaginertia="0.011 0.011 0.002"/><geom type="capsule" fromto="0 0 0 0 0 -0.28" size="0.036" material="robot_body_mat"/>
              <body name="right_ankle_pitch_link" pos="0.0 9.4445e-05 -0.30001"><joint name="right_ankle_pitch_joint" axis="0 1 0" range="-0.87267 0.5236" armature="{arm[10]:.5f}"/><inertial pos="0 0 0" mass="0.074" diaginertia="0.0001 0.0001 0.0001"/>
                <body name="right_ankle_roll_link" pos="0.0 0.0 -0.017558"><joint name="right_ankle_roll_joint" axis="1 0 0" range="-0.2618 0.2618" armature="{arm[11]:.5f}"/><inertial pos="0.026 0 -0.016" mass="0.608" diaginertia="0.002 0.002 0.0003"/><geom name="right_foot_geom" type="box" pos="0.025 0 -0.015" size="0.085 0.035 0.015" material="robot_dark_mat"/></body>
              </body>
            </body>
          </body>
        </body>
      </body>
      <body name="waist_yaw_link"><joint name="waist_yaw_joint" axis="0 0 1" range="-2.618 2.618" armature="{arm[12]:.5f}"/><inertial pos="0 0 0.02" mass="0.214" diaginertia="0.0002 0.0002 0.0002"/>
        <body name="waist_roll_link" pos="-0.0039635 0.0 0.044"><joint name="waist_roll_joint" axis="1 0 0" range="-0.52 0.52" armature="{arm[13]:.5f}"/><inertial pos="0 0 0" mass="0.086" diaginertia="0.0001 0.0001 0.0001"/>
          <body name="torso_link"><joint name="waist_pitch_joint" axis="0 1 0" range="-0.52 0.52" armature="{arm[14]:.5f}"/><inertial pos="0 0 0.18" mass="7.818" diaginertia="0.12 0.11 0.03"/><camera name="d435_depth" pos="{_d435_camera_mjcf_attrs()['pos']}" xyaxes="{_d435_camera_mjcf_attrs()['xyaxes']}" fovy="58"/><camera name="gemini335_color" pos="{_gemini335_camera_mjcf_attrs()['pos']}" xyaxes="{_gemini335_camera_mjcf_attrs()['xyaxes']}" fovy="{_gemini335_camera_mjcf_attrs()['fovy']}"/><geom type="box" pos="0 0 0.18" size="0.085 0.115 0.16" material="robot_body_mat"/><geom type="sphere" pos="0.01 0 0.42" size="0.075" material="robot_dark_mat"/>
            <body name="left_shoulder_pitch_link" pos="0.0039563 0.10022 0.24778"><joint name="left_shoulder_pitch_joint" axis="0 1 0" range="-3.0892 2.6704" armature="{arm[15]:.5f}"/><inertial pos="0 0.03 0" mass="0.718" diaginertia="0.0005 0.0005 0.0004"/>
              <body name="left_shoulder_roll_link" pos="0.0 0.038 -0.013831"><joint name="left_shoulder_roll_joint" axis="1 0 0" range="-1.5882 2.2515" armature="{arm[16]:.5f}"/><inertial pos="0 0 -0.06" mass="0.643" diaginertia="0.0007 0.0006 0.0004"/><geom type="capsule" fromto="0 0 0 0 0 -0.17" size="0.03" material="robot_body_mat"/>
                <body name="left_shoulder_yaw_link" pos="0.0 0.00624 -0.1032"><joint name="left_shoulder_yaw_joint" axis="0 0 1" range="-2.618 2.618" armature="{arm[17]:.5f}"/><inertial pos="0 0 -0.07" mass="0.734" diaginertia="0.001 0.001 0.0004"/>
                  <body name="left_elbow_link" pos="0.015783 0.0 -0.080518"><joint name="left_elbow_joint" axis="0 1 0" range="-1.0472 2.0944" armature="{arm[18]:.5f}"/><inertial pos="0.06 0 0" mass="0.6" diaginertia="0.0005 0.0005 0.0003"/><geom type="capsule" fromto="0 0 0 0.14 0 0" size="0.026" material="robot_body_mat"/>
                    <body name="left_wrist_roll_link" pos="0.100 0.00188791 -0.010"><joint name="left_wrist_roll_joint" axis="1 0 0" range="-1.97222 1.97222" armature="{arm[19]:.5f}"/><inertial pos="0.02 0 0" mass="0.085" diaginertia="0.0001 0.0001 0.0001"/>
                      <body name="left_wrist_pitch_link" pos="0.038 0.0 0.0"><joint name="left_wrist_pitch_joint" axis="0 1 0" range="-1.61443 1.61443" armature="{arm[20]:.5f}"/><inertial pos="0.02 0 0" mass="0.484" diaginertia="0.0004 0.0004 0.0002"/>
                        <body name="left_wrist_yaw_link" pos="0.046 0.0 0.0"><joint name="left_wrist_yaw_joint" axis="0 0 1" range="-1.61443 1.61443" armature="{arm[21]:.5f}"/><inertial pos="0.05 0 0" mass="0.25" diaginertia="0.0006 0.0005 0.0002"/>
                          {left_hand_xml}
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
            <body name="right_shoulder_pitch_link" pos="0.0039563 -0.10021 0.24778"><joint name="right_shoulder_pitch_joint" axis="0 1 0" range="-3.0892 2.6704" armature="{arm[22]:.5f}"/><inertial pos="0 -0.03 0" mass="0.718" diaginertia="0.0005 0.0005 0.0004"/>
              <body name="right_shoulder_roll_link" pos="0.0 -0.038 -0.013831"><joint name="right_shoulder_roll_joint" axis="1 0 0" range="-2.2515 1.5882" armature="{arm[23]:.5f}"/><inertial pos="0 0 -0.06" mass="0.643" diaginertia="0.0007 0.0006 0.0004"/><geom type="capsule" fromto="0 0 0 0 0 -0.17" size="0.03" material="robot_body_mat"/>
                <body name="right_shoulder_yaw_link" pos="0.0 -0.00624 -0.1032"><joint name="right_shoulder_yaw_joint" axis="0 0 1" range="-2.618 2.618" armature="{arm[24]:.5f}"/><inertial pos="0 0 -0.07" mass="0.734" diaginertia="0.001 0.001 0.0004"/>
                  <body name="right_elbow_link" pos="0.015783 0.0 -0.080518"><joint name="right_elbow_joint" axis="0 1 0" range="-1.0472 2.0944" armature="{arm[25]:.5f}"/><inertial pos="0.06 0 0" mass="0.6" diaginertia="0.0005 0.0005 0.0003"/><geom type="capsule" fromto="0 0 0 0.14 0 0" size="0.026" material="robot_body_mat"/>
                    <body name="right_wrist_roll_link" pos="0.100 -0.00188791 -0.010"><joint name="right_wrist_roll_joint" axis="1 0 0" range="-1.97222 1.97222" armature="{arm[26]:.5f}"/><inertial pos="0.02 0 0" mass="0.085" diaginertia="0.0001 0.0001 0.0001"/>
                      <body name="right_wrist_pitch_link" pos="0.038 0.0 0.0"><joint name="right_wrist_pitch_joint" axis="0 1 0" range="-1.61443 1.61443" armature="{arm[27]:.5f}"/><inertial pos="0.02 0 0" mass="0.484" diaginertia="0.0004 0.0004 0.0002"/>
                        <body name="right_wrist_yaw_link" pos="0.046 0.0 0.0"><joint name="right_wrist_yaw_joint" axis="0 0 1" range="-1.61443 1.61443" armature="{arm[28]:.5f}"/><inertial pos="0.05 0 0" mass="0.25" diaginertia="0.0006 0.0005 0.0002"/>
                          {right_hand_xml}
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
{motors_xml}
  </actuator>
</mujoco>
"""


def write_carrybox_mjcf(
    output_xml: str | Path,
    box_spec: BoxSpec,
    **kwargs,
) -> Path:
    out = Path(output_xml)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_carrybox_mjcf_xml(box_spec, **kwargs), encoding="utf-8")
    return out
