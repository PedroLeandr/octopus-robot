"""Build the one-servo mechanism from an assembly description and STL files."""

from dataclasses import dataclass, field
import hashlib
from io import BytesIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh


@dataclass
class Assembly:
    xml: str
    assets: dict[str, bytes]
    masses: dict[str, float]
    physics: dict
    key: str

    def compile(self):
        model = mujoco.MjModel.from_xml_string(self.xml, self.assets)
        for name, mass in self.masses.items():
            body = model.body(name)
            body.inertia[:] *= mass / body.mass[0]
            body.mass[0] = mass
        if self.masses:
            mujoco.mj_setConst(model, mujoco.MjData(model))
        return model


def numbers(values):
    return " ".join(f"{float(value):.16g}" for value in values)


def vector(values, size, label):
    values = np.asarray(values, dtype=float)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"{label} must contain {size} finite numbers")
    return values


def positive(value, label):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return value


def nonnegative(value, label):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be non-negative and finite")
    return value


def placement(element, config):
    for key in ("pos", "euler_deg"):
        if key in config:
            value = vector(config[key], 3, key)
            element.set("euler" if key == "euler_deg" else key,
                        numbers(np.deg2rad(value) if key == "euler_deg" else value))


@dataclass
class MeshAssets:
    folder: Path
    xml: ET.Element
    units: float
    files: dict[str, bytes] = field(default_factory=dict)
    sources: dict[Path, str] = field(default_factory=dict)
    entries: dict[tuple, str] = field(default_factory=dict)

    def mesh(self, config):
        path = (self.folder / config["stl"]).resolve()
        if path.suffix.lower() != ".stl":
            raise ValueError(f"Expected an STL file: {path}")
        scale = vector(config.get("scale", [1, 1, 1]), 3, "mesh scale") * self.units
        if np.any(scale <= 0):
            raise ValueError(f"Mesh scale must be positive: {path}")
        key = (path, *scale)
        if key not in self.entries:
            if path not in self.sources:
                try:
                    mesh = trimesh.load_mesh(BytesIO(path.read_bytes()), file_type="stl", process=False)
                    if len(mesh.faces) < 4 or not np.isfinite(mesh.vertices).all():
                        raise ValueError("a finite, three-dimensional triangular mesh is required")
                    filename = f"mesh_{len(self.files)}.stl"
                    self.files[filename] = trimesh.exchange.stl.export_stl(mesh)
                    self.sources[path] = filename
                except (OSError, ValueError, IndexError) as error:
                    raise ValueError(f"Cannot import STL {path}: {error}") from error
            name = f"asset_{len(self.entries)}"
            ET.SubElement(self.xml, "mesh", name=name, file=self.sources[path], scale=numbers(scale))
            self.entries[key] = name
        return self.entries[key]


def geometry(body, config, assets, *, visual, index, density):
    name = config.get("name", f"{body.get('name')}_{'visual' if visual else 'collision'}_{index}")
    geom = ET.SubElement(body, "geom", name=name)
    placement(geom, config)
    if "stl" in config:
        geom.set("type", "mesh")
        geom.set("mesh", assets.mesh(config))
    else:
        shape = config["type"]
        sizes = {"sphere": 1, "capsule": 2, "cylinder": 2, "box": 3, "ellipsoid": 3}
        if shape not in sizes:
            raise ValueError(f"{name}: unsupported geometry {shape}")
        geom.set("type", shape)
        if "fromto" in config:
            if shape not in ("capsule", "cylinder"):
                raise ValueError(f"{name}: fromto requires a capsule or a cylinder")
            geom.set("fromto", numbers(vector(config["fromto"], 6, f"{name} fromto")))
            geom.set("size", numbers([positive(config["size"][0], f"{name} radius")]))
        else:
            size = vector(config["size"], sizes[shape], f"{name} size")
            if np.any(size <= 0):
                raise ValueError(f"{name}: size must be positive")
            geom.set("size", numbers(size))
    if visual:
        geom.attrib.update(group="2", contype="0", conaffinity="0", mass="0")
        geom.set("rgba", numbers(vector(config.get("rgba", [.13, .66, .75, 1]), 4, f"{name} rgba")))
    else:
        geom.attrib.update(group="3", rgba="0 0 0 0")
        geom.set("density", numbers([positive(config.get("density", density), f"{name} density")]))
        geom.set("friction", numbers(vector(config.get("friction", [.35, .005, .0001]), 3, f"{name} friction")))


def add_site(parent, name, pos):
    return ET.SubElement(parent, "site", name=name, pos=numbers(vector(pos, 3, name)), size=".0015")


def add_part(parent, part, assets, density):
    body = ET.SubElement(parent, "body", name=part["name"])
    placement(body, part)
    if "joint" in part:
        config = part["joint"]
        limits = vector(config["range_deg"], 2, "joint range_deg")
        if not limits[0] < limits[1] or not limits[0] <= 0 <= limits[1]:
            raise ValueError(f"{part['name']}: joint range must include the reference pose at 0 degrees")
        joint = ET.SubElement(body, "joint", name=config.get("name", f"{part['name']}_hinge"),
                              attrib={"class": "passive"}, range=numbers(np.deg2rad(limits)))
        for key in ("axis", "pos"):
            if key in config:
                joint.set(key, numbers(vector(config[key], 3, f"joint {key}")))
        for key in ("stiffness", "damping", "frictionloss", "armature"):
            if key in config:
                joint.set(key, numbers([nonnegative(config[key], f"{part['name']} joint {key}")]))
    for name, pos in part.get("sites", {}).items():
        add_site(body, name, pos)
    for index, config in enumerate(part.get("visual", [])):
        geometry(body, config, assets, visual=True, index=index, density=density)
    for index, config in enumerate(part.get("collision", [])):
        geometry(body, config, assets, visual=False, index=index, density=density)
    if "inertia" in part:
        config = part["inertia"]
        inertia = ET.SubElement(body, "inertial", mass=numbers([positive(part["mass_kg"], "mass_kg")]))
        inertia.set("diaginertia", numbers(vector(config["diagonal_kg_m2"], 3, "diagonal_kg_m2")))
        placement(inertia, config)
        inertia.attrib.setdefault("pos", "0 0 0")
    elif not part.get("collision") and ("joint" in part or "mass_kg" in part):
        raise ValueError(f"{part['name']}: provide collision geometry or explicit inertia")
    return body


def configure_servo(root, config, guides):
    radius = positive(config["drum_radius_m"], "drum radius")
    angles = vector(config["angle_range_deg"], 2, "servo angle range")
    if not angles[0] < 0 < angles[1]:
        raise ValueError("Servo angle range must straddle zero")
    travel = np.deg2rad(angles) * radius
    axis = vector(config.get("axis", [1, 0, 0]), 3, "spool axis")
    axis /= positive(np.linalg.norm(axis), "spool axis norm")
    spool = root.find("./worldbody/body[@name='servo_spool']")
    origin = np.mean([guides["left"], guides["right"]], axis=0)
    spool.set("pos", numbers(origin))
    slide = spool.find("joint")
    slide.set("axis", numbers(axis))
    slide.set("range", numbers(travel * 1.125))
    drag = nonnegative(config.get("drag_nm_s_per_rad", 0.000065), "servo drag")
    slide.set("damping", numbers([drag / radius**2]))
    if "rotor_inertia_kg_m2" in config:
        mass = positive(config["rotor_inertia_kg_m2"], "rotor inertia") / radius**2
        spool.find("inertial").set("mass", numbers([mass]))
    for side, sign in (("left", 1), ("right", -1)):
        clearance = positive(config["anchor_clearance_m"][side], f"{side} anchor clearance")
        max_retraction = -travel[0] if sign == 1 else travel[1]
        if clearance <= max_retraction * 1.125:
            raise ValueError(f"{side}: anchor clearance must exceed the corresponding slide travel")
        spool.find(f"./site[@name='{side}_spool']").set(
            "pos", numbers(guides[side] - origin + sign * clearance * axis)
        )
    servo = root.find("./actuator/position")
    torque = positive(config["max_torque_nm"], "servo max torque")
    servo.set("forcerange", numbers(np.array([-torque, torque]) / radius))
    servo.set("ctrlrange", numbers(travel))
    servo.set("kp", numbers([positive(config["kp_nm_per_rad"], "servo kp") / radius**2]))
    servo.set("kv", numbers([nonnegative(config["kd_nm_s_per_rad"], "servo kd") / radius**2]))


def load_assembly(path, template):
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        return build_assembly(config, path.parent, template)
    except (OSError, TypeError, KeyError, ValueError, IndexError) as error:
        raise ValueError(f"Invalid assembly {path}: {error}") from error


def build_assembly(config, folder, template):
    root = ET.parse(template).getroot()
    root.set("model", config.get("name", "custom_tentacle"))
    world = root.find("worldbody")
    for body in list(world.findall("body")):
        if body.get("name").startswith("vertebra_"):
            world.remove(body)
    option = root.find("option")
    if "gravity" in config:
        option.set("gravity", numbers(vector(config["gravity"], 3, "gravity")))
    if "timestep_s" in config:
        option.set("timestep", numbers([positive(config["timestep_s"], "timestep_s")]))
    # Frame the imported geometry automatically, using its compiled dimensions.
    root.remove(root.find("statistic"))
    units = {"mm": .001, "cm": .01, "m": 1}[config.get("stl_units", "mm")]
    assets = MeshAssets(folder, ET.SubElement(root, "asset"), units)
    density = positive(config.get("density_kg_m3", 1240), "density_kg_m3")
    masses = {}
    parent = world
    for part in config["parts"]:
        parent = add_part(parent, part, assets, density)
        if "mass_kg" in part and "inertia" not in part:
            masses[part["name"]] = positive(part["mass_kg"], "mass_kg")
    if parent is world:
        raise ValueError("The assembly must contain at least one part")
    tip = add_site(parent, "tip", config["tip"])
    tip.attrib.update(size=".005", rgba="1 .85 .2 1")

    guides = {}
    for side in ("left", "right"):
        route = config["cables"][side]
        guides[side] = vector(route["base_guide"], 3, f"{side} base guide")
        world.find(f"./site[@name='{side}_guide']").set("pos", numbers(guides[side]))
        cable = root.find(f"./tendon/spatial[@name='{side}_cable']")
        del cable[2:]
        cable.attrib.pop("stiffness")
        cable.attrib.pop("springlength")
        if not route["sites"]:
            raise ValueError(f"{side}: route needs at least one anchor site")
        for name in route["sites"]:
            ET.SubElement(cable, "site", site=name)
    configure_servo(root, config["servo"], guides)
    if config.get("contact_pairs"):
        contact = ET.SubElement(root, "contact")
        for first, second in config["contact_pairs"]:
            ET.SubElement(contact, "pair", geom1=first, geom2=second)

    xml = ET.tostring(root, encoding="unicode")
    fingerprint = hashlib.sha256(xml.encode() + json.dumps(config, sort_keys=True).encode())
    for content in assets.files.values():
        fingerprint.update(hashlib.sha256(content).digest())
    return Assembly(xml, assets.files, masses, config.get("physics", {}), fingerprint.hexdigest())
