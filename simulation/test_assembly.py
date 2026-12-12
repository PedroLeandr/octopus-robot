"""Regression coverage for CAD import, independent collisions and actuated routing."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np
import trimesh

from simulation.assembly import load_assembly
from simulation.mechanics import MODEL, Tentacle


EXAMPLE = MODEL.with_name("assembly.example.json")


def make_stl_fixture(folder):
    config = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    part = config["parts"][1]
    visual = trimesh.creation.box(extents=[24, 21, 49])
    collision = trimesh.creation.box(extents=[18, 18, 42])
    (folder / "visual.stl").write_text(trimesh.exchange.stl.export_stl_ascii(visual), encoding="ascii")
    (folder / "collision.stl").write_bytes(trimesh.exchange.stl.export_stl(collision))
    part["visual"] = [
        {"stl": "visual.stl", "pos": [0, 0, -.025]},
        {"stl": "visual.stl", "pos": [.01, 0, -.025], "scale": [.25, .25, .25]},
    ]
    part["collision"] = [{"stl": "collision.stl", "pos": [0, 0, -.025]}]
    part["mass_kg"] = .018
    path = folder / "test_assembly.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


class AssemblyTest(unittest.TestCase):
    def test_meshes_mass_and_cable_routing(self):
        with TemporaryDirectory() as directory:
            path = make_stl_fixture(Path(directory))
            assembly = load_assembly(path, MODEL)
            robot = Tentacle(assembly=assembly)
            model, data = robot.model, robot.data
            self.assertEqual(len(assembly.assets), 2)
            self.assertEqual(model.nmesh, 3)
            self.assertEqual(model.nu, 1)
            self.assertAlmostEqual(model.body("vertebra_2").mass[0], .018)
            visuals = [model.geom(f"vertebra_2_visual_{index}") for index in range(2)]
            for geom in visuals:
                self.assertEqual(geom.contype[0], 0)
                self.assertEqual(geom.conaffinity[0], 0)
            collider = model.geom("vertebra_2_collision_0")
            self.assertGreater(collider.contype[0], 0)
            self.assertEqual(collider.group[0], 3)
            mesh = model.mesh(visuals[0].dataid[0])
            start, count = mesh.vertadr[0], mesh.vertnum[0]
            extents = np.ptp(model.mesh_vert[start:start + count], axis=0)
            np.testing.assert_allclose(sorted(extents), [.021, .024, .049], atol=1e-6)

            neutral = data.ten_length.copy()
            data.qpos[robot.spool.qposadr[0]] = .01
            mujoco.mj_forward(model, data)
            np.testing.assert_allclose(data.ten_length - neutral, [.01, -.01], atol=1e-8)
            _, points = robot.workspace(samples=9)
            self.assertGreater(np.ptp(points[:, 0]), .1)

            original = assembly.key
            (path.parent / "collision.stl").write_bytes(
                trimesh.exchange.stl.export_stl(trimesh.creation.box(extents=[17, 18, 42]))
            )
            self.assertNotEqual(load_assembly(path, MODEL).key, original)


if __name__ == "__main__":
    unittest.main()
