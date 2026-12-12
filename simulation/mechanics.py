"""MuJoCo model and motor interface for one tendon-driven section."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


MODEL = Path(__file__).with_name("models") / "tentacle.xml"


@dataclass(frozen=True)
class Physics:
    cable_stiffness: float = 550.0  # N/m
    pretension: float = 0.8  # N per cable at the straight reference pose
    control_period: float = 0.04  # s


class Tentacle:
    def __init__(self, path=MODEL, physics=None, *, assembly=None):
        physics = physics or Physics(**(assembly.physics if assembly else {}))
        values = (physics.cable_stiffness, physics.control_period, physics.pretension)
        if not np.isfinite(values).all() or min(values[:2]) <= 0 or physics.pretension < 0:
            raise ValueError("Invalid cable or timing parameters")
        self.assembly_key = assembly.key if assembly else None
        self.model = assembly.compile() if assembly else mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.servo = self.model.actuator("servo").id
        self.spool = self.model.joint("spool_travel")
        self.tip_id = self.model.site("tip").id
        self.target_id = self.model.body("target").mocapid[0]
        self.cables = [self.model.tendon(name).id for name in ("left_cable", "right_cable")]
        self.frame_skip = max(1, round(physics.control_period / self.model.opt.timestep))
        self.dt = self.frame_skip * self.model.opt.timestep
        mujoco.mj_forward(self.model, self.data)
        self.rest_length = (
            self.data.ten_length[self.cables] - physics.pretension / physics.cable_stiffness
        )
        if np.any(self.rest_length <= 0):
            raise ValueError("Cable pretension exceeds the reference cable length")
        # A spatial tendon with a [0, L] spring deadband pulls only above L.
        self.model.tendon_lengthspring[self.cables, 0] = 0
        self.model.tendon_lengthspring[self.cables, 1] = self.rest_length
        self.model.tendon_stiffness[self.cables] = physics.cable_stiffness
        self.reset()

    @property
    def tip(self):
        return self.data.site_xpos[self.tip_id].copy()

    @property
    def tension(self):
        stretch = self.data.ten_length[self.cables] - self.rest_length
        return self.model.tendon_stiffness[self.cables] * np.maximum(stretch, 0)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def set_target(self, target):
        self.data.mocap_pos[self.target_id] = target
        mujoco.mj_forward(self.model, self.data)

    def advance(self, command, frames=1):
        lower, upper = self.model.actuator_ctrlrange[self.servo]
        command = float(np.clip(command, -1.0, 1.0))
        self.data.ctrl[self.servo] = np.interp(command, [-1, 0, 1], [lower, 0, upper])
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip * frames)
        mujoco.mj_forward(self.model, self.data)

    def workspace(self, samples=81):
        """Measure the equilibrium curve of the single motor from a neutral start."""
        commands = np.linspace(-0.88, 0.88, samples)
        points = []
        for command in commands:
            self.reset()
            self.advance(command, frames=max(1, round(2.0 / self.dt)))
            if self.data.warning.number.any():
                raise ValueError(f"Unstable assembly at servo command {command:.3f}")
            points.append(self.tip)
        self.reset()
        return commands, np.array(points)
