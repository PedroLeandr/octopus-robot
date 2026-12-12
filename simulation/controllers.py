"""Conventional feedback controller using the measured equilibrium curve."""

import numpy as np


class ConventionalController:
    def __init__(self, env):
        self.env = env
        self.axis = int(np.argmax(np.ptp(env.points, axis=0)))
        order = np.argsort(env.points[:, self.axis])
        self.lateral_positions = env.points[order, self.axis]
        self.commands = env.commands[order]
        self.previous_x = None

    def __call__(self, _observation):
        target_x = self.env.target[self.axis]
        current_x = self.env.robot.tip[self.axis]
        velocity = 0.0 if self.previous_x is None else (
            (current_x - self.previous_x) / self.env.robot.dt
        )
        self.previous_x = current_x
        feedforward = np.interp(target_x, self.lateral_positions, self.commands)
        span = np.ptp(self.lateral_positions)
        slope = (self.commands[-1] - self.commands[0]) / span if span > 1e-9 else 0
        command = feedforward + slope * (0.25 * (target_x - current_x) - 0.025 * velocity)
        return np.array([np.clip(command, -1.0, 1.0)], dtype=np.float32)
