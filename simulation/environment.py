"""Gymnasium goal-reaching task for the tentacle."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .mechanics import MODEL, Tentacle


class TentacleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, model_path=MODEL, physics=None, horizon=100, tolerance=0.010,
                 workspace=None, *, assembly=None):
        self.robot = Tentacle(model_path, physics, assembly=assembly)
        self.commands, self.points = self.robot.workspace() if workspace is None else workspace
        self.horizon = horizon
        self.tolerance = tolerance
        self.action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
        size = self.robot.model.nq + self.robot.model.nv + len(self.robot.cables) + 6
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)

    def _observe(self):
        data = self.robot.data
        return np.concatenate((
            data.qpos, data.qvel * 0.1, self.robot.tension * 0.1,
            self.robot.tip * 5, (self.target - self.robot.tip) * 5,
        )).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.robot.reset()
        if "target" in options:
            self.target = np.asarray(options["target"], dtype=float)
            if self.target.shape != (3,) or not np.isfinite(self.target).all():
                raise ValueError("Target must contain three finite coordinates in metres")
        else:
            command = self.np_random.uniform(self.commands[0], self.commands[-1])
            self.target = np.array([
                np.interp(command, self.commands, axis) for axis in self.points.T
            ])
        self.robot.set_target(self.target)
        self.steps = self.held = 0
        self.previous_action = 0.0
        return self._observe(), {}

    def step(self, action):
        command = float(np.clip(action[0], -1, 1))
        self.robot.advance(command)
        self.steps += 1
        distance = float(np.linalg.norm(self.target - self.robot.tip))
        self.held = self.held + 1 if distance <= self.tolerance else 0
        success = self.held >= 5
        reward = -20 * distance - 0.12 * (command - self.previous_action) ** 2
        self.previous_action = command
        if success:
            reward += 5.0
        return self._observe(), reward, success, self.steps >= self.horizon and not success, {
            "distance_m": distance, "is_success": success
        }
