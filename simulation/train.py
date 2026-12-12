"""Train PPO and save checkpoints, validation scores and TensorBoard events."""

import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from .assembly import load_assembly
from .environment import TentacleEnv
from .mechanics import MODEL, Tentacle


ROOT = Path(__file__).resolve().parent


class Throughput(BaseCallback):
    def __init__(self, physics_steps):
        super().__init__()
        self.physics_steps = physics_steps

    def _on_rollout_start(self):
        self.started = perf_counter()
        self.start_steps = self.num_timesteps

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        rate = (self.num_timesteps - self.start_steps) / (perf_counter() - self.started)
        self.logger.record("throughput/control_steps_per_second", rate)
        self.logger.record("throughput/physics_steps_per_second", rate * self.physics_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--config", type=Path, help="JSON assembly describing the physical parts")
    parser.add_argument("--resume", type=Path, help="Continue from a saved PPO checkpoint")
    args = parser.parse_args()
    if min(args.steps, args.envs) < 1:
        parser.error("--steps and --envs must be positive")

    try:
        assembly = load_assembly(args.config, MODEL) if args.config else None
        robot = Tentacle(assembly=assembly)
        workspace = robot.workspace()
        if np.max(np.ptp(workspace[1], axis=0)) < 1e-6:
            parser.error("The servo sweep did not produce different tip positions")
    except ValueError as error:
        parser.error(str(error))

    torch.set_num_threads(1)
    run = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    checkpoints = ROOT / "checkpoints" / run
    checkpoints.mkdir(parents=True)

    def make_env():
        env = TentacleEnv(workspace=workspace, assembly=assembly)
        return Monitor(env, info_keywords=("is_success", "distance_m"))

    training = DummyVecEnv([make_env for _ in range(args.envs)])
    validation = DummyVecEnv([make_env])
    validation.seed(args.seed + 20_000)
    callbacks = [
        CheckpointCallback(max(1, 25_000 // args.envs), str(checkpoints), "ppo"),
        EvalCallback(
            validation,
            best_model_save_path=str(checkpoints),
            log_path=str(checkpoints),
            eval_freq=max(1, min(10_000, args.steps) // args.envs),
            n_eval_episodes=40,
            deterministic=True,
        ),
        Throughput(robot.frame_skip),
    ]
    try:
        logs = str(ROOT / "logs")
        if args.resume:
            agent = PPO.load(args.resume, device="cpu", env=training,
                             tensorboard_log=logs, seed=args.seed)
            if getattr(agent, "assembly_key", None) != robot.assembly_key:
                parser.error("Checkpoint belongs to a different assembly")
        else:
            agent = PPO(
                "MlpPolicy", training, device="cpu", seed=args.seed, verbose=1,
                n_steps=512, batch_size=128, gamma=0.98, learning_rate=0.0003,
                tensorboard_log=logs,
            )
        agent.assembly_key = robot.assembly_key
        agent.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name=run,
                    reset_num_timesteps=args.resume is None)
        agent.save(checkpoints / "final_model")
        best = callbacks[1].best_mean_reward
        if best == -float("inf"):
            agent.save(checkpoints / "best_model")
        print(f"Checkpoints: {checkpoints}")
    finally:
        training.close()
        validation.close()


if __name__ == "__main__":
    main()
