"""Mechanical checks, interactive viewer and matched controller evaluation."""

import argparse
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np

from .assembly import load_assembly
from .controllers import ConventionalController
from .environment import TentacleEnv
from .mechanics import MODEL, Tentacle


def validate():
    robot = Tentacle()
    model, data = robot.model, robot.data
    hinges = [model.joint(f"hinge_{i}") for i in range(1, 6)]
    assert model.njnt == 6 and model.nu == 1 and model.ntendon == 2
    assert sum(model.body(i).name.startswith("vertebra_") for i in range(model.nbody)) == 6
    assert model.actuator_trnid[robot.servo, 0] == robot.spool.id
    assert model.opt.gravity[2] < 0 and all(j.frictionloss[0] > 0 for j in hinges)
    assert np.allclose(robot.tension, 0.8)
    base_length = data.ten_length.copy()
    data.qpos[robot.spool.qposadr[0]] = 0.010
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.ten_length - base_length, [0.010, -0.010], atol=1e-8)
    for sign in (-1, 1):
        robot.reset()
        robot.advance(sign, 75)
        assert np.isfinite(data.qpos).all()
        assert sign * robot.tip[0] < -0.05 and abs(robot.tip[1]) < 1e-9
        loaded, slack = (0, 1) if sign > 0 else (1, 0)
        assert robot.tension[loaded] > 0 and robot.tension[slack] == 0
        # The MuJoCo passive forces must match the measured pull-only tensions.
        expected = -(data.ten_J.reshape(model.ntendon, model.nv).T @ robot.tension)
        np.testing.assert_allclose(
            data.qfrc_spring[robot.spool.dofadr[0]], expected[robot.spool.dofadr[0]], atol=1e-6
        )
        for hinge in hinges:
            lower, upper = hinge.range
            assert lower - 0.01 <= data.qpos[hinge.qposadr[0]] <= upper + 0.01
        print(f"Servo {sign:+}: ponta {robot.tip.round(4)} m, cabos {robot.tension.round(3)} N")
        robot.advance(-sign, 75)
        assert sign * robot.tip[0] > 0.05
    print("Mecânica validada.")


def validate_assembly(assembly):
    robot = Tentacle(assembly=assembly)
    if robot.model.nu != 1 or robot.model.ntendon != 2:
        raise ValueError("Expected one servo and two opposing cables")
    base = robot.data.ten_length[robot.cables].copy()
    address = robot.spool.qposadr[0]
    for travel in robot.model.actuator_ctrlrange[robot.servo]:
        robot.data.qpos[address] = travel
        mujoco.mj_forward(robot.model, robot.data)
        np.testing.assert_allclose(
            robot.data.ten_length[robot.cables] - base, [travel, -travel], atol=1e-8
        )
    _, points = robot.workspace()
    distances = 1000 * (points.max(axis=0) - points.min(axis=0))
    print(f"Montagem validada: {robot.model.njnt - 1} articulações passivas, "
          f"{robot.model.nmesh} malhas, amplitude XYZ {distances.round(1)} mm.")


def view(env, agent=None, seconds=None, demo=False, target=None):
    import glfw
    import mujoco.viewer

    command = 0.0
    observation, _ = env.reset(seed=42, options={"target": target} if target is not None else None)

    keys = SimpleQueue()

    print("Setas: servo | Espaço: centro | R: novo alvo | C: colisores", flush=True)
    robot = env.robot
    collision = robot.model.geom_group == 3
    robot.model.geom_rgba[collision] = [1, .38, .08, .55]
    with mujoco.viewer.launch_passive(robot.model, robot.data, key_callback=keys.put) as viewer:
        viewer.opt.geomgroup[3] = 0
        print("Visualizador MuJoCo ativo.", flush=True)
        started = time.monotonic()
        while viewer.is_running():
            start = time.monotonic()
            elapsed = start - started
            if seconds is not None and elapsed >= seconds:
                break
            with viewer.lock():
                while True:
                    try:
                        key = keys.get_nowait()
                    except Empty:
                        break
                    if key == glfw.KEY_LEFT:
                        command = min(1.0, command + 0.05)
                    elif key == glfw.KEY_RIGHT:
                        command = max(-1.0, command - 0.05)
                    elif key == glfw.KEY_SPACE:
                        command = 0.0
                    elif key == glfw.KEY_R:
                        command = 0.0
                        observation, _ = env.reset()
                    elif key == glfw.KEY_C:
                        viewer.opt.geomgroup[3] ^= 1
                if agent is None:
                    robot.advance(0.94 * np.sin(elapsed * 2) if demo else command)
                else:
                    observation, _, done, timeout, _ = env.step(agent.predict(observation, deterministic=True)[0])
                    if done or timeout:
                        observation, _ = env.reset()
                left, right = robot.tension
                distance = np.linalg.norm(env.target - robot.tip)
            viewer.set_texts((
                mujoco.mjtFontScale.mjFONTSCALE_100,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                "Erro da ponta\nCabos E / D",
                f"{distance * 1000:.1f} mm\n{left:.2f} / {right:.2f} N",
            ))
            viewer.sync()
            time.sleep(max(0, robot.dt - (time.monotonic() - start)))
    # Give the passive viewer's render thread time to close before GLFW exits.
    time.sleep(0.1)


def evaluate(env, episodes, seed, agent=None):
    results = {}
    policies = {"conventional": lambda: ConventionalController(env)}
    if agent is not None:
        policies["ppo"] = lambda: lambda obs: agent.predict(obs, deterministic=True)[0]
    for name, make_policy in policies.items():
        records = []
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            policy = make_policy()
            distances = []
            for steps in range(1, env.horizon + 1):
                observation, _, done, timeout, info = env.step(policy(observation))
                distances.append(info["distance_m"])
                if done or timeout:
                    break
            records.append((float(done), distances[-1], min(distances), steps * env.robot.dt))
        success, final_distance, min_distance, duration = np.array(records).T
        results[name] = {
            "episodes": episodes,
            "seed_start": seed,
            "success_rate": float(success.mean()),
            "mean_final_error_mm": float(final_distance.mean() * 1000),
            "mean_min_error_mm": float(min_distance.mean() * 1000),
            "mean_time_to_success_s": float(duration[success > 0].mean()) if success.any() else None,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["validate", "manual", "evaluate", "play"])
    parser.add_argument("--model", type=Path)
    parser.add_argument("--config", type=Path, help="JSON assembly describing the physical parts")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    try:
        assembly = load_assembly(args.config, MODEL) if args.config else None
        if args.mode == "validate":
            validate_assembly(assembly) if assembly else validate()
            return
        env = TentacleEnv(assembly=assembly)
    except ValueError as error:
        parser.error(str(error))
    agent = None
    if args.mode == "play" or (args.mode == "evaluate" and args.model is not None):
        from stable_baselines3 import PPO

        candidates = [args.model] if args.model else sorted(
            Path(__file__).with_name("checkpoints").glob("*/best_model.zip"), reverse=True
        )
        for candidate in candidates:
            try:
                loaded = PPO.load(candidate, device="cpu")
            except FileNotFoundError as error:
                parser.error(str(error))
            if getattr(loaded, "assembly_key", None) == env.robot.assembly_key:
                agent = loaded
                break
        if agent is None:
            parser.error("No trained model matches this assembly. Train with the same --config.")
    if args.mode in ("manual", "play"):
        view(env, None if args.mode == "manual" else agent, args.seconds, args.demo, args.target)
    else:
        report = json.dumps(evaluate(env, args.episodes, args.seed, agent), indent=2)
        print(report)
        if args.output:
            args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
