#!/usr/bin/env python
"""Run a timed random-policy rollout."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np


@dataclass
class RolloutStats:
    steps: int
    episodes: int
    total_reward: float
    elapsed_s: float

    @property
    def steps_per_second(self) -> float:
        if self.elapsed_s == 0.0:
            return float("inf")
        return self.steps / self.elapsed_s


def parse_env_name(env_name: str) -> tuple[str, str]:
    if ":" not in env_name:
        return "auto", env_name
    kind, name = env_name.split(":", 1)
    return kind.lower(), name


def is_vizdoom_scenario(name: str) -> bool:
    from pathlib import Path

    from vizdoom import scenarios_path

    normalized = name.replace("-", "_")
    if not normalized.endswith(".cfg"):
        normalized = f"{normalized}.cfg"
    return Path(name).expanduser().exists() or (Path(scenarios_path) / normalized).exists()


def resolve_vizdoom_scenario(name: str) -> str:
    from vizdoom import scenarios_path

    path = Path(name).expanduser()
    if path.exists():
        return str(path)

    normalized = name.replace("-", "_")
    if not normalized.endswith(".cfg"):
        normalized = f"{normalized}.cfg"

    packaged = Path(scenarios_path) / normalized
    if packaged.exists():
        return str(packaged)

    raise FileNotFoundError(f"Could not find ViZDoom scenario config {name!r}")


def doom_config_path() -> str:
    path = Path(
        os.environ.get(
            "VIZDOOM_CONFIG_PATH",
            Path(tempfile.gettempdir()) / "jaxenstein_baselines" / "vizdoom.ini",
        )
    ).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def make_gym_env(env_name: str, seed: int | None, render: bool) -> Any:
    import gymnasium as gym
    import vizdoom.gymnasium_wrapper  # noqa: F401

    del seed
    render_mode = "human" if render else None
    kind, name = parse_env_name(env_name)

    if kind == "vizdoom":
        from vizdoom.gymnasium_wrapper.base_gymnasium_env import VizdoomEnv

        return VizdoomEnv(
            config_file=resolve_vizdoom_scenario(name),
            render_mode=render_mode,
            doom_config_path=doom_config_path(),
        )

    if kind not in ("auto", "gym"):
        raise ValueError(
            f"Unsupported environment prefix {kind!r}. "
            "Use jes:<maze>, vizdoom:<scenario>, gym:<id>, or a bare name."
        )

    kwargs = {}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    if name.startswith("Vizdoom"):
        kwargs["doom_config_path"] = doom_config_path()
    return gym.make(name, **kwargs)


def random_action_sampler(action_space: Any, rng: np.random.Generator) -> Callable[[], Any]:
    def sample() -> Any:
        return action_space.sample()

    if hasattr(action_space, "seed"):
        action_space.seed(int(rng.integers(0, np.iinfo(np.uint32).max)))
    return sample


def run_gym_random_policy(
    env_name: str,
    steps: int,
    seed: int | None,
    render: bool,
) -> RolloutStats:
    rng = np.random.default_rng(seed)
    env = make_gym_env(env_name, seed, render)
    action = random_action_sampler(env.action_space, rng)

    total_reward = 0.0
    episodes = 0
    completed_steps = 0

    try:
        env.reset(seed=seed)
        started = time.perf_counter()
        while completed_steps < steps:
            _, reward, terminated, truncated, _ = env.step(action())
            completed_steps += 1
            total_reward += float(reward)

            if terminated or truncated:
                episodes += 1
                next_seed = None
                if seed is not None:
                    next_seed = seed + episodes
                env.reset(seed=next_seed)

        elapsed = time.perf_counter() - started
    finally:
        env.close()

    return RolloutStats(
        steps=completed_steps,
        episodes=episodes,
        total_reward=total_reward,
        elapsed_s=elapsed,
    )


def make_jes_env(maze_name: str):
    import jax.numpy as jnp

    from jes import EnvParams, RayMazeEnv
    from jes.maps import MAPS_BY_NAME

    if maze_name not in MAPS_BY_NAME:
        choices = ", ".join(sorted(MAPS_BY_NAME))
        raise ValueError(f"unknown JAXENSTEIN maze {maze_name!r}; choices: {choices}")

    # Use the default horizon from the package but materialize it here so callers
    # get normal episode resets during long benchmark runs.
    params = EnvParams(horizon=jnp.asarray(300, dtype=jnp.int32))
    return RayMazeEnv.from_ascii([MAPS_BY_NAME[maze_name]], params=params)


def block_until_ready(value: Any) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elif isinstance(value, tuple):
        for item in value:
            block_until_ready(item)
    elif isinstance(value, dict):
        for item in value.values():
            block_until_ready(item)


def run_jes_random_policy(
    maze_name: str,
    steps: int,
    seed: int | None,
    include_compile: bool,
) -> RolloutStats:
    import jax
    import jax.numpy as jnp

    from jes import NUM_ACTIONS

    env = make_jes_env(maze_name)
    key = jax.random.key(0 if seed is None else seed)
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    key, reset_key, action_key = jax.random.split(key, 3)
    actions = jax.random.randint(action_key, (steps,), 0, NUM_ACTIONS, dtype=jnp.int32)
    state = None

    if not include_compile:
        obs, state = reset_fn(reset_key, jnp.asarray(0, dtype=jnp.int32))
        obs, state, reward, done, info = step_fn(state, actions[0])
        block_until_ready((obs, state, reward, done, info))

    started = time.perf_counter()
    if state is None:
        obs, state = reset_fn(reset_key, jnp.asarray(0, dtype=jnp.int32))
        block_until_ready((obs, state))

    total_reward = 0.0
    episodes = 0
    for i in range(steps):
        obs, state, reward, done, info = step_fn(state, actions[i])
        block_until_ready((obs, state, reward, done, info))
        total_reward += float(reward)

        if bool(done):
            episodes += 1
            key, reset_key = jax.random.split(key)
            obs, state = reset_fn(reset_key, jnp.asarray(0, dtype=jnp.int32))
            block_until_ready((obs, state))

    elapsed = time.perf_counter() - started
    return RolloutStats(
        steps=steps,
        episodes=episodes,
        total_reward=total_reward,
        elapsed_s=elapsed,
    )


def run_random_policy(args: argparse.Namespace) -> RolloutStats:
    kind, name = parse_env_name(args.env)

    if kind == "jes":
        return run_jes_random_policy(
            name,
            args.steps,
            args.seed,
            args.include_compile,
        )

    if kind == "auto":
        from jes.maps import MAPS_BY_NAME

        if name in MAPS_BY_NAME:
            return run_jes_random_policy(
                name,
                args.steps,
                args.seed,
                args.include_compile,
            )
        if is_vizdoom_scenario(name):
            env_name = f"vizdoom:{name}"
        else:
            env_name = name
        return run_gym_random_policy(env_name, args.steps, args.seed, args.render)

    return run_gym_random_policy(args.env, args.steps, args.seed, args.render)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env",
        default="jes:simple",
        help=(
            "Environment to run. Examples: jes:simple, jes:my-way-home, "
            "vizdoom:basic, VizdoomBasic-v1, gym:CartPole-v1."
        ),
    )
    parser.add_argument(
        "--steps",
        "-n",
        type=int,
        default=1000,
        help="Number of environment steps to execute.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render Gymnasium environments while stepping. Ignored for jes:*.",
    )
    parser.add_argument(
        "--include-compile",
        action="store_true",
        help="Include JAX compilation time in jes:* timings.",
    )
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be at least 1")

    stats = run_random_policy(args)
    print(f"env: {args.env}")
    print(f"steps: {stats.steps}")
    print(f"episodes_finished: {stats.episodes}")
    print(f"total_reward: {stats.total_reward:.6f}")
    print(f"elapsed_s: {stats.elapsed_s:.6f}")
    print(f"steps_per_second: {stats.steps_per_second:.2f}")


if __name__ == "__main__":
    main()
