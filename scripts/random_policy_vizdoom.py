#!/usr/bin/env python
"""Run a timed random-policy rollout in ViZDoom."""

from __future__ import annotations

import argparse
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


def is_vizdoom_scenario(name: str) -> bool:
    from vizdoom import scenarios_path

    if name.startswith("vizdoom:"):
        name = name.split(":", 1)[1]

    normalized = name.replace("-", "_")
    if not normalized.endswith(".cfg"):
        normalized = f"{normalized}.cfg"
    return Path(name).expanduser().exists() or (Path(scenarios_path) / normalized).exists()


def resolve_vizdoom_scenario(name: str) -> str:
    from vizdoom import scenarios_path

    if name.startswith("vizdoom:"):
        name = name.split(":", 1)[1]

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


def make_vizdoom_env(env_name: str, render: bool) -> Any:
    import gymnasium as gym
    import vizdoom.gymnasium_wrapper  # noqa: F401

    render_mode = "human" if render else None

    if env_name.startswith("Vizdoom"):
        kwargs = {"doom_config_path": doom_config_path()}
        if render_mode is not None:
            kwargs["render_mode"] = render_mode
        return gym.make(env_name, **kwargs)

    if env_name.startswith("vizdoom:") or is_vizdoom_scenario(env_name):
        from vizdoom.gymnasium_wrapper.base_gymnasium_env import VizdoomEnv

        return VizdoomEnv(
            config_file=resolve_vizdoom_scenario(env_name),
            render_mode=render_mode,
            doom_config_path=doom_config_path(),
        )

    raise ValueError(
        f"Unsupported ViZDoom environment {env_name!r}. "
        "Use a registered ViZDoom Gymnasium ID like VizdoomMyWayHome-v1, "
        "or a packaged scenario name/path like my_way_home or vizdoom:basic."
    )


def random_action_sampler(action_space: Any, rng: np.random.Generator):
    def sample() -> Any:
        return action_space.sample()

    if hasattr(action_space, "seed"):
        action_space.seed(int(rng.integers(0, np.iinfo(np.uint32).max)))
    return sample


def run_random_policy(
    env_name: str,
    steps: int,
    seed: int | None,
    render: bool,
) -> RolloutStats:
    rng = np.random.default_rng(seed)
    env = make_vizdoom_env(env_name, render)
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


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env",
        default="VizdoomMyWayHome-v1",
        help=(
            "ViZDoom Gymnasium ID, packaged scenario name, or scenario config path. "
            "Examples: VizdoomMyWayHome-v1, VizdoomBasic-v1, my_way_home, "
            "vizdoom:basic."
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
        help="Render the environment while stepping.",
    )
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be at least 1")

    stats = run_random_policy(args.env, args.steps, args.seed, args.render)
    print(f"env: {args.env}")
    print(f"steps: {stats.steps}")
    print(f"episodes_finished: {stats.episodes}")
    print(f"total_reward: {stats.total_reward:.6f}")
    print(f"elapsed_s: {stats.elapsed_s:.6f}")
    print(f"steps_per_second: {stats.steps_per_second:.2f}")


if __name__ == "__main__":
    main()
