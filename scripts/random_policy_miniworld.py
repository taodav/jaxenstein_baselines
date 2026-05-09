#!/usr/bin/env python
"""Run a timed random policy in Miniworld."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import time
from typing import Any

import numpy as np


DEFAULT_ENV_ID = "MiniWorld-Hallway-v0"
DEFAULT_OBS_WIDTH = 64
DEFAULT_OBS_HEIGHT = 64


@dataclass
class RolloutStats:
    steps: int
    episodes_finished: int
    total_reward: float
    elapsed_s: float
    observation_checksum: int

    @property
    def steps_per_second(self) -> float:
        if self.elapsed_s == 0.0:
            return float("inf")
        return self.steps / self.elapsed_s


def make_miniworld_env(
    env_name: str,
    *,
    obs_width: int,
    obs_height: int,
    render: bool,
) -> Any:
    import gymnasium as gym
    import miniworld  # noqa: F401

    render_mode = "human" if render else None
    return gym.make(
        env_name,
        obs_width=obs_width,
        obs_height=obs_height,
        render_mode=render_mode,
    )


def random_action_sampler(action_space: Any, rng: np.random.Generator):
    def sample() -> Any:
        return action_space.sample()

    if hasattr(action_space, "seed"):
        action_space.seed(int(rng.integers(0, np.iinfo(np.uint32).max)))
    return sample


def observation_checksum(observation: Any) -> int:
    return int(np.asarray(observation, dtype=np.uint32).sum(dtype=np.uint32))


def run_random_policy(
    env_name: str,
    *,
    steps: int,
    seed: int | None,
    obs_width: int,
    obs_height: int,
    render: bool,
) -> RolloutStats:
    rng = np.random.default_rng(seed)
    env = make_miniworld_env(
        env_name,
        obs_width=obs_width,
        obs_height=obs_height,
        render=render,
    )
    action = random_action_sampler(env.action_space, rng)

    total_reward = 0.0
    episodes_finished = 0
    completed_steps = 0
    checksum = 0

    try:
        observation, _ = env.reset(seed=seed)
        checksum += observation_checksum(observation)
        started = time.perf_counter()
        while completed_steps < steps:
            observation, reward, terminated, truncated, _ = env.step(action())
            completed_steps += 1
            total_reward += float(reward)
            checksum += observation_checksum(observation)

            if terminated or truncated:
                episodes_finished += 1
                next_seed = None if seed is None else seed + episodes_finished
                observation, _ = env.reset(seed=next_seed)
                checksum += observation_checksum(observation)

        elapsed_s = time.perf_counter() - started
    finally:
        env.close()

    return RolloutStats(
        steps=completed_steps,
        episodes_finished=episodes_finished,
        total_reward=total_reward,
        elapsed_s=elapsed_s,
        observation_checksum=checksum,
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default=DEFAULT_ENV_ID)
    parser.add_argument("--steps", "-n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--obs-width", type=int, default=DEFAULT_OBS_WIDTH)
    parser.add_argument("--obs-height", type=int, default=DEFAULT_OBS_HEIGHT)
    parser.add_argument("--render", action="store_true")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be at least 1")
    if args.obs_width < 1:
        raise ValueError("--obs-width must be at least 1")
    if args.obs_height < 1:
        raise ValueError("--obs-height must be at least 1")

    stats = run_random_policy(
        args.env,
        steps=args.steps,
        seed=args.seed,
        obs_width=args.obs_width,
        obs_height=args.obs_height,
        render=args.render,
    )
    print(f"env: {args.env}")
    print(f"steps: {stats.steps}")
    print(f"episodes_finished: {stats.episodes_finished}")
    print(f"total_reward: {stats.total_reward:.6f}")
    print(f"observation_checksum: {stats.observation_checksum}")
    print(f"elapsed_s: {stats.elapsed_s:.6f}")
    print(f"steps_per_second: {stats.steps_per_second:.2f}")


if __name__ == "__main__":
    main()
