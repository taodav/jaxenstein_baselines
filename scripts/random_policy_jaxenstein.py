#!/usr/bin/env python
"""Run a timed random policy in JAXENSTEIN."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import time
from typing import Any


@dataclass
class RolloutStats:
    steps: int
    episodes_finished: int
    total_reward: float
    elapsed_s: float
    observation_checksum: int | None

    @property
    def steps_per_second(self) -> float:
        if self.elapsed_s == 0.0:
            return float("inf")
        return self.steps / self.elapsed_s


def maze_names() -> list[str]:
    from jes.maps import MAPS_BY_NAME

    return sorted(MAPS_BY_NAME)


def optional_map_settings() -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    try:
        from jes.maps import MAP_EPISODE_HORIZONS_BY_NAME
    except ImportError:
        MAP_EPISODE_HORIZONS_BY_NAME = {}

    try:
        from jes.maps import MAP_RENDER_KWARGS_BY_NAME
    except ImportError:
        MAP_RENDER_KWARGS_BY_NAME = {}

    return dict(MAP_EPISODE_HORIZONS_BY_NAME), dict(MAP_RENDER_KWARGS_BY_NAME)


def make_env(
    maze_name: str,
    *,
    horizon: int | None,
    img_h: int | None,
    img_w: int | None,
):
    from jes import RayMazeEnv
    from jes.maps import MAPS_BY_NAME

    if maze_name not in MAPS_BY_NAME:
        choices = ", ".join(maze_names())
        raise ValueError(f"unknown maze {maze_name!r}; choices: {choices}")

    map_horizons, render_kwargs_by_name = optional_map_settings()
    render_kwargs = dict(render_kwargs_by_name.get(maze_name, {}))
    if img_h is not None:
        render_kwargs["img_h"] = img_h
    if img_w is not None:
        render_kwargs["img_w"] = img_w

    episode_horizon = horizon
    if episode_horizon is None:
        episode_horizon = map_horizons.get(maze_name)

    if episode_horizon is not None:
        render_kwargs["episode_horizons"] = episode_horizon

    return RayMazeEnv.from_ascii([MAPS_BY_NAME[maze_name]], **render_kwargs)


def block_until_ready(value: Any) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elif isinstance(value, tuple):
        for item in value:
            block_until_ready(item)
    elif isinstance(value, dict):
        for item in value.values():
            block_until_ready(item)


def make_scan_rollout_fn(env: Any, steps: int, *, force_observations: bool):
    import jax
    import jax.numpy as jnp

    from jes import NUM_ACTIONS

    maze_id = jnp.asarray(0, dtype=jnp.int32)
    zero_checksum = jnp.asarray(0, dtype=jnp.uint32)

    def observation_checksum(obs):
        if not force_observations:
            return zero_checksum
        return jnp.sum(obs.astype(jnp.uint32), dtype=jnp.uint32)

    def reset_state(reset_key):
        _, state = env.reset(reset_key, maze_id)
        return state

    def rollout(initial_state, key):
        def step(carry, _):
            state, key, total_reward, episodes_finished, checksum = carry
            key, action_key, reset_key = jax.random.split(key, 3)
            action = jax.random.randint(
                action_key,
                shape=(),
                minval=0,
                maxval=NUM_ACTIONS,
                dtype=jnp.int32,
            )

            obs, next_state, reward, done, _ = env.step(state, action)
            checksum = checksum + observation_checksum(obs)

            def reset_after_done(k):
                reset_obs, reset_state = env.reset(k, maze_id)
                return reset_state, observation_checksum(reset_obs)

            def keep_next_state(k):
                del k
                return next_state, zero_checksum

            state, reset_checksum = jax.lax.cond(
                done,
                reset_after_done,
                keep_next_state,
                reset_key,
            )
            checksum = checksum + reset_checksum
            total_reward = total_reward + reward
            episodes_finished = episodes_finished + done.astype(jnp.int32)
            return (state, key, total_reward, episodes_finished, checksum), None

        carry = (
            initial_state,
            key,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0, dtype=jnp.int32),
            zero_checksum,
        )
        final_carry, _ = jax.lax.scan(step, carry, xs=None, length=steps)
        _, _, total_reward, episodes_finished, checksum = final_carry
        return total_reward, episodes_finished, checksum

    return rollout, reset_state


def run_rollout(args: argparse.Namespace) -> RolloutStats:
    import jax

    env = make_env(
        args.maze,
        horizon=args.horizon,
        img_h=args.img_h,
        img_w=args.img_w,
    )
    rollout, reset_state = make_scan_rollout_fn(
        env,
        args.steps,
        force_observations=not args.discard_observations,
    )
    reset_fn = jax.jit(reset_state)
    rollout_fn = jax.jit(rollout)

    key = jax.random.key(args.seed)

    if not args.include_compile:
        key, warm_reset_key, warm_rollout_key = jax.random.split(key, 3)
        warm_state = reset_fn(warm_reset_key)
        warm_outputs = rollout_fn(warm_state, warm_rollout_key)
        block_until_ready((warm_state, warm_outputs))

    key, reset_key, rollout_key = jax.random.split(key, 3)
    if args.include_compile:
        started = time.perf_counter()
        state = reset_fn(reset_key)
        outputs = rollout_fn(state, rollout_key)
        block_until_ready((state, outputs))
    else:
        state = reset_fn(reset_key)
        block_until_ready(state)
        started = time.perf_counter()
        outputs = rollout_fn(state, rollout_key)
        block_until_ready(outputs)

    elapsed_s = time.perf_counter() - started
    total_reward, episodes_finished, checksum = outputs
    return RolloutStats(
        steps=args.steps,
        episodes_finished=int(episodes_finished),
        total_reward=float(total_reward),
        elapsed_s=elapsed_s,
        observation_checksum=None if args.discard_observations else int(checksum),
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--maze",
        choices=maze_names(),
        default="simple",
        help="JAXENSTEIN maze name.",
    )
    parser.add_argument(
        "--steps",
        "-n",
        type=int,
        default=1000,
        help="Number of environment steps to run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Override the episode horizon.",
    )
    parser.add_argument(
        "--img-h",
        type=int,
        default=None,
        help="Override observation image height.",
    )
    parser.add_argument(
        "--img-w",
        type=int,
        default=None,
        help="Override observation image width.",
    )
    parser.add_argument(
        "--include-compile",
        action="store_true",
        help="Include JAX compilation and initial reset time in the timing.",
    )
    parser.add_argument(
        "--discard-observations",
        action="store_true",
        help=(
            "Allow XLA to eliminate observation rendering for a transition-only "
            "benchmark. By default, observations are checksummed so render work "
            "is included."
        ),
    )
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be at least 1")
    if args.horizon is not None and args.horizon < 1:
        raise ValueError("--horizon must be at least 1")
    if args.img_h is not None and args.img_h < 1:
        raise ValueError("--img-h must be at least 1")
    if args.img_w is not None and args.img_w < 1:
        raise ValueError("--img-w must be at least 1")

    stats = run_rollout(args)
    print(f"maze: {args.maze}")
    print(f"steps: {stats.steps}")
    print(f"episodes_finished: {stats.episodes_finished}")
    print(f"total_reward: {stats.total_reward:.6f}")
    if stats.observation_checksum is not None:
        print(f"observation_checksum: {stats.observation_checksum}")
    print(f"elapsed_s: {stats.elapsed_s:.6f}")
    print(f"steps_per_second: {stats.steps_per_second:.2f}")


if __name__ == "__main__":
    main()
