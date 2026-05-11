#!/usr/bin/env python3
"""Train recurrent PPO with GRUs on Jaxenstein image observations."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import functools
import json
from pathlib import Path
import time
from typing import Any, NamedTuple

import distrax
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax


DEFAULT_MAZE = "my-way-home"
DEFAULT_RUN_DIR = Path("runs") / "jax_ppo_rnn_jaxenstein"
DEFAULT_IMAGE_SIZE = 64


@dataclass(frozen=True)
class TrainingResult:
    results_path: Path
    completed_timesteps_per_seed: int
    num_seeds: int
    compile_time_s: float
    training_time_s: float

    @property
    def aggregate_completed_timesteps(self) -> int:
        return self.completed_timesteps_per_seed * self.num_seeds

    @property
    def steps_per_second(self) -> float:
        return (
            float("inf")
            if self.training_time_s == 0.0
            else self.aggregate_completed_timesteps / self.training_time_s
        )


def format_duration(seconds: float) -> str:
    minutes, seconds_part = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds_part:02d}" if hours else f"{minutes:d}:{seconds_part:02d}"


def block_until_ready(value: Any) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elif isinstance(value, tuple):
        for item in value:
            block_until_ready(item)
    elif isinstance(value, dict):
        for item in value.values():
            block_until_ready(item)


def debug_update_callback(
    seed_index: Any,
    num_seeds: Any,
    update: Any,
    num_updates: Any,
    avg_return: Any,
    episodes: Any,
) -> None:
    seed_index_i = int(np.asarray(seed_index))
    num_seeds_i = int(np.asarray(num_seeds))
    update_i = int(np.asarray(update))
    num_updates_i = int(np.asarray(num_updates))
    avg_return_f = float(np.asarray(avg_return))
    episodes_i = int(np.asarray(episodes))

    percent_finished = 100.0 * update_i / num_updates_i if num_updates_i else 100.0
    seed_prefix = f"seed={seed_index_i} " if num_seeds_i > 1 else ""
    avg_return_text = "n/a" if episodes_i == 0 or not np.isfinite(avg_return_f) else f"{avg_return_f:.3f}"
    print(
        f"{seed_prefix}update {update_i}/{num_updates_i} "
        f"({percent_finished:.1f}% finished): avg_return={avg_return_text} "
        f"episodes={episodes_i}",
        flush=True,
    )


class DataEfficientCNN(nn.Module):
    features_dim: int = 256

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        x = obs.astype(jnp.float32) / 255.0
        x = nn.Conv(32, (5, 5), strides=(5, 5), padding="VALID", kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="conv1")(x)
        x = nn.relu(x)
        x = nn.Conv(64, (5, 5), strides=(5, 5), padding="VALID", kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="conv2")(x)
        x = nn.relu(x)
        x = x.reshape((*x.shape[:-3], -1))
        x = nn.Dense(self.features_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), name="linear")(x)
        return nn.relu(x)


class ScannedGRU(nn.Module):
    hidden_size: int

    @functools.partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
    @nn.compact
    def __call__(self, carry: jax.Array, x: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        inputs, resets = x
        carry = jnp.where(resets[:, None], jnp.zeros_like(carry), carry)
        return nn.GRUCell(features=self.hidden_size)(carry, inputs)


class ActorCriticRNN(nn.Module):
    action_dim: int
    cnn_features_dim: int = 256
    gru_hidden_size: int = 256

    @nn.compact
    def __call__(self, hidden: jax.Array, x: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, distrax.Categorical, jax.Array]:
        obs, dones = x
        embedding = DataEfficientCNN(features_dim=self.cnn_features_dim)(obs)
        actor_hidden, actor_embedding = ScannedGRU(self.gru_hidden_size, name="actor_gru")(hidden[0], (embedding, dones))
        critic_hidden, critic_embedding = ScannedGRU(self.gru_hidden_size, name="critic_gru")(hidden[1], (embedding, dones))
        pi = distrax.Categorical(logits=nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0), name="action_net")(actor_embedding))
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="value_net")(critic_embedding)
        return jnp.stack((actor_hidden, critic_hidden)), pi, jnp.squeeze(value, axis=-1)


class Transition(NamedTuple):
    done: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    log_prob: jax.Array
    obs: jax.Array
    returned_episode: jax.Array
    returned_episode_return: jax.Array
    returned_episode_length: jax.Array


def maze_names() -> list[str]:
    from jes.maps import MAPS_BY_NAME

    return sorted(MAPS_BY_NAME)


def make_jaxenstein_env(maze_name: str, image_size: int) -> Any:
    from jes import RayMazeEnv
    from jes.maps import MAP_EPISODE_HORIZONS_BY_NAME, MAP_RENDER_KWARGS_BY_NAME, MAPS_BY_NAME

    render_kwargs = dict(MAP_RENDER_KWARGS_BY_NAME.get(maze_name, {}))
    render_kwargs.update(img_h=image_size, img_w=image_size)
    if maze_name in MAP_EPISODE_HORIZONS_BY_NAME:
        render_kwargs["episode_horizons"] = MAP_EPISODE_HORIZONS_BY_NAME[maze_name]
    return RayMazeEnv.from_ascii([MAPS_BY_NAME[maze_name]], **render_kwargs)


def select_done(done: jax.Array, reset_value: Any, step_value: Any) -> Any:
    def select_leaf(reset_leaf: jax.Array, step_leaf: jax.Array) -> jax.Array:
        mask = done
        while mask.ndim < reset_leaf.ndim:
            mask = mask[..., None]
        return jnp.where(mask, reset_leaf, step_leaf)

    return jax.tree_util.tree_map(select_leaf, reset_value, step_value)


def make_train(config: dict[str, Any]):
    from jes import NUM_ACTIONS

    config = dict(config)
    rollout_size = config["NUM_STEPS"] * config["NUM_ENVS"]
    config["NUM_UPDATES"] = int(np.ceil(config["TOTAL_TIMESTEPS"] / rollout_size))
    config["COMPLETED_TIMESTEPS"] = config["NUM_UPDATES"] * rollout_size
    config["BATCH_SIZE"] = config["NUM_STEPS"]
    config["MINIBATCH_ENVS"] = 1
    config["NUM_MINIBATCHES"] = config["NUM_ENVS"]

    env = make_jaxenstein_env(config["MAZE"], config["IMAGE_SIZE"])
    maze_id = jnp.asarray(0, dtype=jnp.int32)

    def init_hstate(batch_size: int) -> jax.Array:
        return jnp.zeros((2, batch_size, config["GRU_HIDDEN_SIZE"]), dtype=jnp.float32)

    def train(rng: jax.Array, seed_index: jax.Array = jnp.asarray(0, dtype=jnp.int32)) -> dict[str, Any]:
        network = ActorCriticRNN(NUM_ACTIONS, config["CNN_FEATURES_DIM"], config["GRU_HIDDEN_SIZE"])
        rng, init_rng = jax.random.split(rng)
        init_obs = jnp.zeros((1, config["NUM_ENVS"], config["IMAGE_SIZE"], config["IMAGE_SIZE"], 3), dtype=jnp.uint8)
        init_done = jnp.zeros((1, config["NUM_ENVS"]), dtype=bool)
        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network.init(init_rng, init_hstate(config["NUM_ENVS"]), (init_obs, init_done)),
            tx=optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(config["LR"], eps=1e-5)),
        )

        rng, reset_rng = jax.random.split(rng)
        obsv, env_state = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(reset_rng, config["NUM_ENVS"]), maze_id)
        episode_returns = jnp.zeros((config["NUM_ENVS"],), dtype=jnp.float32)
        episode_lengths = jnp.zeros((config["NUM_ENVS"],), dtype=jnp.int32)

        def update_step(runner_state: tuple[Any, ...], update_idx: jax.Array):
            def env_step(runner_state: tuple[Any, ...], _: Any):
                train_state, env_state, last_obs, last_done, hstate, episode_returns, episode_lengths, rng = runner_state
                rng, action_rng, reset_rng = jax.random.split(rng, 3)
                hstate, pi, value = network.apply(train_state.params, hstate, (last_obs[None, :], last_done[None, :]))
                action = pi.sample(seed=action_rng).squeeze(0)
                log_prob = pi.log_prob(action).squeeze(0)
                value = value.squeeze(0)

                step_obs, step_state, reward, done, _ = jax.vmap(env.step)(env_state, action)
                reset_obs, reset_state = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(reset_rng, config["NUM_ENVS"]), maze_id)
                obsv = jnp.where(done.reshape((config["NUM_ENVS"], 1, 1, 1)), reset_obs, step_obs)
                env_state = select_done(done, reset_state, step_state)

                next_episode_returns = episode_returns + reward
                next_episode_lengths = episode_lengths + 1
                transition = Transition(last_done, action, value, reward, log_prob, last_obs, done, jnp.where(done, next_episode_returns, 0.0), jnp.where(done, next_episode_lengths, 0))
                runner_state = (train_state, env_state, obsv, done, hstate, jnp.where(done, 0.0, next_episode_returns), jnp.where(done, 0, next_episode_lengths), rng)
                return runner_state, transition

            initial_hstate = runner_state[4]
            runner_state, traj_batch = jax.lax.scan(env_step, runner_state, None, config["NUM_STEPS"])
            train_state, env_state, last_obs, last_done, hstate, episode_returns, episode_lengths, rng = runner_state
            _, _, last_val = network.apply(train_state.params, hstate, (last_obs[None, :], last_done[None, :]))
            last_val = last_val.squeeze(0)

            def get_advantages(carry: tuple[jax.Array, jax.Array, jax.Array], transition: Transition):
                gae, next_value, next_done = carry
                delta = transition.reward + config["GAMMA"] * next_value * (1.0 - next_done) - transition.value
                gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1.0 - next_done) * gae
                return (gae, transition.value, transition.done), gae

            _, advantages = jax.lax.scan(get_advantages, (jnp.zeros_like(last_val), last_val, last_done), traj_batch, reverse=True, unroll=16)
            targets = advantages + traj_batch.value

            def update_epoch(update_state: tuple[Any, ...], _: Any):
                def update_minibatch(train_state: TrainState, batch_info: tuple[Any, ...]):
                    init_hstate, traj_batch, advantages, targets = batch_info

                    def loss_fn(params: Any):
                        _, pi, value = network.apply(params, init_hstate, (traj_batch.obs, traj_batch.done))
                        log_prob = pi.log_prob(traj_batch.action)
                        value_loss = jnp.square(targets - value).mean()
                        normalized_advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        policy_loss = -jnp.minimum(ratio * normalized_advantages, jnp.clip(ratio, 1.0 - config["CLIP_RANGE"], 1.0 + config["CLIP_RANGE"]) * normalized_advantages).mean()
                        entropy = pi.entropy().mean()
                        log_ratio = log_prob - traj_batch.log_prob
                        approx_kl = ((jnp.exp(log_ratio) - 1.0) - log_ratio).mean()
                        clip_fraction = (jnp.abs(ratio - 1.0) > config["CLIP_RANGE"]).astype(jnp.float32).mean()
                        loss = policy_loss + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
                        return loss, (value_loss, policy_loss, entropy, approx_kl, clip_fraction)

                    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(train_state.params)
                    return train_state.apply_gradients(grads=grads), (loss, aux)

                train_state, init_hstate, traj_batch, advantages, targets, rng = update_state
                rng, perm_rng = jax.random.split(rng)
                permutation = jax.random.permutation(perm_rng, config["NUM_ENVS"])
                shuffled_hstate = jnp.take(init_hstate, permutation, axis=1)
                shuffled_traj = jax.tree_util.tree_map(lambda x: jnp.take(x, permutation, axis=1), traj_batch)
                shuffled_advantages = jnp.take(advantages, permutation, axis=1)
                shuffled_targets = jnp.take(targets, permutation, axis=1)
                minibatch_hstate = jnp.moveaxis(shuffled_hstate.reshape((2, config["NUM_MINIBATCHES"], config["MINIBATCH_ENVS"], config["GRU_HIDDEN_SIZE"])), 1, 0)

                def split_time_env(x: jax.Array) -> jax.Array:
                    return jnp.swapaxes(x.reshape((config["NUM_STEPS"], config["NUM_MINIBATCHES"], config["MINIBATCH_ENVS"], *x.shape[2:])), 0, 1)

                minibatches = (minibatch_hstate, jax.tree_util.tree_map(split_time_env, shuffled_traj), split_time_env(shuffled_advantages), split_time_env(shuffled_targets))
                train_state, loss_info = jax.lax.scan(update_minibatch, train_state, minibatches)
                return (train_state, init_hstate, traj_batch, advantages, targets, rng), loss_info

            update_state, loss_info = jax.lax.scan(update_epoch, (train_state, initial_hstate, traj_batch, advantages, targets, rng), None, config["UPDATE_EPOCHS"])
            train_state, rng = update_state[0], update_state[-1]
            runner_state = (train_state, env_state, last_obs, last_done, hstate, episode_returns, episode_lengths, rng)
            metrics = {
                "returned_episode": traj_batch.returned_episode,
                "returned_episode_returns": traj_batch.returned_episode_return,
                "returned_episode_lengths": traj_batch.returned_episode_length,
                "loss": loss_info,
            }
            if config.get("DEBUG", False):
                episode_count = jnp.sum(traj_batch.returned_episode)
                avg_return = jnp.sum(traj_batch.returned_episode_return) / jnp.maximum(episode_count, 1)
                avg_return = jnp.where(episode_count > 0, avg_return, jnp.nan)
                jax.debug.callback(
                    debug_update_callback,
                    seed_index,
                    jnp.asarray(config.get("NUM_SEEDS", 1), dtype=jnp.int32),
                    update_idx + 1,
                    jnp.asarray(config["NUM_UPDATES"], dtype=jnp.int32),
                    avg_return,
                    episode_count,
                    ordered=True,
                )
            return runner_state, metrics

        runner_state = (train_state, env_state, obsv, jnp.zeros((config["NUM_ENVS"],), dtype=bool), init_hstate(config["NUM_ENVS"]), episode_returns, episode_lengths, rng)
        runner_state, metrics = jax.lax.scan(update_step, runner_state, jnp.arange(config["NUM_UPDATES"]))
        return {"runner_state": runner_state, "metrics": metrics}

    return train


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--maze", choices=maze_names(), default=DEFAULT_MAZE)
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--study-name",
        default=None,
        help=(
            "Optional study subdirectory under --run-dir. When set, outputs "
            "are written to --run-dir/<study-name>/n_envs_<N>."
        ),
    )
    parser.add_argument("--results-path", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--gru-hidden-size", type=int, default=256)
    parser.add_argument("--cnn-features-dim", type=int, default=256)
    parser.add_argument("--update-log-freq", type=int, default=1)
    parser.add_argument("--debug", action="store_true", help="Print live per-update JAX debug callback metrics.")
    return parser


def resolve_run_dir(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir.expanduser()
    if args.study_name is None:
        return run_dir

    study_name = args.study_name.strip()
    if not study_name:
        raise ValueError("--study-name must not be empty")
    return run_dir / study_name / f"n_envs_{args.n_envs}"


def args_to_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "LR": args.learning_rate,
        "NUM_ENVS": args.n_envs,
        "NUM_STEPS": args.n_steps,
        "TOTAL_TIMESTEPS": args.total_timesteps,
        "UPDATE_EPOCHS": args.n_epochs,
        "GAMMA": args.gamma,
        "GAE_LAMBDA": args.gae_lambda,
        "CLIP_RANGE": args.clip_range,
        "ENT_COEF": args.ent_coef,
        "VF_COEF": args.vf_coef,
        "MAX_GRAD_NORM": args.max_grad_norm,
        "MAZE": args.maze,
        "IMAGE_SIZE": args.image_size,
        "GRU_HIDDEN_SIZE": args.gru_hidden_size,
        "CNN_FEATURES_DIM": args.cnn_features_dim,
        "NUM_SEEDS": args.num_seeds,
        "DEBUG": args.debug,
    }


def mean_or_none(values: np.ndarray) -> float | None:
    return None if values.size == 0 else float(values.mean())


def build_logs(out: dict[str, Any], config: dict[str, Any], update_log_freq: int) -> list[dict[str, Any]]:
    metrics = out["metrics"]
    returned_episode = np.asarray(metrics["returned_episode"], dtype=bool)
    returned_episode_returns = np.asarray(metrics["returned_episode_returns"])
    returned_episode_lengths = np.asarray(metrics["returned_episode_lengths"])
    loss_info = metrics["loss"]
    loss, value_loss, policy_loss, entropy, approx_kl, clip_fraction = [np.asarray(x) for x in (loss_info[0], *loss_info[1])]
    logs = []
    for update_idx in range(config["NUM_UPDATES"]):
        update = update_idx + 1
        if update % update_log_freq != 0 and update != config["NUM_UPDATES"]:
            continue
        done = returned_episode[:, update_idx]
        logs.append(
            {
                "update": update,
                "timesteps_per_seed": update * config["NUM_STEPS"] * config["NUM_ENVS"],
                "episodes": int(done.sum()),
                "ep_rew_mean": mean_or_none(returned_episode_returns[:, update_idx][done]),
                "ep_len_mean": mean_or_none(returned_episode_lengths[:, update_idx][done]),
                "loss": float(loss[:, update_idx].mean()),
                "policy_loss": float(policy_loss[:, update_idx].mean()),
                "value_loss": float(value_loss[:, update_idx].mean()),
                "entropy_loss": float((-entropy[:, update_idx]).mean()),
                "approx_kl": float(approx_kl[:, update_idx].mean()),
                "clip_fraction": float(clip_fraction[:, update_idx].mean()),
            }
        )
    return logs


def save_results(
    path: Path,
    args: argparse.Namespace,
    config: dict[str, Any],
    timing: dict[str, Any],
    logs: list[dict[str, Any]],
    output_dir: Path,
    device_info: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    args_dict = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    path.write_text(
        json.dumps(
            {
                "args": args_dict,
                "env": "jaxenstein",
                "study_name": args.study_name,
                "output_dir": str(output_dir),
                "device": device_info,
                "rnn_type": "gru",
                "cnn": "data-efficient",
                "image_normalization": "uint8_div_255_in_network",
                "frame_stacking": False,
                "num_updates": config["NUM_UPDATES"],
                "expected_num_updates": int(
                    np.ceil(
                        config["TOTAL_TIMESTEPS"]
                        / (config["NUM_STEPS"] * config["NUM_ENVS"])
                    )
                ),
                "rollout_steps_per_update": config["NUM_STEPS"],
                "envs_per_update": config["NUM_ENVS"],
                "completed_timesteps_per_seed": config["COMPLETED_TIMESTEPS"],
                "aggregate_completed_timesteps": config["COMPLETED_TIMESTEPS"] * args.num_seeds,
                "timing": timing,
                "logs": logs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def train(args: argparse.Namespace) -> TrainingResult:
    run_dir = resolve_run_dir(args)
    device_info = {
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
    }
    print(
        "jax_backend: "
        f"{device_info['backend']} "
        f"devices={', '.join(device_info['devices'])}",
        flush=True,
    )
    config = args_to_config(args)
    train_fn = make_train(config)
    config = dict(config)
    config["NUM_UPDATES"] = int(np.ceil(config["TOTAL_TIMESTEPS"] / (config["NUM_STEPS"] * config["NUM_ENVS"])))
    config["COMPLETED_TIMESTEPS"] = config["NUM_UPDATES"] * config["NUM_STEPS"] * config["NUM_ENVS"]
    config["BATCH_SIZE"] = config["NUM_STEPS"]
    config["MINIBATCH_ENVS"] = 1
    config["NUM_MINIBATCHES"] = config["NUM_ENVS"]

    seed_rngs = jax.random.split(jax.random.PRNGKey(args.seed), args.num_seeds)
    seed_indices = jnp.arange(args.num_seeds, dtype=jnp.int32)
    train_many = jax.jit(jax.vmap(train_fn, in_axes=(0, 0)))

    compile_started = time.perf_counter()
    compiled_train = train_many.lower(seed_rngs, seed_indices).compile()
    compile_time_s = time.perf_counter() - compile_started

    training_started = time.perf_counter()
    out = compiled_train(seed_rngs, seed_indices)
    block_until_ready(out)
    training_time_s = time.perf_counter() - training_started
    total_time_s = compile_time_s + training_time_s

    timing = {
        "compile_time_s": compile_time_s,
        "compile_time": format_duration(compile_time_s),
        "training_time_s": training_time_s,
        "training_time": format_duration(training_time_s),
        "total_time_s": total_time_s,
        "total_time": format_duration(total_time_s),
        "steps_per_second_excluding_compile": config["COMPLETED_TIMESTEPS"] * args.num_seeds / training_time_s if training_time_s else float("inf"),
        "steps_per_second_including_compile": config["COMPLETED_TIMESTEPS"] * args.num_seeds / total_time_s if total_time_s else float("inf"),
    }
    results_path = (args.results_path or run_dir / "results.json").expanduser()
    save_results(
        results_path,
        args,
        config,
        timing,
        build_logs(out, config, args.update_log_freq),
        run_dir,
        device_info,
    )
    return TrainingResult(results_path, config["COMPLETED_TIMESTEPS"], args.num_seeds, compile_time_s, training_time_s)


def main() -> None:
    result = train(make_parser().parse_args())
    print(f"compile_time_s: {result.compile_time_s:.6f}")
    print(f"training_time_s: {result.training_time_s:.6f}")
    print(f"steps_per_second_excluding_compile: {result.steps_per_second:.2f}")
    print(f"aggregate_completed_timesteps: {result.aggregate_completed_timesteps}")
    print(f"Saved results to {result.results_path}")


if __name__ == "__main__":
    main()
