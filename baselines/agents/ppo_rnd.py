#!/usr/bin/env python3
"""Train recurrent PPO with a simplified non-recurrent RND bonus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, NamedTuple

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from baselines.agents.common import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MAZE,
    ActorCriticRNN,
    RNDNetwork,
    TrainingResult,
    add_time_axis,
    block_until_ready,
    build_results_payload,
    calculate_gae,
    calculate_intrinsic_gae,
    debug_update_callback,
    default_maze_gamma,
    format_duration,
    init_hstate,
    init_running_moments,
    logged_update_numbers,
    make_initial_observation,
    make_logged_jaxenstein_env,
    make_next_observation,
    maybe_emit_progress,
    maze_names,
    mean_or_none,
    ppo_losses,
    preserve_logged_timestep,
    run_logged_update_scan,
    save_results_payload,
    select_done,
    tree_map_optional,
    update_running_return_stats,
)


DEFAULT_RUN_DIR = Path("runs") / "jax_ppo_rnd_jaxenstein"


class RNDParams(NamedTuple):
    policy: Any
    predictor: Any


class RNDTrainState(TrainState):
    target_params: Any


class Transition(NamedTuple):
    done: jax.Array
    action: jax.Array
    value: jax.Array
    intrinsic_value: jax.Array
    reward: jax.Array
    intrinsic_reward: jax.Array
    log_prob: jax.Array
    obs: Any
    returned_episode: jax.Array
    returned_episode_return: jax.Array
    returned_discounted_episode_return: jax.Array
    returned_episode_length: jax.Array
    timestep: jax.Array


def make_train(config: dict[str, Any]):
    from jes import NUM_ACTIONS

    config = dict(config)
    rollout_size = config["NUM_STEPS"] * config["NUM_ENVS"]
    config["NUM_UPDATES"] = int(np.ceil(config["TOTAL_TIMESTEPS"] / rollout_size))
    config["COMPLETED_TIMESTEPS"] = config["NUM_UPDATES"] * rollout_size
    config["BATCH_SIZE"] = config["NUM_STEPS"]
    config["MINIBATCH_ENVS"] = 1
    config["NUM_MINIBATCHES"] = config["NUM_ENVS"]

    env = make_logged_jaxenstein_env(config["MAZE"], config["IMAGE_SIZE"], config["GAMMA"])

    def train(rng: jax.Array, seed_index: jax.Array = jnp.asarray(0, dtype=jnp.int32)) -> dict[str, Any]:
        network = ActorCriticRNN(
            NUM_ACTIONS,
            config["CNN_FEATURES_DIM"],
            config["GRU_HIDDEN_SIZE"],
            condition_on_prev_action=config["ACTION_CONCAT"],
            use_intrinsic_critic=True,
        )
        predictor = RNDNetwork(
            hidden_size=config["RND_HIDDEN_SIZE"],
            output_size=config["RND_OUTPUT_SIZE"],
            num_layers=config["RND_NUM_LAYERS"],
            is_image=True,
            cnn_features_dim=config["CNN_FEATURES_DIM"],
            condition_on_prev_action=config["ACTION_CONCAT"],
        )
        target = RNDNetwork(
            hidden_size=config["RND_HIDDEN_SIZE"],
            output_size=config["RND_OUTPUT_SIZE"],
            num_layers=config["RND_NUM_LAYERS"],
            is_image=True,
            cnn_features_dim=config["CNN_FEATURES_DIM"],
            condition_on_prev_action=config["ACTION_CONCAT"],
        )

        init_obs = make_initial_observation(
            jnp.zeros((config["NUM_ENVS"], config["IMAGE_SIZE"], config["IMAGE_SIZE"], 3), dtype=jnp.uint8),
            action_concat=config["ACTION_CONCAT"],
            action_dim=NUM_ACTIONS,
        )
        init_done = jnp.zeros((1, config["NUM_ENVS"]), dtype=bool)
        rng, policy_rng, predictor_rng, target_rng = jax.random.split(rng, 4)
        policy_params = network.init(
            policy_rng,
            init_hstate(config["NUM_ENVS"], config["GRU_HIDDEN_SIZE"]),
            (add_time_axis(init_obs), init_done),
        )
        predictor_params = predictor.init(predictor_rng, init_obs)
        target_params = target.init(target_rng, init_obs)
        train_state = RNDTrainState.create(
            apply_fn=network.apply,
            params=RNDParams(policy=policy_params, predictor=predictor_params),
            target_params=target_params,
            tx=optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(config["LR"], eps=1e-5)),
        )

        rng, reset_rng = jax.random.split(rng)
        raw_obs, env_state = jax.vmap(env.reset)(jax.random.split(reset_rng, config["NUM_ENVS"]))
        obsv = make_initial_observation(raw_obs, action_concat=config["ACTION_CONCAT"], action_dim=NUM_ACTIONS)
        reward_stats = init_running_moments(jnp.zeros((config["NUM_ENVS"],), dtype=jnp.float32))

        def update_step(runner_state: tuple[Any, ...], update_idx: jax.Array):
            def env_step(runner_state: tuple[Any, ...], _: Any):
                train_state, env_state, last_obs, last_done, hstate, reward_stats, rng = runner_state
                rng, action_rng, step_rng, reset_rng = jax.random.split(rng, 4)
                hstate, pi, value, intrinsic_value = network.apply(
                    train_state.params.policy,
                    hstate,
                    (add_time_axis(last_obs), last_done[None, :]),
                )
                prediction = predictor.apply(train_state.params.predictor, last_obs)
                target_prediction = target.apply(train_state.target_params, last_obs)
                raw_intrinsic_reward = config["RND_REWARD_COEF"] * jnp.mean(
                    jnp.square(prediction - jax.lax.stop_gradient(target_prediction)),
                    axis=-1,
                )
                reward_stats = update_running_return_stats(
                    reward_stats,
                    raw_intrinsic_reward,
                    last_done,
                    config["RND_GAMMA"],
                )
                intrinsic_reward = raw_intrinsic_reward / jnp.sqrt(reward_stats.var + 1e-8)

                action = pi.sample(seed=action_rng).squeeze(0)
                log_prob = pi.log_prob(action).squeeze(0)
                value = value.squeeze(0)
                intrinsic_value = intrinsic_value.squeeze(0)

                step_obs, step_state, reward, done, info = jax.vmap(env.step)(
                    jax.random.split(step_rng, config["NUM_ENVS"]),
                    env_state,
                    action,
                )
                reset_obs, reset_state = jax.vmap(env.reset)(jax.random.split(reset_rng, config["NUM_ENVS"]))
                reset_state = preserve_logged_timestep(reset_state, step_state)
                raw_obsv = select_done(done, reset_obs, step_obs)
                env_state = select_done(done, reset_state, step_state)
                obsv = make_next_observation(
                    raw_obsv,
                    action,
                    done,
                    action_concat=config["ACTION_CONCAT"],
                    action_dim=NUM_ACTIONS,
                )

                transition = Transition(
                    last_done,
                    action,
                    value,
                    intrinsic_value,
                    reward,
                    intrinsic_reward,
                    log_prob,
                    last_obs,
                    info["returned_episode"],
                    info["returned_episode_returns"],
                    info["returned_discounted_episode_returns"],
                    info["returned_episode_lengths"],
                    info["timestep"],
                )
                runner_state = (
                    train_state,
                    env_state,
                    obsv,
                    done,
                    hstate,
                    reward_stats,
                    rng,
                )
                return runner_state, transition

            initial_hstate = runner_state[4]
            runner_state, traj_batch = jax.lax.scan(env_step, runner_state, None, config["NUM_STEPS"])
            train_state, env_state, last_obs, last_done, hstate, reward_stats, rng = runner_state
            _, _, last_val, last_intrinsic_val = network.apply(
                train_state.params.policy,
                hstate,
                (add_time_axis(last_obs), last_done[None, :]),
            )
            advantages, targets = calculate_gae(traj_batch, last_val.squeeze(0), last_done, config["GAMMA"], config["GAE_LAMBDA"])
            intrinsic_advantages, intrinsic_targets = calculate_intrinsic_gae(
                traj_batch,
                last_intrinsic_val.squeeze(0),
                config["RND_GAMMA"],
                config["RND_GAE_LAMBDA"],
            )
            advantages = advantages + config["INTRINSIC_ADVANTAGE_COEF"] * intrinsic_advantages

            def update_epoch(update_state: tuple[Any, ...], _: Any):
                def update_minibatch(train_state: RNDTrainState, batch_info: tuple[Any, ...]):
                    init_hstate_batch, traj_batch, advantages, targets, intrinsic_targets = batch_info

                    def loss_fn(params: RNDParams):
                        _, pi, value, intrinsic_value = network.apply(
                            params.policy,
                            init_hstate_batch,
                            (traj_batch.obs, traj_batch.done),
                        )
                        value_loss, policy_loss, entropy, approx_kl, clip_fraction = ppo_losses(
                            pi,
                            value,
                            traj_batch.action,
                            traj_batch.log_prob,
                            traj_batch.value,
                            advantages,
                            targets,
                            config["CLIP_RANGE"],
                        )
                        intrinsic_value_loss = jnp.square(intrinsic_targets - intrinsic_value).mean()
                        prediction = predictor.apply(params.predictor, traj_batch.obs)
                        target_prediction = target.apply(train_state.target_params, traj_batch.obs)
                        rnd_loss = jnp.square(prediction - jax.lax.stop_gradient(target_prediction)).mean()
                        total_loss = (
                            policy_loss
                            + config["VF_COEF"] * (value_loss + intrinsic_value_loss)
                            - config["ENT_COEF"] * entropy
                            + config["RND_LOSS_COEF"] * rnd_loss
                        )
                        return total_loss, {
                            "loss": total_loss,
                            "value_loss": value_loss,
                            "intrinsic_value_loss": intrinsic_value_loss,
                            "policy_loss": policy_loss,
                            "entropy": entropy,
                            "approx_kl": approx_kl,
                            "clip_fraction": clip_fraction,
                            "rnd_loss": rnd_loss,
                        }

                    (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(train_state.params)
                    return train_state.apply_gradients(grads=grads), metrics

                train_state, init_hstate_batch, traj_batch, advantages, targets, intrinsic_targets, rng = update_state
                rng, perm_rng = jax.random.split(rng)
                permutation = jax.random.permutation(perm_rng, config["NUM_ENVS"])
                shuffled_hstate = jnp.take(init_hstate_batch, permutation, axis=1)
                shuffled_traj = tree_map_optional(lambda x: jnp.take(x, permutation, axis=1), traj_batch)
                shuffled_advantages = jnp.take(advantages, permutation, axis=1)
                shuffled_targets = jnp.take(targets, permutation, axis=1)
                shuffled_intrinsic_targets = jnp.take(intrinsic_targets, permutation, axis=1)
                minibatch_hstate = jnp.moveaxis(
                    shuffled_hstate.reshape((2, config["NUM_MINIBATCHES"], config["MINIBATCH_ENVS"], config["GRU_HIDDEN_SIZE"])),
                    1,
                    0,
                )

                def split_time_env(x: jax.Array) -> jax.Array:
                    return jnp.swapaxes(
                        x.reshape((config["NUM_STEPS"], config["NUM_MINIBATCHES"], config["MINIBATCH_ENVS"], *x.shape[2:])),
                        0,
                        1,
                    )

                minibatches = (
                    minibatch_hstate,
                    tree_map_optional(split_time_env, shuffled_traj),
                    split_time_env(shuffled_advantages),
                    split_time_env(shuffled_targets),
                    split_time_env(shuffled_intrinsic_targets),
                )
                train_state, loss_info = jax.lax.scan(update_minibatch, train_state, minibatches)
                return (train_state, init_hstate_batch, traj_batch, advantages, targets, intrinsic_targets, rng), loss_info

            update_state, loss_info = jax.lax.scan(
                update_epoch,
                (train_state, initial_hstate, traj_batch, advantages, targets, intrinsic_targets, rng),
                None,
                config["UPDATE_EPOCHS"],
            )
            train_state, rng = update_state[0], update_state[-1]
            loss_info = jax.tree_util.tree_map(lambda x: x.mean(), loss_info)
            runner_state = (
                train_state,
                env_state,
                last_obs,
                last_done,
                hstate,
                reward_stats,
                rng,
            )
            metrics = {
                "returned_episode": traj_batch.returned_episode,
                "returned_episode_returns": traj_batch.returned_episode_return,
                "returned_discounted_episode_returns": traj_batch.returned_discounted_episode_return,
                "returned_episode_lengths": traj_batch.returned_episode_length,
                "timestep": traj_batch.timestep,
                "loss": loss_info,
                "intrinsic_reward": traj_batch.intrinsic_reward.mean(),
            }
            maybe_emit_progress(
                config,
                seed_index,
                update_idx,
                traj_batch.returned_episode,
                traj_batch.returned_episode_return,
            )
            if config.get("DEBUG", False):
                episode_count = jnp.sum(traj_batch.returned_episode)
                avg_return = jnp.mean(traj_batch.returned_episode_return)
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

        runner_state = (
            train_state,
            env_state,
            obsv,
            jnp.zeros((config["NUM_ENVS"],), dtype=bool),
            init_hstate(config["NUM_ENVS"], config["GRU_HIDDEN_SIZE"]),
            reward_stats,
            rng,
        )
        runner_state, metrics = run_logged_update_scan(
            update_step,
            runner_state,
            num_updates=config["NUM_UPDATES"],
            num_steps=config["NUM_STEPS"],
            update_log_freq=config["UPDATE_LOG_FREQ"],
            steps_log_freq=config["STEPS_LOG_FREQ"],
        )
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
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--study-name", default=None)
    parser.add_argument("--results-path", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Extrinsic discount factor. Defaults to the maze-specific Jaxenstein value.",
    )
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--gru-hidden-size", type=int, default=256)
    parser.add_argument("--cnn-features-dim", type=int, default=256)
    parser.add_argument("--action-concat", action="store_true", help="Condition policy and RND on the previous one-hot action.")
    parser.add_argument("--rnd-hidden-size", type=int, default=128)
    parser.add_argument("--rnd-output-size", type=int, default=128)
    parser.add_argument("--rnd-num-layers", type=int, default=3)
    parser.add_argument("--rnd-gamma", type=float, default=0.99)
    parser.add_argument("--rnd-gae-lambda", type=float, default=None)
    parser.add_argument("--rnd-reward-coef", type=float, default=1.0)
    parser.add_argument("--rnd-loss-coef", type=float, default=0.01)
    parser.add_argument("--intrinsic-advantage-coef", type=float, default=1.0)
    parser.add_argument("--steps-log-freq", type=int, default=1)
    parser.add_argument("--update-log-freq", type=int, default=1)
    parser.add_argument("--progress-log-freq", type=int, default=1)
    parser.add_argument("--debug", action="store_true")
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
    rnd_gae_lambda = args.gae_lambda if args.rnd_gae_lambda is None else args.rnd_gae_lambda
    gamma = default_maze_gamma(args.maze) if args.gamma is None else args.gamma
    return {
        "LR": args.learning_rate,
        "NUM_ENVS": args.n_envs,
        "NUM_STEPS": args.n_steps,
        "TOTAL_TIMESTEPS": args.total_timesteps,
        "UPDATE_EPOCHS": args.n_epochs,
        "GAMMA": gamma,
        "GAE_LAMBDA": args.gae_lambda,
        "CLIP_RANGE": args.clip_range,
        "ENT_COEF": args.ent_coef,
        "VF_COEF": args.vf_coef,
        "MAX_GRAD_NORM": args.max_grad_norm,
        "MAZE": args.maze,
        "IMAGE_SIZE": args.image_size,
        "GRU_HIDDEN_SIZE": args.gru_hidden_size,
        "CNN_FEATURES_DIM": args.cnn_features_dim,
        "ACTION_CONCAT": args.action_concat,
        "RND_HIDDEN_SIZE": args.rnd_hidden_size,
        "RND_OUTPUT_SIZE": args.rnd_output_size,
        "RND_NUM_LAYERS": args.rnd_num_layers,
        "RND_GAMMA": args.rnd_gamma,
        "RND_GAE_LAMBDA": rnd_gae_lambda,
        "RND_REWARD_COEF": args.rnd_reward_coef,
        "RND_LOSS_COEF": args.rnd_loss_coef,
        "INTRINSIC_ADVANTAGE_COEF": args.intrinsic_advantage_coef,
        "STEPS_LOG_FREQ": args.steps_log_freq,
        "UPDATE_LOG_FREQ": args.update_log_freq,
        "PROGRESS_LOG_FREQ": args.progress_log_freq,
        "NUM_SEEDS": args.num_seeds,
        "DEBUG": args.debug,
    }


def build_logs(out: dict[str, Any], config: dict[str, Any], update_log_freq: int) -> list[dict[str, Any]]:
    metrics = out["metrics"]
    returned_episode = np.asarray(metrics["returned_episode"], dtype=bool)
    returned_episode_returns = np.asarray(metrics["returned_episode_returns"])
    returned_discounted_episode_returns = np.asarray(metrics["returned_discounted_episode_returns"])
    returned_episode_lengths = np.asarray(metrics["returned_episode_lengths"])
    loss_info = metrics["loss"]
    logs = []
    for update_idx, update in enumerate(logged_update_numbers(config["NUM_UPDATES"], update_log_freq)):
        done = returned_episode[:, update_idx]
        update_returns = returned_episode_returns[:, update_idx]
        update_discounted_returns = returned_discounted_episode_returns[:, update_idx]
        update_lengths = returned_episode_lengths[:, update_idx]
        row = {
            "update": int(update),
            "timesteps_per_seed": int(update) * config["NUM_STEPS"] * config["NUM_ENVS"],
            "episodes": int(done.sum()),
            "ep_rew_mean": mean_or_none(update_returns),
            "ep_discounted_rew_mean": mean_or_none(update_discounted_returns),
            "ep_len_mean": mean_or_none(update_lengths),
            "intrinsic_reward": float(np.asarray(metrics["intrinsic_reward"])[:, update_idx].mean()),
        }
        for name in (
            "loss",
            "policy_loss",
            "value_loss",
            "intrinsic_value_loss",
            "rnd_loss",
            "entropy",
            "approx_kl",
            "clip_fraction",
        ):
            value = np.asarray(loss_info[name])[:, update_idx].mean()
            row["entropy_loss" if name == "entropy" else name] = float(-value if name == "entropy" else value)
        logs.append(row)
    return logs


def save_results(
    path: Path,
    args: argparse.Namespace,
    config: dict[str, Any],
    timing: dict[str, Any],
    logs: list[dict[str, Any]],
    output_dir: Path,
    device_info: dict[str, Any],
    metrics_path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    args_dict = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    path.write_text(
        json.dumps(
            {
                "args": args_dict,
                "env": "jaxenstein",
                "algorithm": "ppo_rnd",
                "study_name": args.study_name,
                "output_dir": str(output_dir),
                "device": device_info,
                "rnn_type": "gru_policy",
                "rnd": "non_recurrent_mlp",
                "cnn": "data-efficient",
                "image_normalization": "uint8_div_255_in_network",
                "action_concat": args.action_concat,
                "num_updates": config["NUM_UPDATES"],
                "expected_num_updates": int(
                    np.ceil(config["TOTAL_TIMESTEPS"] / (config["NUM_STEPS"] * config["NUM_ENVS"]))
                ),
                "rollout_steps_per_update": config["NUM_STEPS"],
                "envs_per_update": config["NUM_ENVS"],
                "steps_log_freq": args.steps_log_freq,
                "update_log_freq": args.update_log_freq,
                "progress_log_freq": args.progress_log_freq,
                "completed_timesteps_per_seed": config["COMPLETED_TIMESTEPS"],
                "aggregate_completed_timesteps": config["COMPLETED_TIMESTEPS"] * args.num_seeds,
                "metrics_path": str(metrics_path),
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
    metrics_path = results_path.with_suffix(".npy")
    save_results_payload(
        metrics_path,
        {
            **build_results_payload(
                out,
                args,
                config,
                algorithm="ppo_rnd",
                timing=timing,
                output_dir=run_dir,
                device_info=device_info,
            ),
            "results_path": str(metrics_path),
            "json_results_path": str(results_path),
        },
    )
    save_results(
        results_path,
        args,
        config,
        timing,
        build_logs(out, config, args.update_log_freq),
        run_dir,
        device_info,
        metrics_path,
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
