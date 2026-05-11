#!/usr/bin/env python3
"""Train recurrent PPO with a simplified ICM intrinsic reward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, NamedTuple

from flax import struct
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
import jax
import jax.numpy as jnp
import numpy as np
import optax

from baselines.agents.common import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MAZE,
    ActorCriticRNN,
    DataEfficientCNN,
    ScannedGRU,
    TrainingResult,
    add_time_axis,
    block_until_ready,
    build_results_payload,
    calculate_gae,
    concat_action_features,
    debug_update_callback,
    default_maze_gamma,
    format_duration,
    init_hstate,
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
)


DEFAULT_RUN_DIR = Path("runs") / "jax_ppo_icm_jaxenstein"


class Transition(NamedTuple):
    done: jax.Array
    next_done: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    reward_e: jax.Array
    reward_i: jax.Array
    log_prob: jax.Array
    obs: Any
    next_obs: Any
    returned_episode: jax.Array
    returned_episode_return: jax.Array
    returned_discounted_episode_return: jax.Array
    returned_episode_length: jax.Array
    timestep: jax.Array


class ExplorationBatch(NamedTuple):
    done: jax.Array
    next_done: jax.Array
    action: jax.Array
    obs: Any
    next_obs: Any


class ICMHiddenState(NamedTuple):
    policy: jax.Array
    icm: jax.Array


class ICMParams(NamedTuple):
    policy: Any
    encoder: Any
    forward: Any
    inverse: Any


class ICMOptimizers(NamedTuple):
    policy: optax.GradientTransformation
    encoder: optax.GradientTransformation
    forward: optax.GradientTransformation
    inverse: optax.GradientTransformation


@struct.dataclass
class ICMOptState:
    policy: Any
    encoder: Any
    forward: Any
    inverse: Any


@struct.dataclass
class ICMTrainState:
    step: jax.Array
    params: ICMParams
    opt_state: ICMOptState
    optimizers: ICMOptimizers = struct.field(pytree_node=False)

    @classmethod
    def create(cls, *, params: ICMParams, optimizers: ICMOptimizers) -> "ICMTrainState":
        return cls(
            step=jnp.asarray(0, dtype=jnp.int32),
            params=params,
            opt_state=ICMOptState(
                policy=optimizers.policy.init(params.policy),
                encoder=optimizers.encoder.init(params.encoder),
                forward=optimizers.forward.init(params.forward),
                inverse=optimizers.inverse.init(params.inverse),
            ),
            optimizers=optimizers,
        )

    def apply_policy_gradients(self, grads) -> "ICMTrainState":
        updates, opt_state = self.optimizers.policy.update(grads, self.opt_state.policy, self.params.policy)
        return self.replace(
            step=self.step + 1,
            params=self.params._replace(policy=optax.apply_updates(self.params.policy, updates)),
            opt_state=self.opt_state.replace(policy=opt_state),
        )

    def apply_encoder_inverse_gradients(self, encoder_grads, inverse_grads) -> "ICMTrainState":
        encoder_updates, encoder_state = self.optimizers.encoder.update(
            encoder_grads,
            self.opt_state.encoder,
            self.params.encoder,
        )
        inverse_updates, inverse_state = self.optimizers.inverse.update(
            inverse_grads,
            self.opt_state.inverse,
            self.params.inverse,
        )
        return self.replace(
            params=self.params._replace(
                encoder=optax.apply_updates(self.params.encoder, encoder_updates),
                inverse=optax.apply_updates(self.params.inverse, inverse_updates),
            ),
            opt_state=self.opt_state.replace(encoder=encoder_state, inverse=inverse_state),
        )

    def apply_forward_gradients(self, grads) -> "ICMTrainState":
        updates, opt_state = self.optimizers.forward.update(grads, self.opt_state.forward, self.params.forward)
        return self.replace(
            params=self.params._replace(forward=optax.apply_updates(self.params.forward, updates)),
            opt_state=self.opt_state.replace(forward=opt_state),
        )


class ICMEncoderRNN(nn.Module):
    latent_size: int
    cnn_features_dim: int = 256
    condition_on_prev_action: bool = False

    @nn.compact
    def __call__(self, hidden: jax.Array, inputs: tuple[Any, jax.Array]) -> tuple[jax.Array, jax.Array]:
        observation, dones = inputs
        embedding = DataEfficientCNN(features_dim=self.cnn_features_dim)(observation.obs if hasattr(observation, "obs") else observation)
        embedding = concat_action_features(
            embedding,
            observation,
            enabled=self.condition_on_prev_action,
        )
        return ScannedGRU(self.latent_size, name="icm_gru")(hidden, (embedding, dones))


class ICMForward(nn.Module):
    action_dim: int
    latent_size: int
    hidden_size: int = 256
    num_layers: int = 2

    @nn.compact
    def __call__(self, latent: jax.Array, action: jax.Array) -> jax.Array:
        action_features = jax.nn.one_hot(action, self.action_dim, dtype=jnp.float32)
        x = jnp.concatenate((latent, action_features), axis=-1)
        for _ in range(self.num_layers):
            x = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
            x = nn.relu(x)
        return nn.Dense(self.latent_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)


class ICMInverse(nn.Module):
    action_dim: int
    hidden_size: int = 256
    num_layers: int = 2

    @nn.compact
    def __call__(self, latent: jax.Array, next_latent: jax.Array) -> jax.Array:
        x = jnp.concatenate((latent, next_latent), axis=-1)
        for _ in range(self.num_layers):
            x = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
            x = nn.relu(x)
        return nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)


def init_icm_hidden(batch_size: int, latent_size: int) -> jax.Array:
    return jnp.zeros((batch_size, latent_size), dtype=jnp.float32)


def make_optimizers(config: dict[str, Any]) -> ICMOptimizers:
    def adam(learning_rate: float) -> optax.GradientTransformation:
        return optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(learning_rate, eps=1e-5))

    return ICMOptimizers(
        policy=adam(config["LR"]),
        encoder=adam(config["ICM_LR"]),
        forward=adam(config["ICM_LR"]),
        inverse=adam(config["ICM_LR"]),
    )


def encode_icm_step(
    encoder: ICMEncoderRNN,
    encoder_params,
    hidden: jax.Array,
    obs,
    done: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    next_hidden, latent = encoder.apply(encoder_params, hidden, (add_time_axis(obs), done[None, :]))
    return next_hidden, latent.squeeze(0)


def encode_icm_sequence(
    encoder: ICMEncoderRNN,
    encoder_params,
    init_hidden: jax.Array,
    batch: ExplorationBatch,
) -> tuple[jax.Array, jax.Array]:
    final_hidden, latent_obs = encoder.apply(encoder_params, init_hidden, (batch.obs, batch.done))
    last_next_obs = tree_map_optional(lambda x: x[-1][None, ...], batch.next_obs)
    _, last_next_latent = encoder.apply(
        encoder_params,
        final_hidden,
        (last_next_obs, batch.next_done[-1][None, :]),
    )
    latent_next_obs = jnp.concatenate((latent_obs[1:], last_next_latent), axis=0)
    return latent_obs, latent_next_obs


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
        )
        encoder = ICMEncoderRNN(
            config["ICM_LATENT_SIZE"],
            config["CNN_FEATURES_DIM"],
            condition_on_prev_action=config["ACTION_CONCAT"],
        )
        forward = ICMForward(
            NUM_ACTIONS,
            config["ICM_LATENT_SIZE"],
            config["ICM_HIDDEN_SIZE"],
            config["ICM_NUM_LAYERS"],
        )
        inverse = ICMInverse(NUM_ACTIONS, config["ICM_HIDDEN_SIZE"], config["ICM_NUM_LAYERS"])

        init_obs = make_initial_observation(
            jnp.zeros((config["NUM_ENVS"], config["IMAGE_SIZE"], config["IMAGE_SIZE"], 3), dtype=jnp.uint8),
            action_concat=config["ACTION_CONCAT"],
            action_dim=NUM_ACTIONS,
        )
        init_done = jnp.zeros((1, config["NUM_ENVS"]), dtype=bool)
        init_hidden = ICMHiddenState(
            policy=init_hstate(config["NUM_ENVS"], config["GRU_HIDDEN_SIZE"]),
            icm=init_icm_hidden(config["NUM_ENVS"], config["ICM_LATENT_SIZE"]),
        )
        rng, policy_rng, encoder_rng, forward_rng, inverse_rng = jax.random.split(rng, 5)
        policy_params = network.init(policy_rng, init_hidden.policy, (add_time_axis(init_obs), init_done))
        encoder_params = encoder.init(encoder_rng, init_hidden.icm, (add_time_axis(init_obs), init_done))
        forward_params = forward.init(
            forward_rng,
            jnp.zeros((config["NUM_ENVS"], config["ICM_LATENT_SIZE"]), dtype=jnp.float32),
            jnp.zeros((config["NUM_ENVS"],), dtype=jnp.int32),
        )
        inverse_params = inverse.init(
            inverse_rng,
            jnp.zeros((config["NUM_ENVS"], config["ICM_LATENT_SIZE"]), dtype=jnp.float32),
            jnp.zeros((config["NUM_ENVS"], config["ICM_LATENT_SIZE"]), dtype=jnp.float32),
        )
        train_state = ICMTrainState.create(
            params=ICMParams(
                policy=policy_params,
                encoder=encoder_params,
                forward=forward_params,
                inverse=inverse_params,
            ),
            optimizers=make_optimizers(config),
        )

        rng, reset_rng = jax.random.split(rng)
        raw_obs, env_state = jax.vmap(env.reset)(jax.random.split(reset_rng, config["NUM_ENVS"]))
        obsv = make_initial_observation(raw_obs, action_concat=config["ACTION_CONCAT"], action_dim=NUM_ACTIONS)

        def update_step(runner_state: tuple[Any, ...], update_idx: jax.Array):
            def env_step(runner_state: tuple[Any, ...], _: Any):
                train_state, env_state, last_obs, last_done, hidden_state, rng = runner_state
                rng, action_rng, step_rng, reset_rng = jax.random.split(rng, 4)
                policy_hidden, pi, value = network.apply(
                    train_state.params.policy,
                    hidden_state.policy,
                    (add_time_axis(last_obs), last_done[None, :]),
                )
                icm_hidden, latent_obs = encode_icm_step(
                    encoder,
                    train_state.params.encoder,
                    hidden_state.icm,
                    last_obs,
                    last_done,
                )
                hidden_state = ICMHiddenState(policy=policy_hidden, icm=icm_hidden)

                action = pi.sample(seed=action_rng).squeeze(0)
                log_prob = pi.log_prob(action).squeeze(0)
                value = value.squeeze(0)

                step_obs, step_state, reward_e, done, info = jax.vmap(env.step)(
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

                _, latent_next_obs = encode_icm_step(
                    encoder,
                    train_state.params.encoder,
                    hidden_state.icm,
                    obsv,
                    done,
                )
                latent_next_pred = forward.apply(train_state.params.forward, latent_obs, action)
                mask = (1.0 - done.astype(jnp.float32))[..., None]
                reward_i = config["ICM_REWARD_COEF"] * jnp.square((latent_next_obs - latent_next_pred) * mask).mean(axis=-1)
                reward = reward_e + reward_i

                transition = Transition(
                    last_done,
                    done,
                    action,
                    value,
                    reward,
                    reward_e,
                    reward_i,
                    log_prob,
                    last_obs,
                    obsv,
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
                    hidden_state,
                    rng,
                )
                return runner_state, transition

            initial_hidden = runner_state[4]
            runner_state, traj_batch = jax.lax.scan(env_step, runner_state, None, config["NUM_STEPS"])
            train_state, env_state, last_obs, last_done, hidden_state, rng = runner_state
            _, _, last_val = network.apply(
                train_state.params.policy,
                hidden_state.policy,
                (add_time_axis(last_obs), last_done[None, :]),
            )
            advantages, targets = calculate_gae(traj_batch, last_val.squeeze(0), last_done, config["GAMMA"], config["GAE_LAMBDA"])

            def update_epoch(update_state: tuple[Any, ...], _: Any):
                def update_minibatch(train_state: ICMTrainState, batch_info: tuple[Any, ...]):
                    init_policy_hidden, traj_batch, advantages, targets = batch_info

                    def loss_fn(policy_params):
                        _, pi, value = network.apply(policy_params, init_policy_hidden, (traj_batch.obs, traj_batch.done))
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
                        total_loss = policy_loss + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
                        return total_loss, {
                            "loss": total_loss,
                            "value_loss": value_loss,
                            "policy_loss": policy_loss,
                            "entropy": entropy,
                            "approx_kl": approx_kl,
                            "clip_fraction": clip_fraction,
                        }

                    (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(train_state.params.policy)
                    return train_state.apply_policy_gradients(grads), metrics

                train_state, init_policy_hidden, traj_batch, advantages, targets, rng = update_state
                rng, perm_rng = jax.random.split(rng)
                permutation = jax.random.permutation(perm_rng, config["NUM_ENVS"])
                shuffled_hstate = jnp.take(init_policy_hidden, permutation, axis=1)
                shuffled_traj = tree_map_optional(lambda x: jnp.take(x, permutation, axis=1), traj_batch)
                shuffled_advantages = jnp.take(advantages, permutation, axis=1)
                shuffled_targets = jnp.take(targets, permutation, axis=1)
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
                )
                train_state, loss_info = jax.lax.scan(update_minibatch, train_state, minibatches)
                return (train_state, init_policy_hidden, traj_batch, advantages, targets, rng), loss_info

            def inverse_loss(encoder_params, init_icm_hidden, inverse_params, batch: ExplorationBatch):
                latent_obs, latent_next_obs = encode_icm_sequence(encoder, encoder_params, init_icm_hidden, batch)
                inverse_logits = inverse.apply(inverse_params, latent_obs, latent_next_obs)
                loss = optax.softmax_cross_entropy_with_integer_labels(inverse_logits, batch.action)
                loss = (loss * (1.0 - batch.next_done.astype(jnp.float32))).mean()
                return config["ICM_INVERSE_LOSS_COEF"] * loss

            def forward_loss(encoder_params, init_icm_hidden, forward_params, batch: ExplorationBatch):
                latent_obs, latent_next_obs = encode_icm_sequence(encoder, encoder_params, init_icm_hidden, batch)
                latent_next_pred = forward.apply(forward_params, jax.lax.stop_gradient(latent_obs), batch.action)
                mask = (1.0 - batch.next_done.astype(jnp.float32))[..., None]
                loss = jnp.square((jax.lax.stop_gradient(latent_next_obs) - latent_next_pred) * mask).mean()
                return config["ICM_FORWARD_LOSS_COEF"] * loss

            def update_exploration_epoch(update_state: tuple[Any, ...], _: Any):
                def update_exploration_minibatch(train_state: ICMTrainState, batch_info: tuple[Any, ...]):
                    init_icm_hidden, batch = batch_info
                    inv_loss, (encoder_grads, inverse_grads) = jax.value_and_grad(
                        inverse_loss,
                        argnums=(0, 2),
                    )(
                        train_state.params.encoder,
                        init_icm_hidden,
                        train_state.params.inverse,
                        batch,
                    )
                    train_state = train_state.apply_encoder_inverse_gradients(encoder_grads, inverse_grads)
                    fwd_loss, forward_grads = jax.value_and_grad(forward_loss, argnums=2)(
                        train_state.params.encoder,
                        init_icm_hidden,
                        train_state.params.forward,
                        batch,
                    )
                    train_state = train_state.apply_forward_gradients(forward_grads)
                    return train_state, {
                        "icm_forward_loss": fwd_loss,
                        "icm_inverse_loss": inv_loss,
                    }

                train_state, init_icm_hidden, exploration_batch, rng = update_state
                rng, perm_rng = jax.random.split(rng)
                permutation = jax.random.permutation(perm_rng, config["NUM_ENVS"])
                shuffled_hidden = jnp.take(init_icm_hidden, permutation, axis=0)
                shuffled_batch = tree_map_optional(lambda x: jnp.take(x, permutation, axis=1), exploration_batch)
                minibatch_hidden = shuffled_hidden.reshape((config["NUM_MINIBATCHES"], config["MINIBATCH_ENVS"], config["ICM_LATENT_SIZE"]))

                def split_time_env(x: jax.Array) -> jax.Array:
                    return jnp.swapaxes(
                        x.reshape((config["NUM_STEPS"], config["NUM_MINIBATCHES"], config["MINIBATCH_ENVS"], *x.shape[2:])),
                        0,
                        1,
                    )

                minibatches = (minibatch_hidden, tree_map_optional(split_time_env, shuffled_batch))
                train_state, metrics = jax.lax.scan(update_exploration_minibatch, train_state, minibatches)
                return (train_state, init_icm_hidden, exploration_batch, rng), metrics

            update_state, loss_info = jax.lax.scan(
                update_epoch,
                (train_state, initial_hidden.policy, traj_batch, advantages, targets, rng),
                None,
                config["UPDATE_EPOCHS"],
            )
            train_state, rng = update_state[0], update_state[-1]
            loss_info = jax.tree_util.tree_map(lambda x: x.mean(), loss_info)
            exploration_batch = ExplorationBatch(
                done=traj_batch.done,
                next_done=traj_batch.next_done,
                action=traj_batch.action,
                obs=traj_batch.obs,
                next_obs=traj_batch.next_obs,
            )
            exploration_state, exploration_info = jax.lax.scan(
                update_exploration_epoch,
                (train_state, initial_hidden.icm, exploration_batch, rng),
                None,
                config["ICM_UPDATE_EPOCHS"],
            )
            train_state, rng = exploration_state[0], exploration_state[-1]
            exploration_info = jax.tree_util.tree_map(lambda x: x.mean(), exploration_info)
            runner_state = (
                train_state,
                env_state,
                last_obs,
                last_done,
                hidden_state,
                rng,
            )
            metrics = {
                "returned_episode": traj_batch.returned_episode,
                "returned_episode_returns": traj_batch.returned_episode_return,
                "returned_discounted_episode_returns": traj_batch.returned_discounted_episode_return,
                "returned_episode_lengths": traj_batch.returned_episode_length,
                "timestep": traj_batch.timestep,
                "loss": loss_info,
                "exploration_loss": exploration_info,
                "reward_i": traj_batch.reward_i.mean(),
                "reward_e": traj_batch.reward_e.mean(),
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
            init_hidden,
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
    parser.add_argument("--icm-learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--icm-update-epochs", type=int, default=1)
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Discount factor. Defaults to the maze-specific Jaxenstein value.",
    )
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--gru-hidden-size", type=int, default=256)
    parser.add_argument("--cnn-features-dim", type=int, default=256)
    parser.add_argument("--action-concat", action="store_true", help="Condition policy and ICM encoder on the previous one-hot action.")
    parser.add_argument("--icm-latent-size", type=int, default=128)
    parser.add_argument("--icm-hidden-size", type=int, default=256)
    parser.add_argument("--icm-num-layers", type=int, default=2)
    parser.add_argument("--icm-reward-coef", type=float, default=1.0)
    parser.add_argument("--icm-forward-loss-coef", type=float, default=1.0)
    parser.add_argument("--icm-inverse-loss-coef", type=float, default=1.0)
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
    gamma = default_maze_gamma(args.maze) if args.gamma is None else args.gamma
    return {
        "LR": args.learning_rate,
        "ICM_LR": args.icm_learning_rate,
        "NUM_ENVS": args.n_envs,
        "NUM_STEPS": args.n_steps,
        "TOTAL_TIMESTEPS": args.total_timesteps,
        "UPDATE_EPOCHS": args.n_epochs,
        "ICM_UPDATE_EPOCHS": args.icm_update_epochs,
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
        "ICM_LATENT_SIZE": args.icm_latent_size,
        "ICM_HIDDEN_SIZE": args.icm_hidden_size,
        "ICM_NUM_LAYERS": args.icm_num_layers,
        "ICM_REWARD_COEF": args.icm_reward_coef,
        "ICM_FORWARD_LOSS_COEF": args.icm_forward_loss_coef,
        "ICM_INVERSE_LOSS_COEF": args.icm_inverse_loss_coef,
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
    policy_loss = metrics["loss"]
    exploration_loss = metrics["exploration_loss"]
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
            "reward_i": float(np.asarray(metrics["reward_i"])[:, update_idx].mean()),
            "reward_e": float(np.asarray(metrics["reward_e"])[:, update_idx].mean()),
        }
        for name in ("loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
            value = np.asarray(policy_loss[name])[:, update_idx].mean()
            row["entropy_loss" if name == "entropy" else name] = float(-value if name == "entropy" else value)
        for name in ("icm_forward_loss", "icm_inverse_loss"):
            row[name] = float(np.asarray(exploration_loss[name])[:, update_idx].mean())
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
                "algorithm": "ppo_icm",
                "study_name": args.study_name,
                "output_dir": str(output_dir),
                "device": device_info,
                "rnn_type": "gru_policy",
                "icm": "recurrent_encoder_forward_inverse",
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
                algorithm="ppo_icm",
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
