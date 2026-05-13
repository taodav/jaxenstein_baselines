from __future__ import annotations

from dataclasses import dataclass
import functools
from pathlib import Path
from typing import Any, NamedTuple

import distrax
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
import jax
import jax.numpy as jnp
import numpy as np


DEFAULT_MAZE = "my-way-home"
DEFAULT_IMAGE_SIZE = 64
RND_INPUT_NORMALIZATION_EPS = 1e-8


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


class Observation(NamedTuple):
    obs: jax.Array
    prev_action: jax.Array | None = None


class RunningMoments(NamedTuple):
    mean: jax.Array
    var: jax.Array
    count: jax.Array
    return_val: jax.Array | None = None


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


def progress_update_callback(
    seed_index: Any,
    num_seeds: Any,
    update: Any,
    num_updates: Any,
    completed_timesteps: Any,
    total_timesteps: Any,
    avg_return: Any,
    episodes: Any,
) -> None:
    seed_index_i = int(np.asarray(seed_index))
    num_seeds_i = int(np.asarray(num_seeds))
    update_i = int(np.asarray(update))
    num_updates_i = int(np.asarray(num_updates))
    completed_timesteps_i = int(np.asarray(completed_timesteps))
    total_timesteps_i = int(np.asarray(total_timesteps))
    avg_return_f = float(np.asarray(avg_return))
    episodes_i = int(np.asarray(episodes))

    percent_finished = 100.0 * completed_timesteps_i / max(total_timesteps_i, 1)
    seed_prefix = f"seed={seed_index_i} " if num_seeds_i > 1 else ""
    message = (
        f"{seed_prefix}[progress] {percent_finished:5.1f}% "
        f"({completed_timesteps_i}/{total_timesteps_i} timesteps, "
        f"update {update_i}/{num_updates_i})"
    )
    if episodes_i > 0 and np.isfinite(avg_return_f):
        message += f", avg_return={avg_return_f:.3f}, episodes={episodes_i}"
    else:
        message += f", episodes={episodes_i}"
    print(message, flush=True)


def maybe_emit_progress(
    config: dict[str, Any],
    seed_index: jax.Array,
    update_idx: jax.Array,
    returned_episode: jax.Array,
    returned_episode_returns: jax.Array,
) -> None:
    progress_log_freq = max(1, int(config.get("PROGRESS_LOG_FREQ", config.get("UPDATE_LOG_FREQ", 1))))

    update = update_idx + 1
    should_log = jnp.logical_or(
        (update % progress_log_freq) == 0,
        update == jnp.asarray(config["NUM_UPDATES"], dtype=jnp.int32),
    )
    episode_count = jnp.sum(returned_episode)
    avg_return = jnp.mean(returned_episode_returns)
    completed_timesteps = jnp.minimum(
        update * config["NUM_STEPS"] * config["NUM_ENVS"],
        jnp.asarray(config["TOTAL_TIMESTEPS"], dtype=jnp.int32),
    )

    def emit(_):
        jax.debug.callback(
            progress_update_callback,
            seed_index,
            jnp.asarray(config.get("NUM_SEEDS", 1), dtype=jnp.int32),
            update,
            jnp.asarray(config["NUM_UPDATES"], dtype=jnp.int32),
            completed_timesteps,
            jnp.asarray(config["TOTAL_TIMESTEPS"], dtype=jnp.int32),
            avg_return,
            episode_count,
            ordered=True,
        )
        return None

    jax.lax.cond(should_log, emit, lambda _: None, operand=None)


def maze_names() -> list[str]:
    from jes.maps import HEALTH_GATHERING_MAPS_BY_NAME, MAPS_BY_NAME

    return sorted(set(MAPS_BY_NAME) | set(HEALTH_GATHERING_MAPS_BY_NAME))


def default_maze_gamma(maze_name: str) -> float:
    from jes.maps import DEFAULT_DISCOUNT_GAMMA, MAP_DISCOUNT_GAMMAS_BY_NAME

    return float(MAP_DISCOUNT_GAMMAS_BY_NAME.get(maze_name, DEFAULT_DISCOUNT_GAMMA))


def env_action_dim(env: Any) -> int:
    from jes import NUM_ACTIONS

    return int(getattr(env, "num_actions", NUM_ACTIONS))


def make_jaxenstein_env(maze_name: str, image_size: int) -> Any:
    from jes import HealthGatheringEnv, RayMazeEnv
    from jes.maps import (
        DEFAULT_DISCOUNT_GAMMA,
        HEALTH_GATHERING_EPISODE_HORIZONS_BY_NAME,
        HEALTH_GATHERING_MAPS_BY_NAME,
        HEALTH_GATHERING_RENDER_KWARGS_BY_NAME,
        MAP_EPISODE_HORIZONS_BY_NAME,
        MAP_DISCOUNT_GAMMAS_BY_NAME,
        MAP_RENDER_KWARGS_BY_NAME,
        MAP_REWARD_KWARGS_BY_NAME,
        MAPS_BY_NAME,
    )

    if maze_name in HEALTH_GATHERING_MAPS_BY_NAME:
        env_kwargs = dict(HEALTH_GATHERING_RENDER_KWARGS_BY_NAME.get(maze_name, {}))
        env_kwargs.update(img_h=image_size, img_w=image_size)
        if maze_name in HEALTH_GATHERING_EPISODE_HORIZONS_BY_NAME:
            env_kwargs["episode_horizons"] = HEALTH_GATHERING_EPISODE_HORIZONS_BY_NAME[maze_name]
        env_kwargs["gamma"] = MAP_DISCOUNT_GAMMAS_BY_NAME.get(maze_name, DEFAULT_DISCOUNT_GAMMA)
        return HealthGatheringEnv.from_ascii([HEALTH_GATHERING_MAPS_BY_NAME[maze_name]], **env_kwargs)

    env_kwargs = dict(MAP_RENDER_KWARGS_BY_NAME.get(maze_name, {}))
    env_kwargs.update(MAP_REWARD_KWARGS_BY_NAME.get(maze_name, {}))
    env_kwargs.update(img_h=image_size, img_w=image_size)
    if maze_name in MAP_EPISODE_HORIZONS_BY_NAME:
        env_kwargs["episode_horizons"] = MAP_EPISODE_HORIZONS_BY_NAME[maze_name]
    if maze_name in MAP_DISCOUNT_GAMMAS_BY_NAME:
        env_kwargs["gamma"] = MAP_DISCOUNT_GAMMAS_BY_NAME[maze_name]
    return RayMazeEnv.from_ascii([MAPS_BY_NAME[maze_name]], **env_kwargs)


def make_logged_jaxenstein_env(
    maze_name: str,
    image_size: int,
    gamma: float | None = None,
) -> Any:
    from baselines.wrappers import AutoResetEnvWrapper, JaxensteinGymnaxWrapper, LogWrapper

    env = JaxensteinGymnaxWrapper(make_jaxenstein_env(maze_name, image_size))
    log_gamma = env.gamma if gamma is None else gamma
    env = AutoResetEnvWrapper(env)
    return LogWrapper(
        env,
        gamma=log_gamma,
    )


def tree_map_optional(fn, tree):
    return jax.tree_util.tree_map(
        lambda x: x if x is None else fn(x),
        tree,
        is_leaf=lambda x: x is None,
    )


def add_time_axis(value):
    return tree_map_optional(lambda x: x[None, ...], value)


def observation_array(observation) -> jax.Array:
    return observation.obs if isinstance(observation, Observation) else observation


def prev_action_array(observation) -> jax.Array | None:
    return observation.prev_action if isinstance(observation, Observation) else None


def make_initial_observation(obs: jax.Array, *, action_concat: bool, action_dim: int):
    if not action_concat:
        return obs
    return Observation(
        obs=obs,
        prev_action=jnp.zeros((obs.shape[0], action_dim), dtype=jnp.float32),
    )


def action_features(action: jax.Array, action_dim: int) -> jax.Array:
    return jax.nn.one_hot(action, action_dim, dtype=jnp.float32)


def make_next_observation(
    obs: jax.Array,
    action: jax.Array,
    done: jax.Array,
    *,
    action_concat: bool,
    action_dim: int,
):
    if not action_concat:
        return obs
    features = action_features(action, action_dim)
    features = jnp.where(done[:, None], jnp.zeros_like(features), features)
    return Observation(obs=obs, prev_action=features)


def concat_optional_action_features(embedding: jax.Array, action: jax.Array | None, *, enabled: bool) -> jax.Array:
    if not enabled or action is None:
        return embedding
    action = jnp.asarray(action, dtype=jnp.float32).reshape((*action.shape[:-1], -1))
    return jnp.concatenate((embedding, action), axis=-1)


def concat_action_features(embedding: jax.Array, observation, *, enabled: bool) -> jax.Array:
    return concat_optional_action_features(embedding, prev_action_array(observation), enabled=enabled)


def normalize_image_obs(obs: jax.Array) -> jax.Array:
    obs = jnp.asarray(obs)
    x = obs.astype(jnp.float32)
    return x / 255.0 if obs.dtype == jnp.uint8 else x


def flatten_observation(observation, *, is_image: bool, normalize_images: bool = True) -> jax.Array:
    obs = observation_array(observation)
    x = normalize_image_obs(obs) if normalize_images and is_image else jnp.asarray(obs, dtype=jnp.float32)
    event_ndim = 3 if is_image else 1
    return x.reshape((*x.shape[:-event_ndim], -1))


def init_running_moments(return_val: jax.Array | None = None) -> RunningMoments:
    if return_val is None:
        return_val = jnp.asarray(0.0, dtype=jnp.float32)
    return RunningMoments(
        mean=jnp.asarray(0.0, dtype=jnp.float32),
        var=jnp.asarray(1.0, dtype=jnp.float32),
        count=jnp.asarray(1e-4, dtype=jnp.float32),
        return_val=jnp.asarray(return_val, dtype=jnp.float32),
    )


def update_running_moments(stats: RunningMoments, values: jax.Array) -> RunningMoments:
    values = jnp.asarray(values, dtype=jnp.float32).reshape(-1)
    batch_mean = values.mean()
    batch_var = values.var()
    batch_count = jnp.asarray(values.shape[0], dtype=jnp.float32)
    delta = batch_mean - stats.mean
    total_count = stats.count + batch_count
    mean = stats.mean + delta * batch_count / total_count
    m_a = stats.var * stats.count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + jnp.square(delta) * stats.count * batch_count / total_count
    var = m2 / total_count
    return RunningMoments(mean=mean, var=var, count=total_count, return_val=stats.return_val)


def update_running_return_stats(
    stats: RunningMoments,
    rewards: jax.Array,
    prev_done: jax.Array,
    gamma: float,
) -> RunningMoments:
    rewards = jnp.asarray(rewards, dtype=jnp.float32)
    prev_done = jnp.asarray(prev_done, dtype=jnp.float32)
    previous_returns = jnp.asarray(0.0, dtype=jnp.float32) if stats.return_val is None else stats.return_val
    discounted_returns = previous_returns * jnp.asarray(gamma, dtype=jnp.float32) * (1.0 - prev_done) + rewards
    return update_running_moments(stats, discounted_returns)._replace(return_val=discounted_returns)


class DataEfficientCNN(nn.Module):
    features_dim: int = 256

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        x = normalize_image_obs(obs)
        x = nn.Conv(
            32,
            (5, 5),
            strides=(5, 5),
            padding="VALID",
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="conv1",
        )(x)
        x = nn.relu(x)
        x = nn.Conv(
            64,
            (5, 5),
            strides=(5, 5),
            padding="VALID",
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="conv2",
        )(x)
        x = nn.relu(x)
        x = x.reshape((*x.shape[:-3], -1))
        x = nn.Dense(
            self.features_dim,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="linear",
        )(x)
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
    condition_on_prev_action: bool = False
    use_intrinsic_critic: bool = False

    @nn.compact
    def __call__(self, hidden: jax.Array, x: tuple[Any, jax.Array]):
        observation, dones = x
        embedding = DataEfficientCNN(features_dim=self.cnn_features_dim)(observation_array(observation))
        embedding = concat_action_features(
            embedding,
            observation,
            enabled=self.condition_on_prev_action,
        )
        actor_hidden, actor_embedding = ScannedGRU(self.gru_hidden_size, name="actor_gru")(hidden[0], (embedding, dones))
        critic_hidden, critic_embedding = ScannedGRU(self.gru_hidden_size, name="critic_gru")(hidden[1], (embedding, dones))
        pi = distrax.Categorical(
            logits=nn.Dense(
                self.action_dim,
                kernel_init=orthogonal(0.01),
                bias_init=constant(0.0),
                name="action_net",
            )(actor_embedding)
        )
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="value_net")(critic_embedding)
        hidden = jnp.stack((actor_hidden, critic_hidden))
        value = jnp.squeeze(value, axis=-1)
        if not self.use_intrinsic_critic:
            return hidden, pi, value
        intrinsic_value = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="intrinsic_value_net",
        )(critic_embedding)
        return hidden, pi, value, jnp.squeeze(intrinsic_value, axis=-1)


class RNDNetwork(nn.Module):
    hidden_size: int = 128
    output_size: int = 128
    num_layers: int = 3
    is_image: bool = True
    cnn_features_dim: int = 256
    condition_on_prev_action: bool = False

    @nn.compact
    def __call__(self, observation) -> jax.Array:
        if self.is_image:
            x = DataEfficientCNN(features_dim=self.cnn_features_dim)(observation_array(observation))
        else:
            x = flatten_observation(observation, is_image=False)
        x = concat_action_features(
            x,
            observation,
            enabled=self.condition_on_prev_action,
        )
        for _ in range(self.num_layers):
            x = nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
            x = nn.relu(x)
        return nn.Dense(self.output_size, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)


def init_hstate(batch_size: int, hidden_size: int) -> jax.Array:
    return jnp.zeros((2, batch_size, hidden_size), dtype=jnp.float32)


def calculate_gae(
    traj_batch,
    last_val: jax.Array,
    last_done: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    def get_advantages(carry: tuple[jax.Array, jax.Array, jax.Array], transition):
        gae, next_value, next_done = carry
        delta = transition.reward + gamma * next_value * (1.0 - next_done) - transition.value
        gae = delta + gamma * gae_lambda * (1.0 - next_done) * gae
        return (gae, transition.value, transition.done), gae

    _, advantages = jax.lax.scan(
        get_advantages,
        (jnp.zeros_like(last_val), last_val, last_done),
        traj_batch,
        reverse=True,
        unroll=16,
    )
    return advantages, advantages + traj_batch.value


def calculate_intrinsic_gae(
    traj_batch,
    last_val: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    def get_advantages(carry: tuple[jax.Array, jax.Array], transition):
        gae, next_value = carry
        delta = transition.intrinsic_reward + gamma * next_value - transition.intrinsic_value
        gae = delta + gamma * gae_lambda * gae
        return (gae, transition.intrinsic_value), gae

    _, advantages = jax.lax.scan(
        get_advantages,
        (jnp.zeros_like(last_val), last_val),
        traj_batch,
        reverse=True,
        unroll=16,
    )
    return advantages, advantages + traj_batch.intrinsic_value


def ppo_losses(
    pi: distrax.Categorical,
    value: jax.Array,
    actions: jax.Array,
    old_log_prob: jax.Array,
    old_value: jax.Array,
    advantages: jax.Array,
    targets: jax.Array,
    clip_range: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    del old_value
    log_prob = pi.log_prob(actions)
    value_loss = jnp.square(targets - value).mean()
    normalized_advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    ratio = jnp.exp(log_prob - old_log_prob)
    policy_loss = -jnp.minimum(
        ratio * normalized_advantages,
        jnp.clip(ratio, 1.0 - clip_range, 1.0 + clip_range) * normalized_advantages,
    ).mean()
    entropy = pi.entropy().mean()
    log_ratio = log_prob - old_log_prob
    approx_kl = ((jnp.exp(log_ratio) - 1.0) - log_ratio).mean()
    clip_fraction = (jnp.abs(ratio - 1.0) > clip_range).astype(jnp.float32).mean()
    return value_loss, policy_loss, entropy, approx_kl, clip_fraction


def mean_or_none(values: np.ndarray) -> float | None:
    return None if values.size == 0 else float(values.mean())


def logged_update_numbers(num_updates: int, update_log_freq: int) -> np.ndarray:
    if num_updates <= 0:
        raise ValueError("total_timesteps must produce at least one training update.")
    if update_log_freq <= 0:
        raise ValueError("update_log_freq must be positive.")
    starts = np.arange(0, num_updates, update_log_freq, dtype=np.int32)
    return np.minimum(starts + update_log_freq - 1, num_updates - 1) + 1


def _take_logged_steps(metrics: Any, step_indices: jax.Array, num_steps: int) -> Any:
    def maybe_take(x):
        if getattr(x, "ndim", 0) == 0 or x.shape[0] != num_steps:
            return x
        return jnp.take(x, step_indices, axis=0)

    return jax.tree_util.tree_map(maybe_take, metrics)


def run_logged_update_scan(
    update_fn,
    runner_state: Any,
    *,
    num_updates: int,
    num_steps: int,
    update_log_freq: int,
    steps_log_freq: int,
) -> tuple[Any, Any]:
    if steps_log_freq <= 0:
        raise ValueError("steps_log_freq must be positive.")
    logged_updates = logged_update_numbers(num_updates, update_log_freq)
    logged_update_indices = jnp.asarray(logged_updates - 1, dtype=jnp.int32)
    window_starts = jnp.asarray(np.arange(0, num_updates, update_log_freq), dtype=jnp.int32)
    step_indices = jnp.asarray(np.arange(0, num_steps, steps_log_freq), dtype=jnp.int32)

    def advance_without_logging(carry, update_idx, logged_update_idx):
        def do_update(state):
            return update_fn(state, update_idx)[0]

        return jax.lax.cond(
            update_idx < logged_update_idx,
            do_update,
            lambda state: state,
            carry,
        )

    def logged_update(carry, update_window):
        window_start_idx, logged_update_idx = update_window

        if update_log_freq > 1:
            offsets = jnp.arange(update_log_freq - 1, dtype=jnp.int32)

            def skip_update(skip_carry, offset):
                update_idx = window_start_idx + offset
                return advance_without_logging(skip_carry, update_idx, logged_update_idx), None

            carry, _ = jax.lax.scan(skip_update, carry, offsets)

        carry, metrics = update_fn(carry, logged_update_idx)
        metrics = _take_logged_steps(metrics, step_indices, num_steps)
        return carry, metrics

    return jax.lax.scan(logged_update, runner_state, (window_starts, logged_update_indices))


RESULT_HPARAM_EXCLUDED_KEYS = {
    "debug",
    "num_seeds",
    "results_path",
    "progress_log_freq",
    "run_dir",
    "run_tag",
    "seed",
    "steps_log_freq",
    "study_name",
    "update_log_freq",
}


def serializable_args(args: Any) -> dict[str, Any]:
    values = vars(args) if hasattr(args, "__dict__") else dict(args)
    return {key: str(value) if isinstance(value, Path) else value for key, value in values.items()}


def run_hparams_from_args(args: Any, algorithm: str) -> dict[str, Any]:
    hparams = {
        key: value
        for key, value in serializable_args(args).items()
        if key not in RESULT_HPARAM_EXCLUDED_KEYS
        and (value is None or isinstance(value, (bool, int, float, str)))
    }
    hparams.setdefault("algorithm", algorithm)
    return dict(sorted(hparams.items()))


def results_payload_config(config: dict[str, Any], args: Any, algorithm: str) -> dict[str, Any]:
    payload = dict(config)
    payload.update(
        {
            "algorithm": algorithm,
            "env": "jaxenstein",
            "maze": config.get("MAZE"),
            "image_size": config.get("IMAGE_SIZE"),
            "num_envs": config.get("NUM_ENVS"),
            "num_steps": config.get("NUM_STEPS"),
            "total_timesteps": config.get("TOTAL_TIMESTEPS"),
            "num_updates": config.get("NUM_UPDATES"),
            "completed_timesteps": config.get("COMPLETED_TIMESTEPS"),
            "gamma": config.get("GAMMA"),
            "steps_log_freq": getattr(args, "steps_log_freq", 1),
            "update_log_freq": getattr(args, "update_log_freq", 1),
            "updates_log_freq": getattr(args, "update_log_freq", 1),
            "progress_log_freq": getattr(args, "progress_log_freq", 1),
        }
    )
    return payload


def numpyify(value: Any) -> Any:
    return jax.tree_util.tree_map(np.asarray, jax.device_get(value))


def flatten_logged_run_values(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 0:
        return values.reshape(1)
    if values.ndim == 1:
        return values
    return values.mean(axis=-1).reshape(-1)


def completed_episode_values(values: np.ndarray, done: np.ndarray) -> np.ndarray:
    return np.asarray(values)[np.asarray(done, dtype=bool)].astype(np.float64, copy=False)


def _mean_or_none_float(values: np.ndarray) -> float | None:
    return None if values.size == 0 else float(values.mean())


def _max_or_none_float(values: np.ndarray) -> float | None:
    return None if values.size == 0 else float(values.max())


def summarize_metric_run(metrics: dict[str, Any], run_idx: int, seed_idx: int, hparams: dict[str, Any]) -> dict[str, Any]:
    done = np.asarray(metrics["returned_episode"][run_idx], dtype=bool)
    returns = completed_episode_values(metrics["returned_episode_returns"][run_idx], done)
    discounted_returns = completed_episode_values(metrics["returned_discounted_episode_returns"][run_idx], done)
    logged_returns = flatten_logged_run_values(metrics["returned_episode_returns"][run_idx])
    logged_discounted_returns = flatten_logged_run_values(metrics["returned_discounted_episode_returns"][run_idx])
    return {
        "seed_idx": seed_idx,
        "hparams": dict(hparams),
        "num_completed_episodes": int(returns.size),
        "mean_return": _mean_or_none_float(returns),
        "mean_return_last_10": _mean_or_none_float(returns[-10:]),
        "max_return": _max_or_none_float(returns),
        "mean_discounted_return": _mean_or_none_float(discounted_returns),
        "mean_discounted_return_last_10": _mean_or_none_float(discounted_returns[-10:]),
        "max_discounted_return": _max_or_none_float(discounted_returns),
        "logged_mean_return": _mean_or_none_float(logged_returns[np.isfinite(logged_returns)]),
        "logged_mean_discounted_return": _mean_or_none_float(
            logged_discounted_returns[np.isfinite(logged_discounted_returns)]
        ),
    }


def build_results_payload(
    out: dict[str, Any],
    args: Any,
    config: dict[str, Any],
    *,
    algorithm: str,
    timing: dict[str, Any],
    output_dir: Path,
    device_info: dict[str, Any],
) -> dict[str, Any]:
    metrics = numpyify(out["metrics"])
    hparams = run_hparams_from_args(args, algorithm)
    num_runs = int(np.asarray(metrics["returned_episode"]).shape[0])
    return {
        "config": results_payload_config(config, args, algorithm),
        "swept_hparams": {},
        "metrics": metrics,
        "summary": {
            "num_runs": num_runs,
            "n_seeds": args.num_seeds,
            "runs": [
                summarize_metric_run(metrics, run_idx, run_idx, hparams)
                for run_idx in range(num_runs)
            ],
        },
        "timing": timing,
        "device": device_info,
        "output_dir": str(output_dir),
    }


def save_results_payload(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, payload, allow_pickle=True)
