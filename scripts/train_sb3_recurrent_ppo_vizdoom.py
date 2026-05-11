#!/usr/bin/env python3
"""Train SB3 RecurrentPPO with GRUs on a ViZDoom Gymnasium environment."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

DEFAULT_ENV_ID = "VizdoomMyWayHome-v1"
DEFAULT_RUN_DIR = Path("runs") / "sb3_recurrent_ppo_vizdoom"
DEFAULT_IMAGE_SIZE = 64


@dataclass(frozen=True)
class TrainingResult:
    saved_path: Path
    results_path: Path
    requested_timesteps: int
    completed_timesteps: int
    num_updates: int
    expected_num_updates: int
    compile_time_s: float
    training_time_s: float

    @property
    def training_time(self) -> str:
        return format_duration(self.training_time_s)


def sb3_zip_path(path: Path) -> Path:
    if path.suffix == ".zip":
        return path
    return Path(f"{path}.zip")


def format_duration(seconds: float) -> str:
    whole_seconds = int(seconds)
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds_part:02d}"
    return f"{minutes:d}:{seconds_part:02d}"


def save_results(
    *,
    path: Path,
    args: argparse.Namespace,
    output_dir: Path,
    completed_timesteps: int,
    num_updates: int,
    expected_num_updates: int,
    compile_time_s: float,
    training_time_s: float,
    logs: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    args_dict = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    data = {
        "args": args_dict,
        "env": args.env,
        "study_name": args.study_name,
        "output_dir": str(output_dir),
        "device": {
            "requested": args.device,
            "actual": str(model.device),
        },
        "num_updates": num_updates,
        "expected_num_updates": expected_num_updates,
        "rollout_steps_per_update": args.n_steps,
        "envs_per_update": args.n_envs,
        "completed_timesteps": completed_timesteps,
        "timing": {
            "compile_time_s": compile_time_s,
            "compile_time": format_duration(compile_time_s),
            "training_time_s": training_time_s,
            "training_time": format_duration(training_time_s),
            "total_time_s": compile_time_s + training_time_s,
            "total_time": format_duration(compile_time_s + training_time_s),
            "steps_per_second": (
                completed_timesteps / training_time_s
                if training_time_s
                else float("inf")
            ),
            "steps_per_second_excluding_compile": (
                completed_timesteps / training_time_s
                if training_time_s
                else float("inf")
            ),
            "steps_per_second_including_compile": (
                completed_timesteps / (compile_time_s + training_time_s)
                if compile_time_s + training_time_s
                else float("inf")
            ),
        },
        "rnn_type": "gru",
        "policy": "CnnGruPolicy",
        "cnn": "data-efficient",
        "image_normalization": "sb3_normalize_images_div_255",
        "frame_stacking": False,
        "logs": logs,
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def json_float(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if np.isnan(value) else value


def screen_only_observation(env: Any) -> Any:
    import gymnasium as gym
    from gymnasium import spaces

    if not isinstance(env.observation_space, spaces.Dict):
        return env

    if "screen" not in env.observation_space.spaces:
        keys = ", ".join(env.observation_space.spaces)
        raise ValueError(
            "ViZDoom observation key 'screen' was not found. "
            f"Available keys: {keys}"
        )

    class ScreenOnlyObservation(gym.ObservationWrapper):
        def __init__(self, wrapped_env: gym.Env):
            super().__init__(wrapped_env)
            self.observation_space = wrapped_env.observation_space.spaces["screen"]

        def observation(self, observation: dict[str, Any]) -> Any:
            return observation["screen"]

    return ScreenOnlyObservation(env)


def resize_image_observation(env: Any, image_size: int) -> Any:
    import numpy as np
    import gymnasium as gym
    from gymnasium import spaces
    from PIL import Image

    if image_size == 0:
        return env
    if not isinstance(env.observation_space, spaces.Box):
        raise TypeError(
            "--image-size can only be used with a Box image observation space, "
            f"got {env.observation_space}"
        )

    observation_shape = env.observation_space.shape
    if observation_shape is None or len(observation_shape) not in (2, 3):
        raise ValueError(
            "--image-size expects 2D or channel-last 3D image observations, "
            f"got shape {observation_shape}"
        )

    resized_shape = (
        (image_size, image_size)
        if len(observation_shape) == 2
        else (image_size, image_size, observation_shape[2])
    )

    class ResizeImageObservation(gym.ObservationWrapper):
        def __init__(self, wrapped_env: gym.Env):
            super().__init__(wrapped_env)
            self.observation_space = spaces.Box(
                low=0,
                high=255,
                shape=resized_shape,
                dtype=wrapped_env.observation_space.dtype,
            )

        def observation(self, observation: Any) -> np.ndarray:
            frame = np.asarray(observation)
            if frame.ndim == 3 and frame.shape[-1] == 1:
                image = Image.fromarray(frame[..., 0])
                resized = image.resize(
                    (image_size, image_size),
                    Image.Resampling.BILINEAR,
                )
                return np.asarray(resized, dtype=self.observation_space.dtype)[
                    ..., None
                ]

            image = Image.fromarray(frame)
            resized = image.resize(
                (image_size, image_size),
                Image.Resampling.BILINEAR,
            )
            resized_frame = np.asarray(resized, dtype=self.observation_space.dtype)
            if len(resized_shape) == 3 and resized_frame.ndim == 2:
                resized_frame = resized_frame[..., None]
            return resized_frame

    return ResizeImageObservation(env)


def make_single_env(
    env_id: str,
    *,
    image_size: int,
    seed: int | None,
) -> Any:
    try:
        from scripts.random_policy_vizdoom import make_vizdoom_env
    except ImportError:
        from random_policy_vizdoom import make_vizdoom_env

    env = make_vizdoom_env(env_id, render=False)
    env = screen_only_observation(env)
    env = resize_image_observation(env, image_size)

    if seed is not None:
        env.action_space.seed(seed)
        if hasattr(env.observation_space, "seed"):
            env.observation_space.seed(seed)

    return env


def make_vector_env(
    env_id: str,
    *,
    n_envs: int,
    image_size: int,
    seed: int | None,
    monitor_dir: Path,
) -> Any:
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    monitor_dir.mkdir(parents=True, exist_ok=True)

    def make_env(rank: int):
        def _init() -> Any:
            env_seed = None if seed is None else seed + rank
            env = make_single_env(
                env_id,
                image_size=image_size,
                seed=env_seed,
            )
            return Monitor(env, filename=str(monitor_dir / f"env_{rank}"))

        return _init

    vec_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    vec_env = vec_env_cls([make_env(rank) for rank in range(n_envs)])
    if seed is not None:
        vec_env.seed(seed)
    return vec_env


def make_logging_recurrent_ppo(base_cls: type[Any]) -> type[Any]:
    class LoggingRecurrentPPO(base_cls):
        def __init__(
            self,
            *args: Any,
            update_log_freq: int = 1,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.update_log_freq = update_log_freq
            self.rollout_update_count = 0
            self.saved_update_logs = []

        def train(self) -> None:
            super().train()
            self.rollout_update_count += 1
            if self.rollout_update_count % self.update_log_freq != 0:
                return
            self.save_update_log()

        def save_update_log(self) -> None:
            ep_info_buffer = self.ep_info_buffer or []
            ep_returns = [ep_info["r"] for ep_info in ep_info_buffer]
            ep_lengths = [ep_info["l"] for ep_info in ep_info_buffer]
            ep_rew_mean = np.mean(ep_returns) if ep_returns else np.nan
            ep_len_mean = np.mean(ep_lengths) if ep_lengths else np.nan
            values = self.logger.name_to_value
            self.saved_update_logs.append(
                {
                    "update": self.rollout_update_count,
                    "timesteps": self.num_timesteps,
                    "episodes": len(ep_returns),
                    "ep_rew_mean": json_float(ep_rew_mean),
                    "ep_len_mean": json_float(ep_len_mean),
                    "loss": json_float(values.get("train/loss")),
                    "policy_loss": json_float(values.get("train/policy_gradient_loss")),
                    "value_loss": json_float(values.get("train/value_loss")),
                    "entropy_loss": json_float(values.get("train/entropy_loss")),
                    "approx_kl": json_float(values.get("train/approx_kl")),
                    "clip_fraction": json_float(values.get("train/clip_fraction")),
                }
            )

    return LoggingRecurrentPPO


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--env", default=DEFAULT_ENV_ID)
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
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
    parser.add_argument("--save-path", type=Path, default=None)
    parser.add_argument("--results-path", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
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
    return parser


def resolve_run_dir(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir.expanduser()
    if args.study_name is None:
        return run_dir

    study_name = args.study_name.strip()
    if not study_name:
        raise ValueError("--study-name must not be empty")
    return run_dir / study_name / f"n_envs_{args.n_envs}"


def train(args: argparse.Namespace) -> TrainingResult:
    from sb3_contrib import RecurrentPPO

    from baselines.sb3_gru import CnnGruPolicy, DataEfficientCNN

    LoggingRecurrentPPO = make_logging_recurrent_ppo(RecurrentPPO)
    expected_num_updates = int(
        np.ceil(args.total_timesteps / (args.n_steps * args.n_envs))
    )

    run_dir = resolve_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_env = make_vector_env(
        args.env,
        n_envs=args.n_envs,
        image_size=args.image_size,
        seed=args.seed,
        monitor_dir=run_dir / "monitor",
    )

    policy_kwargs = {
        "features_extractor_class": DataEfficientCNN,
        "features_extractor_kwargs": {"features_dim": args.cnn_features_dim},
        "gru_hidden_size": args.gru_hidden_size,
        "net_arch": [],
        "normalize_images": True,
    }

    try:
        model = LoggingRecurrentPPO(
            CnnGruPolicy,
            train_env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
            policy_kwargs=policy_kwargs,
            seed=args.seed,
            verbose=args.verbose,
            device=args.device,
            update_log_freq=args.update_log_freq,
        )
        train_started = time.perf_counter()
        model.learn(
            total_timesteps=args.total_timesteps,
            log_interval=None,
        )
        training_time_s = time.perf_counter() - train_started
        if (
            model.rollout_update_count > 0
            and (
                not model.saved_update_logs
                or model.saved_update_logs[-1]["update"] != model.rollout_update_count
            )
        ):
            model.save_update_log()

        save_path = args.save_path
        if save_path is None:
            save_path = run_dir / "final_model"
        save_path = save_path.expanduser()
        save_path.parent.mkdir(parents=True, exist_ok=True)

        results_path = args.results_path
        if results_path is None:
            results_path = run_dir / "results.json"
        results_path = results_path.expanduser()
        save_results(
            path=results_path,
            args=args,
            output_dir=run_dir,
            completed_timesteps=model.num_timesteps,
            num_updates=model.rollout_update_count,
            expected_num_updates=expected_num_updates,
            compile_time_s=0.0,
            training_time_s=training_time_s,
            logs=model.saved_update_logs,
        )

        model.save(str(save_path))
        return TrainingResult(
            saved_path=sb3_zip_path(save_path),
            results_path=results_path,
            requested_timesteps=args.total_timesteps,
            completed_timesteps=model.num_timesteps,
            num_updates=model.rollout_update_count,
            expected_num_updates=expected_num_updates,
            compile_time_s=0.0,
            training_time_s=training_time_s,
        )
    finally:
        train_env.close()


def main() -> None:
    args = make_parser().parse_args()
    result = train(args)
    print(f"compile_time_s: {result.compile_time_s:.6f}")
    print(f"training_time_s: {result.training_time_s:.6f}")
    print(f"training_time: {result.training_time}")
    print(f"num_updates: {result.num_updates}")
    print(f"Saved results to {result.results_path}")
    print(f"Saved final model to {result.saved_path}")


if __name__ == "__main__":
    main()
