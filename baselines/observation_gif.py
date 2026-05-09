"""Utilities for saving environment observations as GIFs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image


DEFAULT_GIF_FPS = 20.0
DEFAULT_IMAGE_SIZE = 64


def validate_gif_fps(fps: float) -> None:
    if fps <= 0:
        raise ValueError("--gif-fps must be positive")


def observation_to_rgb(observation: Any) -> np.ndarray:
    """Convert a single image observation to uint8 RGB for GIF encoding."""
    frame = _image_array_from_observation(observation)

    if frame.ndim == 2:
        frame = frame[:, :, None]
    elif frame.ndim != 3:
        raise ValueError(f"expected 2D or 3D image observation, got {frame.shape}")

    if frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
        frame = np.moveaxis(frame, 0, -1)

    if frame.shape[-1] == 1:
        frame = np.repeat(frame, 3, axis=2)
    elif frame.shape[-1] == 4:
        frame = frame[:, :, :3]
    elif frame.shape[-1] != 3:
        raise ValueError(f"expected RGB-like image observation, got {frame.shape}")

    return _as_uint8(frame)


def save_observation_gif(
    path: str | Path,
    observations: Iterable[Any],
    *,
    fps: float,
) -> Path | None:
    validate_gif_fps(fps)
    frames = [observation_to_rgb(observation) for observation in observations]
    if not frames:
        return None

    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, round(1000.0 / fps))
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return output_path


class ObservationGifRecorder:
    def __init__(self, path: str | Path | None, *, fps: float):
        self.path = None if path is None else Path(path).expanduser()
        self.fps = fps
        self.frames: list[np.ndarray] = []
        if self.path is not None:
            validate_gif_fps(fps)

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def capture(self, observation: Any) -> None:
        if self.path is None:
            return
        self.frames.append(observation_to_rgb(observation))

    def save(self) -> Path | None:
        if self.path is None:
            return None
        return save_observation_gif(self.path, self.frames, fps=self.fps)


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
    import gymnasium as gym
    from gymnasium import spaces

    if image_size == 0:
        return env
    if image_size < 0:
        raise ValueError("--image-size must be non-negative")
    if not isinstance(env.observation_space, spaces.Box):
        raise TypeError(
            "--image-size can only be used with a Box image observation space, "
            f"got {env.observation_space}"
        )

    observation_shape = env.observation_space.shape
    if observation_shape is None or len(observation_shape) not in (2, 3):
        raise ValueError(
            "--image-size expects 2D or 3D image observations, "
            f"got shape {observation_shape}"
        )

    channel_first = (
        len(observation_shape) == 3
        and observation_shape[0] in (1, 3, 4)
        and observation_shape[-1] not in (1, 3, 4)
    )
    if len(observation_shape) == 2:
        resized_shape = (image_size, image_size)
    elif channel_first:
        resized_shape = (observation_shape[0], image_size, image_size)
    else:
        resized_shape = (image_size, image_size, observation_shape[-1])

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
            if channel_first:
                frame = np.moveaxis(frame, 0, -1)

            single_channel = frame.ndim == 3 and frame.shape[-1] == 1
            image_frame = frame[..., 0] if single_channel else frame
            image = Image.fromarray(_as_uint8(image_frame))
            resized = image.resize(
                (image_size, image_size),
                Image.Resampling.BILINEAR,
            )
            resized_frame = np.asarray(
                resized,
                dtype=self.observation_space.dtype,
            )
            if single_channel:
                resized_frame = resized_frame[..., None]
            if channel_first:
                resized_frame = np.moveaxis(resized_frame, -1, 0)
            return resized_frame

    return ResizeImageObservation(env)


def _image_array_from_observation(observation: Any) -> np.ndarray:
    if isinstance(observation, dict):
        for key in ("screen", "image", "rgb", "observation"):
            if key in observation:
                return np.asarray(observation[key])

        image_items = [
            value
            for value in observation.values()
            if np.asarray(value).ndim in (2, 3)
        ]
        if len(image_items) == 1:
            return np.asarray(image_items[0])

        keys = ", ".join(observation)
        raise ValueError(f"could not find a single image observation in keys: {keys}")

    return np.asarray(observation)


def _as_uint8(frame: np.ndarray) -> np.ndarray:
    if frame.dtype == np.uint8:
        return np.ascontiguousarray(frame)

    if frame.dtype == np.bool_:
        return np.ascontiguousarray(frame.astype(np.uint8) * 255)

    if np.issubdtype(frame.dtype, np.floating):
        frame = np.nan_to_num(frame, nan=0.0, posinf=255.0, neginf=0.0)
        min_value = float(np.min(frame)) if frame.size else 0.0
        max_value = float(np.max(frame)) if frame.size else 0.0
        if 0.0 <= min_value and max_value <= 1.0:
            frame = frame * 255.0

    return np.ascontiguousarray(np.clip(frame, 0, 255).astype(np.uint8))
