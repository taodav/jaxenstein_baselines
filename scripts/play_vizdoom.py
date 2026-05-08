#!/usr/bin/env python
"""Play a ViZDoom scenario with keyboard/mouse controls."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image


DEFAULT_RECORD_PATH = "vizdoom_run.gif"
DEFAULT_BINDINGS = {
    "w": "+forward",
    "s": "+back",
    "a": "+left",
    "d": "+right",
    "q": "+moveleft",
    "e": "+moveright",
    "uparrow": "+forward",
    "downarrow": "+back",
    "leftarrow": "+left",
    "rightarrow": "+right",
    "space": "+use",
    "ctrl": "+attack",
    "shift": "+speed",
    "tab": "togglemap",
    "mouse1": "+attack",
}


def scenario_choices() -> list[str]:
    from vizdoom import scenarios_path

    return sorted(path.stem for path in Path(scenarios_path).glob("*.cfg"))


def resolve_scenario_config(scenario: str) -> Path:
    from vizdoom import scenarios_path

    scenario_path = Path(scenario).expanduser()
    if scenario_path.exists():
        return scenario_path

    scenario_name = scenario.replace("-", "_")
    if not scenario_name.endswith(".cfg"):
        scenario_name = f"{scenario_name}.cfg"

    packaged_path = Path(scenarios_path) / scenario_name
    if packaged_path.exists():
        return packaged_path

    choices = ", ".join(scenario_choices())
    raise FileNotFoundError(
        f"Could not find scenario config {scenario!r}. "
        f"Use a path or one of: {choices}"
    )


def screen_resolution(value: str):
    import vizdoom as vzd

    name = value.upper()
    if not name.startswith("RES_"):
        name = f"RES_{name}"
    try:
        return getattr(vzd.ScreenResolution, name)
    except AttributeError as exc:
        valid = ", ".join(vzd.ScreenResolution.__members__)
        raise argparse.ArgumentTypeError(
            f"unknown screen resolution {value!r}; valid values include {valid}"
        ) from exc


def doom_config_path() -> str:
    path = Path(
        os.environ.get(
            "VIZDOOM_CONFIG_PATH",
            Path(tempfile.gettempdir()) / "jaxenstein_baselines" / "vizdoom.ini",
        )
    ).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def ensure_default_bindings(path: str) -> None:
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    binding_lines = [f"{key}={command}" for key, command in DEFAULT_BINDINGS.items()]

    if not config_path.exists():
        config_path.write_text(
            "[Doom.Bindings]\n" + "\n".join(binding_lines) + "\n",
            encoding="utf-8",
        )
        return

    lines = config_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    try:
        section_start = lines.index("[Doom.Bindings]")
    except ValueError:
        lines.extend(["", "[Doom.Bindings]", *binding_lines])
        config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    section_end = section_start + 1
    while section_end < len(lines) and not lines[section_end].startswith("["):
        section_end += 1

    default_keys = {key.lower() for key in DEFAULT_BINDINGS}
    kept_existing = []
    for line in lines[section_start + 1 : section_end]:
        key = line.split("=", 1)[0].strip().lower()
        if key not in default_keys:
            kept_existing.append(line)

    updated = [
        *lines[: section_start + 1],
        *binding_lines,
        *kept_existing,
        *lines[section_end:],
    ]
    config_path.write_text("\n".join(updated) + "\n", encoding="utf-8")


def game_mode(value: str):
    import vizdoom as vzd

    modes = {
        "player": vzd.Mode.PLAYER,
        "spectator": vzd.Mode.SPECTATOR,
        "async-player": vzd.Mode.ASYNC_PLAYER,
        "async-spectator": vzd.Mode.ASYNC_SPECTATOR,
    }
    try:
        return modes[value]
    except KeyError as exc:
        choices = ", ".join(modes)
        raise argparse.ArgumentTypeError(
            f"unknown mode {value!r}; choose one of: {choices}"
        ) from exc


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch a ViZDoom scenario for keyboard/mouse play."
    )
    parser.add_argument(
        "scenario",
        nargs="?",
        default="my_way_home",
        help="Packaged scenario name, .cfg file name, or path to a .cfg file.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List packaged scenarios and exit.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to play.",
    )
    parser.add_argument(
        "--resolution",
        type=screen_resolution,
        default=screen_resolution("640X480"),
        help="ViZDoom screen resolution, for example 640X480 or RES_800X600.",
    )
    parser.add_argument(
        "--skill",
        type=int,
        choices=range(1, 6),
        metavar="{1,2,3,4,5}",
        default=None,
        help="Override Doom skill level.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Override episode timeout in game tics.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Set ViZDoom's RNG seed.",
    )
    parser.add_argument(
        "--no-sound",
        action="store_true",
        help="Disable ViZDoom sound.",
    )
    parser.add_argument(
        "--ticrate",
        type=int,
        default=None,
        help="Override game ticrate.",
    )
    parser.add_argument(
        "--mode",
        type=game_mode,
        default=game_mode("spectator"),
        help=(
            "ViZDoom mode. Use spectator for keyboard/mouse play. "
            "Choices: player, spectator, async-player, async-spectator."
        ),
    )
    parser.add_argument(
        "--no-default-bindings",
        action="store_true",
        help="Do not write the script's WASD/arrow bindings to the temp ViZDoom config.",
    )
    parser.add_argument(
        "--record",
        nargs="?",
        const=DEFAULT_RECORD_PATH,
        default=None,
        metavar="PATH",
        help=f"Save the run as a GIF. Defaults to {DEFAULT_RECORD_PATH}.",
    )
    parser.add_argument(
        "--record-fps",
        type=float,
        default=20.0,
        help="Target GIF frame rate.",
    )
    return parser


class GifRecorder:
    def __init__(self, path: str | None, fps: float):
        self.path = None if path is None else Path(path).expanduser()
        self.frame_interval_s = 1.0 / fps
        self.frames: list[np.ndarray] = []
        self.next_capture_s = 0.0

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def capture(self, game: Any, *, force: bool = False) -> None:
        if self.path is None:
            return

        now = time.perf_counter()
        if not force and now < self.next_capture_s:
            return

        state = game.get_state()
        if state is None:
            return

        self.frames.append(screen_buffer_to_rgb(state.screen_buffer))
        self.next_capture_s = now + self.frame_interval_s

    def save(self) -> None:
        if self.path is None or not self.frames:
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        duration_ms = max(1, round(self.frame_interval_s * 1000))
        images = [Image.fromarray(frame) for frame in self.frames]
        images[0].save(
            self.path,
            save_all=True,
            append_images=images[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
        )
        print(f"Saved recording to {self.path}")


def screen_buffer_to_rgb(screen_buffer: np.ndarray) -> np.ndarray:
    frame = np.asarray(screen_buffer)
    if frame.ndim == 2:
        return np.repeat(frame[:, :, None], 3, axis=2).astype(np.uint8, copy=False)

    if frame.ndim != 3:
        raise ValueError(f"expected 2D or 3D screen buffer, got shape {frame.shape}")

    if frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
        frame = np.moveaxis(frame, 0, -1)

    if frame.shape[-1] == 1:
        frame = np.repeat(frame, 3, axis=2)
    elif frame.shape[-1] == 4:
        frame = frame[:, :, :3]
    elif frame.shape[-1] != 3:
        raise ValueError(f"expected RGB-like screen buffer, got shape {frame.shape}")

    return frame.astype(np.uint8, copy=True)


def wait_for_episode(game: Any, mode: Any, recorder: GifRecorder) -> None:
    import vizdoom as vzd

    recorder.capture(game, force=True)
    if mode in (vzd.Mode.ASYNC_PLAYER, vzd.Mode.ASYNC_SPECTATOR):
        while not game.is_episode_finished():
            recorder.capture(game)
            time.sleep(0.01)
        return

    seconds_per_tic = 1.0 / max(game.get_ticrate(), 1)
    while not game.is_episode_finished():
        game.advance_action()
        recorder.capture(game)
        time.sleep(seconds_per_tic)


def main() -> None:
    import vizdoom as vzd

    args = make_parser().parse_args()
    if args.list:
        print("\n".join(scenario_choices()))
        return
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1")
    if args.record_fps <= 0:
        raise ValueError("--record-fps must be positive")

    config_path = resolve_scenario_config(args.scenario)
    engine_config_path = doom_config_path()
    if not args.no_default_bindings:
        ensure_default_bindings(engine_config_path)

    game = vzd.DoomGame()
    game.load_config(str(config_path))
    game.set_window_visible(True)
    game.set_mode(args.mode)
    game.set_doom_config_path(engine_config_path)
    game.set_screen_resolution(args.resolution)
    game.set_sound_enabled(not args.no_sound)

    if args.skill is not None:
        game.set_doom_skill(args.skill)
    if args.timeout is not None:
        if args.timeout < 1:
            raise ValueError("--timeout must be at least 1")
        game.set_episode_timeout(args.timeout)
    if args.seed is not None:
        game.set_seed(args.seed)
    if args.ticrate is not None:
        if args.ticrate < 1:
            raise ValueError("--ticrate must be at least 1")
        game.set_ticrate(args.ticrate)

    print(f"Launching {config_path}")
    print(
        "Controls: W/S or arrows move, A/D or arrows turn, Q/E strafe, "
        "Space use, Ctrl/Mouse1 attack, Shift run, Tab map."
    )
    print("Click the ViZDoom window first so it has keyboard focus.")
    print("Note: player and async-player modes are for Python-supplied actions.")

    recorder = GifRecorder(args.record, args.record_fps)
    try:
        game.init()
        for episode in range(args.episodes):
            if episode:
                game.new_episode()

            started = time.perf_counter()
            wait_for_episode(game, args.mode, recorder)

            elapsed = time.perf_counter() - started
            print(
                "Episode "
                f"{episode + 1}/{args.episodes}: "
                f"reward={game.get_total_reward():.3f}, "
                f"tics={game.get_episode_time()}, "
                f"time={elapsed:.3f}s"
            )
        recorder.save()
    finally:
        game.close()


if __name__ == "__main__":
    main()
