#!/usr/bin/env python
"""Run repeated random-policy step benchmarks and write one CSV."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time


DEFAULT_OUTPUT = Path("runs/env_step_benchmarks.csv")
DEFAULT_NATIVE_OUTPUT = Path("runs/env_step_benchmarks_native_vizdoom_miniworld.csv")
DEFAULT_STEPS = 100_000
DEFAULT_RUNS = 5
DEFAULT_IMAGE_SIZE = 64
MINIWORLD_NATIVE_OBS_WIDTH = 80
MINIWORLD_NATIVE_OBS_HEIGHT = 60


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    target: str
    module: str
    extra_args: tuple[str, ...]
    image_setting: str


def benchmark_specs(
    image_size: int,
    *,
    resize_vizdoom_miniworld: bool,
) -> tuple[BenchmarkSpec, ...]:
    image_size_arg = str(image_size)
    if resize_vizdoom_miniworld:
        miniworld_obs_width = image_size
        miniworld_obs_height = image_size
        vizdoom_image_size = image_size
        miniworld_image_setting = f"{image_size}x{image_size}"
        vizdoom_image_setting = f"{image_size}x{image_size}"
    else:
        miniworld_obs_width = MINIWORLD_NATIVE_OBS_WIDTH
        miniworld_obs_height = MINIWORLD_NATIVE_OBS_HEIGHT
        vizdoom_image_size = 0
        miniworld_image_setting = (
            f"{MINIWORLD_NATIVE_OBS_WIDTH}x{MINIWORLD_NATIVE_OBS_HEIGHT}"
        )
        vizdoom_image_setting = "native"

    return (
        BenchmarkSpec(
            name="miniworld",
            target="MiniWorld-Hallway-v0",
            module="scripts.random_policy_miniworld",
            extra_args=(
                "--env",
                "MiniWorld-Hallway-v0",
                "--obs-width",
                str(miniworld_obs_width),
                "--obs-height",
                str(miniworld_obs_height),
            ),
            image_setting=miniworld_image_setting,
        ),
        BenchmarkSpec(
            name="jaxenstein",
            target="my-way-home",
            module="scripts.random_policy_jaxenstein",
            extra_args=(
                "--maze",
                "my-way-home",
                "--img-h",
                image_size_arg,
                "--img-w",
                image_size_arg,
            ),
            image_setting=f"{image_size}x{image_size}",
        ),
        BenchmarkSpec(
            name="vizdoom",
            target="VizdoomMyWayHome-v1",
            module="scripts.random_policy_vizdoom",
            extra_args=(
                "--env",
                "VizdoomMyWayHome-v1",
                "--image-size",
                str(vizdoom_image_size),
            ),
            image_setting=vizdoom_image_setting,
        ),
    )


def fieldnames() -> list[str]:
    return [
        "started_at",
        "finished_at",
        "run_index",
        "benchmark",
        "target",
        "module",
        "seed",
        "steps_requested",
        "image_size",
        "returncode",
        "process_wall_s",
        "steps",
        "episodes_finished",
        "total_reward",
        "observation_checksum",
        "elapsed_s",
        "steps_per_second",
        "saved_gif",
        "command",
        "stdout_extra",
        "stderr",
    ]


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_key_value_output(stdout: str) -> tuple[dict[str, str], str]:
    parsed: dict[str, str] = {}
    extra_lines = []
    for line in stdout.splitlines():
        if ":" not in line:
            if line:
                extra_lines.append(line)
            continue

        key, value = line.split(":", 1)
        key = key.strip()
        if not key or " " in key:
            extra_lines.append(line)
            continue
        parsed[key] = value.strip()
    return parsed, " | ".join(extra_lines)


def command_for_spec(
    spec: BenchmarkSpec,
    *,
    python_executable: str,
    steps: int,
    seed: int,
) -> list[str]:
    return [
        python_executable,
        "-m",
        spec.module,
        "--steps",
        str(steps),
        "--seed",
        str(seed),
        *spec.extra_args,
    ]


def run_one(
    spec: BenchmarkSpec,
    *,
    run_index: int,
    seed: int,
    steps: int,
    python_executable: str,
) -> dict[str, str | int | float]:
    cmd = command_for_spec(
        spec,
        python_executable=python_executable,
        steps=steps,
        seed=seed,
    )
    started_at = iso_now()
    started = time.perf_counter()
    result = subprocess.run(
        cmd,
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=False,
    )
    process_wall_s = time.perf_counter() - started
    finished_at = iso_now()

    parsed, stdout_extra = parse_key_value_output(result.stdout)
    return {
        "started_at": started_at,
        "finished_at": finished_at,
        "run_index": run_index,
        "benchmark": spec.name,
        "target": spec.target,
        "module": spec.module,
        "seed": seed,
        "steps_requested": steps,
        "image_size": spec.image_setting,
        "returncode": result.returncode,
        "process_wall_s": f"{process_wall_s:.6f}",
        "steps": parsed.get("steps", ""),
        "episodes_finished": parsed.get("episodes_finished", ""),
        "total_reward": parsed.get("total_reward", ""),
        "observation_checksum": parsed.get("observation_checksum", ""),
        "elapsed_s": parsed.get("elapsed_s", ""),
        "steps_per_second": parsed.get("steps_per_second", ""),
        "saved_gif": parsed.get("saved_gif", ""),
        "command": " ".join(cmd),
        "stdout_extra": stdout_extra,
        "stderr": result.stderr.strip(),
    }


def write_rows(output_path: Path, rows: list[dict[str, str | int | float]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames())
        writer.writeheader()
        writer.writerows(rows)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument(
        "--no-resize-vizdoom-miniworld",
        action="store_true",
        help=(
            "Do not force ViZDoom and MiniWorld to --image-size/obs-size. "
            "ViZDoom uses native screen observations and MiniWorld uses its "
            "native 80x60 observations. JAXENSTEIN still uses --image-size."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "CSV output path. Defaults to runs/env_step_benchmarks.csv, or "
            "runs/env_step_benchmarks_native_vizdoom_miniworld.csv with "
            "--no-resize-vizdoom-miniworld."
        ),
    )
    parser.add_argument(
        "--only",
        action="append",
        choices=("miniworld", "jaxenstein", "vizdoom"),
        help="Run only the selected benchmark. Can be passed multiple times.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used for child benchmark processes.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue running remaining benchmarks after a child command fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands that would be run without executing them.",
    )
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be at least 1")
    if args.runs < 1:
        raise ValueError("--runs must be at least 1")
    if args.image_size < 1:
        raise ValueError("--image-size must be at least 1")

    specs = benchmark_specs(
        args.image_size,
        resize_vizdoom_miniworld=not args.no_resize_vizdoom_miniworld,
    )
    output_path = (
        args.output
        if args.output is not None
        else (
            DEFAULT_NATIVE_OUTPUT
            if args.no_resize_vizdoom_miniworld
            else DEFAULT_OUTPUT
        )
    )
    if args.only:
        wanted = set(args.only)
        specs = tuple(spec for spec in specs if spec.name in wanted)

    rows: list[dict[str, str | int | float]] = []
    for run_index in range(args.runs):
        seed = args.seed_base + run_index
        for spec in specs:
            cmd = command_for_spec(
                spec,
                python_executable=args.python,
                steps=args.steps,
                seed=seed,
            )
            print(
                f"[{run_index + 1}/{args.runs}] {spec.name}: "
                + " ".join(cmd),
                flush=True,
            )
            if args.dry_run:
                continue

            row = run_one(
                spec,
                run_index=run_index,
                seed=seed,
                steps=args.steps,
                python_executable=args.python,
            )
            rows.append(row)
            write_rows(output_path, rows)

            if int(row["returncode"]) != 0 and not args.continue_on_error:
                raise RuntimeError(
                    f"{spec.name} benchmark failed with return code "
                    f"{row['returncode']}. Partial CSV written to {output_path}"
                )

    if not args.dry_run:
        print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
