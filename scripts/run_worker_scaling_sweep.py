#!/usr/bin/env python3
"""Run alternating JAXENSTEIN/ViZDoom worker-scaling PPO experiments."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from PIL import Image, ImageDraw, ImageFont


DEFAULT_STUDY_NAME = "craftax_worker_scaling"
DEFAULT_N_ENVS = [1, 2, 4, 8, 16, 32, 64]
DEFAULT_JAX_RUN_DIR = Path("runs") / "jax_ppo_rnn_jaxenstein_1m"
DEFAULT_VIZDOOM_RUN_DIR = Path("runs") / "sb3_recurrent_ppo_vizdoom_1m"


@dataclass(frozen=True)
class ResultRow:
    benchmark: str
    n_envs: int
    num_updates: int
    expected_num_updates: int
    rollout_steps_per_update: int
    completed_timesteps: int
    compile_time_s: float
    training_time_s: float
    total_time_s: float
    steps_per_second: float
    results_path: Path


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--study-name", default=DEFAULT_STUDY_NAME)
    parser.add_argument("--n-envs", type=int, nargs="+", default=DEFAULT_N_ENVS)
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--plot-path", type=Path, default=None)
    parser.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Only collect existing results and regenerate summary/plot.",
    )
    parser.add_argument(
        "--plot-include-compile",
        action="store_true",
        help="Use total time, including compile time, for plotted steps/sec.",
    )
    parser.add_argument(
        "--benchmarks",
        choices=("jaxenstein", "vizdoom"),
        nargs="+",
        default=["jaxenstein", "vizdoom"],
        help="Benchmarks to run, alternated in the order shown here.",
    )

    parser.add_argument("--jax-run-dir", type=Path, default=DEFAULT_JAX_RUN_DIR)
    parser.add_argument("--jax-maze", default="my-way-home")
    parser.add_argument("--jax-num-seeds", type=int, default=1)

    parser.add_argument("--vizdoom-run-dir", type=Path, default=DEFAULT_VIZDOOM_RUN_DIR)
    parser.add_argument("--vizdoom-env", default="VizdoomMyWayHome-v1")
    parser.add_argument("--vizdoom-device", default="cuda")
    parser.add_argument("--vizdoom-verbose", type=int, default=1)

    parser.add_argument("--update-log-freq", type=int, default=1)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not args.study_name.strip():
        raise ValueError("--study-name must not be empty")
    if args.total_timesteps < 1:
        raise ValueError("--total-timesteps must be at least 1")
    if args.n_steps < 1:
        raise ValueError("--n-steps must be at least 1")
    if args.update_log_freq < 1:
        raise ValueError("--update-log-freq must be at least 1")
    if any(n_envs < 1 for n_envs in args.n_envs):
        raise ValueError("--n-envs values must be positive")
    if args.jax_num_seeds < 1:
        raise ValueError("--jax-num-seeds must be at least 1")


def benchmark_run_dir(args: argparse.Namespace, benchmark: str, n_envs: int) -> Path:
    base_dir = (
        args.jax_run_dir if benchmark == "jaxenstein" else args.vizdoom_run_dir
    ).expanduser()
    return base_dir / args.study_name / f"n_envs_{n_envs}"


def result_path(args: argparse.Namespace, benchmark: str, n_envs: int) -> Path:
    return benchmark_run_dir(args, benchmark, n_envs) / "results.json"


def build_command(args: argparse.Namespace, benchmark: str, n_envs: int) -> list[str]:
    if benchmark == "jaxenstein":
        return [
            args.python,
            "main.py",
            "--algorithm",
            "ppo",
            "--maze",
            args.jax_maze,
            "--total-timesteps",
            str(args.total_timesteps),
            "--n-envs",
            str(n_envs),
            "--n-steps",
            str(args.n_steps),
            "--num-seeds",
            str(args.jax_num_seeds),
            "--update-log-freq",
            str(args.update_log_freq),
            "--run-dir",
            str(args.jax_run_dir),
            "--study-name",
            args.study_name,
        ]

    if benchmark == "vizdoom":
        return [
            args.python,
            "-m",
            "scripts.train_sb3_recurrent_ppo_vizdoom",
            "--env",
            args.vizdoom_env,
            "--total-timesteps",
            str(args.total_timesteps),
            "--n-envs",
            str(n_envs),
            "--n-steps",
            str(args.n_steps),
            "--device",
            args.vizdoom_device,
            "--verbose",
            str(args.vizdoom_verbose),
            "--update-log-freq",
            str(args.update_log_freq),
            "--run-dir",
            str(args.vizdoom_run_dir),
            "--study-name",
            args.study_name,
        ]

    raise ValueError(f"unknown benchmark: {benchmark}")


def run_command(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {' '.join(cmd)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"$ {' '.join(cmd)}\n\n")
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
        return process.wait()


def write_failure(
    args: argparse.Namespace,
    benchmark: str,
    n_envs: int,
    cmd: list[str],
    returncode: int,
) -> None:
    failure_path = benchmark_run_dir(args, benchmark, n_envs) / "failure.json"
    failure_path.parent.mkdir(parents=True, exist_ok=True)
    failure_path.write_text(
        json.dumps(
            {
                "benchmark": benchmark,
                "n_envs": n_envs,
                "returncode": returncode,
                "command": cmd,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def run_sweep(args: argparse.Namespace) -> None:
    active = {benchmark: True for benchmark in args.benchmarks}
    for n_envs in args.n_envs:
        for benchmark in args.benchmarks:
            if not active[benchmark]:
                continue

            results_path = result_path(args, benchmark, n_envs)
            if results_path.exists() and not args.force:
                print(f"Skipping {benchmark} n_envs={n_envs}; found {results_path}")
                continue

            cmd = build_command(args, benchmark, n_envs)
            log_path = benchmark_run_dir(args, benchmark, n_envs) / "run.log"
            returncode = run_command(cmd, log_path)
            if returncode != 0:
                print(
                    f"{benchmark} n_envs={n_envs} failed with return code "
                    f"{returncode}; stopping that benchmark."
                )
                write_failure(args, benchmark, n_envs, cmd, returncode)
                active[benchmark] = False


def load_result_row(
    benchmark: str,
    path: Path,
    *,
    include_compile: bool,
) -> ResultRow | None:
    if not path.exists():
        return None

    data = json.loads(path.read_text(encoding="utf-8"))
    timing = data["timing"]
    n_envs = int(data["args"]["n_envs"])
    compile_time_s = float(timing.get("compile_time_s", 0.0))
    training_time_s = float(timing["training_time_s"])
    total_time_s = float(timing.get("total_time_s", compile_time_s + training_time_s))
    if benchmark == "jaxenstein":
        completed_timesteps = int(data["aggregate_completed_timesteps"])
    else:
        completed_timesteps = int(data["completed_timesteps"])
    rollout_steps_per_update = int(
        data.get("rollout_steps_per_update", data["args"].get("n_steps", 128))
    )
    expected_num_updates = int(
        data.get(
            "expected_num_updates",
            -(-int(data["args"]["total_timesteps"]) // (rollout_steps_per_update * n_envs)),
        )
    )
    num_updates = int(data.get("num_updates", expected_num_updates))

    denominator = total_time_s if include_compile else training_time_s
    steps_per_second = (
        float("inf") if denominator == 0.0 else completed_timesteps / denominator
    )
    return ResultRow(
        benchmark=benchmark,
        n_envs=n_envs,
        num_updates=num_updates,
        expected_num_updates=expected_num_updates,
        rollout_steps_per_update=rollout_steps_per_update,
        completed_timesteps=completed_timesteps,
        compile_time_s=compile_time_s,
        training_time_s=training_time_s,
        total_time_s=total_time_s,
        steps_per_second=steps_per_second,
        results_path=path,
    )


def collect_results(
    args: argparse.Namespace,
    *,
    include_compile: bool,
) -> list[ResultRow]:
    rows: list[ResultRow] = []
    for benchmark in args.benchmarks:
        for n_envs in args.n_envs:
            row = load_result_row(
                benchmark,
                result_path(args, benchmark, n_envs),
                include_compile=include_compile,
            )
            if row is not None:
                rows.append(row)
    return sorted(rows, key=lambda row: (row.benchmark, row.n_envs))


def write_summary(rows: list[ResultRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "benchmark",
                "n_envs",
                "num_updates",
                "expected_num_updates",
                "rollout_steps_per_update",
                "completed_timesteps",
                "compile_time_s",
                "training_time_s",
                "total_time_s",
                "steps_per_second",
                "results_path",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "benchmark": row.benchmark,
                    "n_envs": row.n_envs,
                    "num_updates": row.num_updates,
                    "expected_num_updates": row.expected_num_updates,
                    "rollout_steps_per_update": row.rollout_steps_per_update,
                    "completed_timesteps": row.completed_timesteps,
                    "compile_time_s": f"{row.compile_time_s:.6f}",
                    "training_time_s": f"{row.training_time_s:.6f}",
                    "total_time_s": f"{row.total_time_s:.6f}",
                    "steps_per_second": f"{row.steps_per_second:.6f}",
                    "results_path": str(row.results_path),
                }
            )


def default_plot_path(args: argparse.Namespace) -> Path:
    return Path("runs") / f"{args.study_name}_worker_scaling.png"


def default_summary_path(args: argparse.Namespace) -> Path:
    return Path("runs") / f"{args.study_name}_worker_scaling.csv"


def draw_plot(rows: list[ResultRow], path: Path, *, include_compile: bool) -> None:
    if not rows:
        print("No completed results found; skipping plot.")
        return

    width, height = 1100, 700
    left, right, top, bottom = 95, 200, 80, 95
    plot_w = width - left - right
    plot_h = height - top - bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    x_values = sorted({row.n_envs for row in rows})
    y_max = max(row.steps_per_second for row in rows)
    y_max = max(y_max * 1.08, 1.0)

    def x_coord(n_envs: int) -> float:
        if len(x_values) == 1:
            return left + plot_w / 2
        idx = x_values.index(n_envs)
        return left + idx * plot_w / (len(x_values) - 1)

    def y_coord(value: float) -> float:
        return top + plot_h - value * plot_h / y_max

    axis_color = (40, 40, 40)
    grid_color = (225, 225, 225)
    draw.line((left, top, left, top + plot_h), fill=axis_color, width=2)
    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill=axis_color, width=2)

    for tick in range(6):
        value = y_max * tick / 5
        y = y_coord(value)
        draw.line((left, y, left + plot_w, y), fill=grid_color, width=1)
        label = f"{value:,.0f}"
        draw.text((left - 10 - text_width(draw, label, font), y - 6), label, fill=axis_color, font=font)

    for n_envs in x_values:
        x = x_coord(n_envs)
        draw.line((x, top + plot_h, x, top + plot_h + 6), fill=axis_color, width=2)
        label = str(n_envs)
        draw.text((x - text_width(draw, label, font) / 2, top + plot_h + 12), label, fill=axis_color, font=font)

    colors = {
        "jaxenstein": (43, 105, 190),
        "vizdoom": (219, 112, 35),
    }
    names = {
        "jaxenstein": "JAXENSTEIN",
        "vizdoom": "ViZDoom",
    }
    for benchmark in ("jaxenstein", "vizdoom"):
        benchmark_rows = sorted(
            [row for row in rows if row.benchmark == benchmark],
            key=lambda row: row.n_envs,
        )
        if not benchmark_rows:
            continue
        points = [
            (x_coord(row.n_envs), y_coord(row.steps_per_second))
            for row in benchmark_rows
        ]
        color = colors[benchmark]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        for point in points:
            x, y = point
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline=color)

    title = "Worker Scaling PPO Throughput"
    subtitle = (
        "Environment steps/sec including compile time"
        if include_compile
        else "Environment steps/sec during training; compile time logged separately"
    )
    draw.text((left, 25), title, fill=axis_color, font=font)
    draw.text((left, 47), subtitle, fill=(90, 90, 90), font=font)
    x_label = "Environment workers"
    draw.text(
        (left + plot_w / 2 - text_width(draw, x_label, font) / 2, height - 45),
        x_label,
        fill=axis_color,
        font=font,
    )
    y_label = "Environment steps used per second"
    draw.text((18, top - 35), y_label, fill=axis_color, font=font)

    legend_x = left + plot_w + 35
    legend_y = top + 10
    for idx, benchmark in enumerate(("jaxenstein", "vizdoom")):
        y = legend_y + idx * 28
        color = colors[benchmark]
        draw.line((legend_x, y + 7, legend_x + 28, y + 7), fill=color, width=3)
        draw.ellipse((legend_x + 10, y + 2, legend_x + 20, y + 12), fill=color)
        draw.text((legend_x + 40, y), names[benchmark], fill=axis_color, font=font)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    print(f"Saved plot to {path}")


def text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    left, _, right, _ = draw.textbbox((0, 0), text, font=font)
    return right - left


def main() -> None:
    args = make_parser().parse_args()
    validate_args(args)
    if not args.plot_only:
        run_sweep(args)
    rows = collect_results(args, include_compile=args.plot_include_compile)
    summary_path = args.summary_path or default_summary_path(args)
    write_summary(rows, summary_path)
    print(f"Saved summary to {summary_path}")
    draw_plot(rows, args.plot_path or default_plot_path(args), include_compile=args.plot_include_compile)


if __name__ == "__main__":
    main()
