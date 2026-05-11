#!/usr/bin/env python
"""Plot environment step benchmark CSV results to a PDF."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import importlib
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile


DEFAULT_INPUT = Path("runs/env_step_benchmarks.csv")
DEFAULT_METRIC = "steps_per_second"
BENCHMARK_ORDER = ("miniworld", "vizdoom", "jaxenstein")
METRIC_LABELS = {
    "steps_per_second": r"Environment steps / second",
    "process_steps_per_second": r"Environment steps / second, including process overhead",
    "elapsed_s": r"Rollout elapsed seconds",
    "process_wall_s": r"Process wall seconds",
}
FALLBACK_FRAMEWORK_COLORS = {
    "miniworld": "#4C78A8",
    "vizdoom": "#F58518",
    "jaxenstein": "#54A24B",
}
LATEX_BENCHMARK_LABELS = {
    "miniworld": r"\textsc{MiniWorld}",
    "vizdoom": r"\textsc{ViZDoom}",
    "jaxenstein": r"\textsc{JAXENSTEIN}",
}
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class DataPoint:
    benchmark: str
    run_index: int
    value: float


def setup_matplotlib() -> None:
    cache_dir = Path(tempfile.gettempdir()) / "jaxenstein_baselines" / "matplotlib"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    if shutil.which("latex") is None:
        raise RuntimeError(
            "Matplotlib LaTeX rendering requires a 'latex' executable on PATH."
        )


def configure_matplotlib_text() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.size": 16,
            "axes.titlesize": 20,
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def framework_colors() -> dict[str, str]:
    for module_name in ("jes.utils.plot", "baselines.utils.plot"):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue

        colors = getattr(module, "FRAMEWORK_COLORS", None)
        if isinstance(colors, dict):
            return {**FALLBACK_FRAMEWORK_COLORS, **colors}

    return FALLBACK_FRAMEWORK_COLORS


def output_path_for(input_path: Path, metric: str) -> Path:
    return input_path.with_name(f"{input_path.stem}_{metric}.pdf")


def parse_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        raise ValueError(f"missing {key}")
    return float(value)


def row_metric(row: dict[str, str], metric: str) -> float:
    if metric == "process_steps_per_second":
        steps = parse_float(row, "steps")
        process_wall_s = parse_float(row, "process_wall_s")
        if process_wall_s <= 0:
            raise ValueError("process_wall_s must be positive")
        return steps / process_wall_s

    return parse_float(row, metric)


def load_points(input_path: Path, metric: str) -> list[DataPoint]:
    points: list[DataPoint] = []
    skipped = 0
    with input_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("returncode") not in ("", "0", None):
                skipped += 1
                continue

            try:
                value = row_metric(row, metric)
            except (KeyError, ValueError):
                skipped += 1
                continue

            if not math.isfinite(value):
                skipped += 1
                continue

            points.append(
                DataPoint(
                    benchmark=row["benchmark"],
                    run_index=int(row.get("run_index", len(points))),
                    value=value,
                )
            )

    if skipped:
        print(f"Skipped {skipped} rows with missing, invalid, or failed results.")
    if not points:
        raise ValueError(f"no valid rows found in {input_path}")
    return points


def grouped_values(points: list[DataPoint]) -> dict[str, list[float]]:
    groups: dict[str, list[float]] = {}
    for point in points:
        groups.setdefault(point.benchmark, []).append(point.value)
    return groups


def ordered_benchmarks(groups: dict[str, list[float]]) -> list[str]:
    ordered = [name for name in BENCHMARK_ORDER if name in groups]
    ordered.extend(sorted(name for name in groups if name not in BENCHMARK_ORDER))
    return ordered


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)


def latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def latex_label(name: str) -> str:
    return LATEX_BENCHMARK_LABELS.get(name, latex_escape(name.title()))


def plot_pdf(
    points: list[DataPoint],
    *,
    input_path: Path,
    output_path: Path,
    metric: str,
    title: str | None,
) -> None:
    setup_matplotlib()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    configure_matplotlib_text()

    groups = grouped_values(points)
    names = ordered_benchmarks(groups)
    means = [mean(groups[name]) for name in names]
    stds = [std(groups[name]) for name in names]
    color_map = framework_colors()

    fig, ax = plt.subplots(figsize=(8.5, 5.25), constrained_layout=True)
    xs = list(range(len(names)))
    ax.bar(
        xs,
        means,
        yerr=stds,
        capsize=6,
        color=[color_map.get(name, "#777777") for name in names],
        edgecolor="#222222",
        linewidth=0.8,
    )

    ax.set_xticks(xs)
    ax.set_xticklabels([latex_label(name) for name in names])
    ax.set_ylabel(METRIC_LABELS[metric])
    if title:
        ax.set_title(latex_escape(title))
    ax.grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.65)
    ax.set_axisbelow(True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf")
    plt.close(fig)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--metric",
        choices=tuple(METRIC_LABELS),
        default=DEFAULT_METRIC,
        help="CSV metric to plot.",
    )
    parser.add_argument("--title", default=None)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    input_path = args.input.expanduser()
    output_path = (
        output_path_for(input_path, args.metric)
        if args.output is None
        else args.output.expanduser()
    )

    points = load_points(input_path, args.metric)
    plot_pdf(
        points,
        input_path=input_path,
        output_path=output_path,
        metric=args.metric,
        title=args.title,
    )
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
