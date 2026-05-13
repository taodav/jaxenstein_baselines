from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from baselines.utils.best_hyperparams_plotting import (
    ALGORITHM_ORDER,
    ERROR_BANDS,
    METRIC_KEYS,
    SELECTION_KEYS,
    build_series_entry,
    plot_series_entries,
)
from baselines.utils.results_layout import iter_latest_artifact_dirs


def _default_output_path(env_results_dir: Path, selection: str, metric_name: str) -> Path:
    del selection, metric_name
    return env_results_dir / f"{env_results_dir.name}_results.pdf"


def _series_sort_key(entry: dict[str, object]) -> tuple[int, str]:
    algorithm_key = entry.get("algorithm_key")
    if isinstance(algorithm_key, str) and algorithm_key in ALGORITHM_ORDER:
        return (ALGORITHM_ORDER.index(algorithm_key), str(entry["label"]))
    return (len(ALGORITHM_ORDER), str(entry["label"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("env_results_dir", type=Path)
    parser.add_argument(
        "--selection",
        choices=sorted(SELECTION_KEYS),
        default="discounted",
        help="Which saved winner to plot.",
    )
    parser.add_argument(
        "--metric",
        choices=sorted(METRIC_KEYS),
        default=None,
        help="Which return metric to plot. Default: match --selection.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--individual-runs", action="store_true")
    parser.add_argument(
        "--no-legend",
        action="store_true",
        help="Do not draw the algorithm legend.",
    )
    parser.add_argument("--fig-width", type=float, default=6.0)
    parser.add_argument("--fig-height", type=float, default=4.2)
    parser.add_argument(
        "--error-band",
        choices=sorted(ERROR_BANDS),
        default="ci95",
        help="Cross-seed uncertainty band to draw around each series.",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=1,
        help="Trailing moving-average window in logged points. Use 1 to disable smoothing.",
    )
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    env_results_dir = args.env_results_dir.expanduser().resolve()
    metric_name = args.metric or args.selection
    if args.smoothing_window < 1:
        raise ValueError("--smoothing-window must be at least 1.")
    if args.fig_width <= 0.0 or args.fig_height <= 0.0:
        raise ValueError("--fig-width and --fig-height must be positive.")

    artifact_dirs = iter_latest_artifact_dirs(env_results_dir)
    if not artifact_dirs:
        raise ValueError(f"No experiment artifact directories found in {env_results_dir}.")

    best_hyperparam_paths = []
    missing_paths = []
    for artifact_dir in artifact_dirs:
        payload_path = artifact_dir / "best_hyperparams.npy"
        if payload_path.is_file():
            best_hyperparam_paths.append(payload_path)
        else:
            missing_paths.append(payload_path)
    if missing_paths:
        missing_display = ", ".join(str(path) for path in missing_paths)
        raise ValueError(
            "Missing best_hyperparams.npy for latest launch artifact directories: "
            f"{missing_display}"
        )

    series_entries = [
        build_series_entry(
            path,
            selection=args.selection,
            metric_name=metric_name,
        )
        for path in best_hyperparam_paths
    ]
    series_entries.sort(key=_series_sort_key)

    fig, _ = plot_series_entries(
        series_entries,
        metric_name=metric_name,
        title=args.title,
        individual_runs=args.individual_runs,
        smoothing_window=args.smoothing_window,
        error_band=args.error_band,
        font_scale=1.2,
        figsize=(args.fig_width, args.fig_height),
        show_legend=not args.no_legend,
        despine=True,
    )
    output_path = args.output.expanduser().resolve() if args.output is not None else _default_output_path(
        env_results_dir,
        args.selection,
        metric_name,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    print(f"Saved figure to {output_path}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
