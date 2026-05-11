from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from baselines.utils.best_hyperparams_plotting import (
    ERROR_BANDS,
    METRIC_KEYS,
    SELECTION_KEYS,
    build_series_entry,
    plot_series_entries,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("best_hyperparams", type=Path, nargs="+")
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--selection", choices=sorted(SELECTION_KEYS), default="undiscounted")
    parser.add_argument("--metric", choices=sorted(METRIC_KEYS), default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--individual-runs", action="store_true")
    parser.add_argument(
        "--error-band",
        choices=sorted(ERROR_BANDS),
        default="ci95",
        help="Cross-seed uncertainty band to draw around each series.",
    )
    parser.add_argument("--smoothing-window", type=int, default=1)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    metric_name = args.metric or args.selection
    entries = [
        build_series_entry(path.expanduser().resolve(), selection=args.selection, metric_name=metric_name)
        for path in args.best_hyperparams
    ]
    if args.labels is not None:
        if len(args.labels) != len(entries):
            raise ValueError("--labels must match the number of best_hyperparams files.")
        for entry, label in zip(entries, args.labels, strict=True):
            entry["label"] = label

    fig, _ = plot_series_entries(
        entries,
        metric_name=metric_name,
        title=args.title,
        individual_runs=args.individual_runs,
        smoothing_window=args.smoothing_window,
        error_band=args.error_band,
    )
    if args.output is not None:
        output_path = args.output.expanduser().resolve()
    else:
        output_path = Path("best_hyperparams_comparison.pdf").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    print(f"Saved figure to {output_path}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
