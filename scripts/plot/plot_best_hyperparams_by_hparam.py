from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from baselines.utils.best_hyperparams_plotting import load_best_payload
from baselines.utils.results_layout import latest_artifact_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--hparam", required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    results_dir = args.results_dir.expanduser().resolve()
    artifact_dir = latest_artifact_dir(results_dir) or results_dir
    payload_path = artifact_dir / "best_hyperparams.npy"
    if not payload_path.is_file():
        raise ValueError(f"Missing {payload_path}. Run scripts/best_hyperparams.py first.")
    payload = load_best_payload(payload_path)

    groups: dict[object, list[float]] = defaultdict(list)
    for run in payload.get("runs", []):
        hparams = run.get("hparams", {})
        if args.hparam not in hparams:
            continue
        score = run.get("score")
        if score is not None and np.isfinite(score):
            groups[hparams[args.hparam]].append(float(score))
    if not groups:
        raise ValueError(f"No runs with finite scores and hparam {args.hparam!r}.")

    labels = [str(key) for key in sorted(groups, key=lambda value: str(value))]
    means = [float(np.mean(groups[key])) for key in sorted(groups, key=lambda value: str(value))]

    fig, ax = plt.subplots(figsize=(8.5, 5.25), constrained_layout=True)
    ax.bar(labels, means, color="#4C78A8")
    ax.set_xlabel(args.hparam)
    ax.set_ylabel("Best mean episode return")
    if args.title:
        ax.set_title(args.title)
    ax.grid(True, axis="y", alpha=0.25)

    output_path = args.output.expanduser().resolve() if args.output else artifact_dir / f"plot_best_by_{args.hparam}.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    print(f"Saved figure to {output_path}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
