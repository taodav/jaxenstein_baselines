from __future__ import annotations

import argparse
from pathlib import Path

from baselines.utils.best_hyperparams import save_best_hyperparams
from baselines.utils.results_layout import iter_latest_artifact_dirs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("env_results_dir", type=Path)
    parser.add_argument("--output-name", type=str, default="best_hyperparams.npy")
    args = parser.parse_args()

    env_results_dir = args.env_results_dir.expanduser().resolve()
    artifact_dirs = iter_latest_artifact_dirs(env_results_dir)
    if not artifact_dirs:
        raise ValueError(f"No experiment artifact directories found in {env_results_dir}.")

    for artifact_dir in artifact_dirs:
        output_path, payload = save_best_hyperparams(artifact_dir, output_name=args.output_name)
        print(f"Saved best hyperparameters to {output_path}")
        print(f"  experiment: {artifact_dir.name}")
        print(f"  best undiscounted: {payload['best_undiscounted']['hparams']}")
        print(f"  best discounted: {payload['best_discounted']['hparams']}")


if __name__ == "__main__":
    main()
