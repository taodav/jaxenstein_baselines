from __future__ import annotations

import argparse
from pathlib import Path

from baselines.utils.best_hyperparams import save_best_hyperparams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("--output-name", type=str, default="best_hyperparams.npy")
    args = parser.parse_args()

    output_path, payload = save_best_hyperparams(args.artifact_dir, output_name=args.output_name)
    print(f"Saved best hyperparameters to {output_path}")
    print(f"  best undiscounted: {payload['best_undiscounted']['hparams']}")
    print(f"  best discounted: {payload['best_discounted']['hparams']}")


if __name__ == "__main__":
    main()
