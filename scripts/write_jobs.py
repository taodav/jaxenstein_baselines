"""Convert hyperparameter modules into one-command-per-line run files."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex

from baselines.utils.file_system import PROJECT_ROOT_DIR
from baselines.utils.job_commands import build_command_specs
from scripts.hparam_paths import resolve_hparam_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("hyperparam_file", type=str)
    args = parser.parse_args()

    runs_dir = PROJECT_ROOT_DIR / "scripts" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for hparam_path in resolve_hparam_paths(args.hyperparam_file):
        command_specs, experiment_name, _, hparams = build_command_specs(hparam_path)
        runs_fname = hparams.get("file_name", f"runs_{experiment_name}.txt")
        runs_path = runs_dir / runs_fname
        with runs_path.open("w", encoding="utf-8") as file:
            for spec in command_specs:
                file.write(f"{shlex.join(spec.command_tokens)}\n")
        print(f"Wrote {len(command_specs)} run(s) to {runs_path}")


if __name__ == "__main__":
    main()
