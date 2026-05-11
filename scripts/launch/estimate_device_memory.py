#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex

from baselines.utils.job_commands import build_command_specs


def main() -> None:
    parser = argparse.ArgumentParser(description="List generated commands for a quick launch sanity check.")
    parser.add_argument("hyperparam_file", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    command_specs, experiment_name, _, _ = build_command_specs(args.hyperparam_file)
    payload = {
        "experiment_name": experiment_name,
        "hyperparam_file": str(args.hyperparam_file.expanduser().resolve()),
        "num_commands": len(command_specs),
        "commands": [shlex.join(spec.command_tokens) for spec in command_specs],
        "note": "This repo uses JSON smokeable launch commands; compile-time memory profiling is not implemented.",
    }
    text = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
