"""Convert a hyperparameter file into explicit Onager prelaunch commands."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
from typing import Iterable

from baselines.utils.file_system import PROJECT_ROOT_DIR
from baselines.utils.job_commands import build_command_specs
from scripts.hparam_paths import resolve_hparam_paths


DEFAULT_JOBNAMES_FILE = PROJECT_ROOT_DIR / ".onager" / "prelaunch_jobnames.txt"


def resolve_onager_binary() -> str:
    local_onager = PROJECT_ROOT_DIR / ".venv" / "bin" / "onager"
    return str(local_onager) if local_onager.exists() else "onager"


def resolve_jobnames_file(jobnames_file: str | Path | None) -> Path:
    if jobnames_file is not None:
        return Path(jobnames_file).expanduser()
    env_jobnames_file = os.environ.get("ONAGER_JOBNAMES_FILE")
    if env_jobnames_file:
        return Path(env_jobnames_file).expanduser()
    return DEFAULT_JOBNAMES_FILE


def build_jobname(experiment_name: str, run_index: int, num_runs: int) -> str:
    return experiment_name if num_runs == 1 else f"{experiment_name}_{run_index}"


def build_run_tag(jobname: str, prelaunch_id: str) -> str:
    return f"{jobname}_{prelaunch_id}"


def new_prelaunch_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def set_value_flag(command_tokens: list[str], flag: str, value: str) -> list[str]:
    stripped_tokens: list[str] = []
    skip_next = False
    for token in command_tokens:
        if skip_next:
            skip_next = False
            continue
        if token == flag:
            skip_next = True
            continue
        stripped_tokens.append(token)
    return [*stripped_tokens, flag, value]


def write_jobnames_file(jobnames: Iterable[str], jobnames_file: Path, append: bool = False) -> None:
    jobnames = list(jobnames)
    jobnames_file.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with jobnames_file.open(mode, encoding="utf-8") as file:
        for jobname in jobnames:
            file.write(f"{jobname}\n")
    print(f"Wrote {len(jobnames)} prelaunch job name(s) to {jobnames_file}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("hyperparam_file", type=str)
    parser.add_argument("--jobnames-file", type=Path, default=None)
    parser.add_argument("--append-jobnames-file", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobnames: list[str] = []
    prelaunch_id = new_prelaunch_id()
    for hparam_path in resolve_hparam_paths(args.hyperparam_file):
        command_specs, experiment_name, _, _ = build_command_specs(hparam_path)
        for run_index, spec in enumerate(command_specs, start=1):
            jobname = build_jobname(experiment_name, run_index, len(command_specs))
            command_tokens = set_value_flag(
                spec.command_tokens,
                "--run-tag",
                build_run_tag(jobname, prelaunch_id),
            )
            prelaunch_args = [
                resolve_onager_binary(),
                "prelaunch",
                "+jobname",
                jobname,
                "+command",
                shlex.join(command_tokens),
            ]
            print(f"Launching prelaunch script: {shlex.join(prelaunch_args)}")
            if not args.dry_run:
                subprocess.run(prelaunch_args, cwd=PROJECT_ROOT_DIR, check=True)
            jobnames.append(jobname)

    write_jobnames_file(
        jobnames,
        resolve_jobnames_file(args.jobnames_file),
        append=args.append_jobnames_file,
    )


if __name__ == "__main__":
    main()
