#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess
import tempfile

from baselines.utils.file_system import PROJECT_ROOT_DIR
from baselines.utils.job_commands import build_command_specs


def _run(cmd: list[str], dry_run: bool) -> None:
    print("$", shlex.join(cmd))
    if not dry_run:
        subprocess.run(cmd, cwd=PROJECT_ROOT_DIR, check=True)


def _gcloud_base(project: str | None) -> list[str]:
    return ["gcloud", "--project", project] if project else ["gcloud"]


def _tpu_name_from_path(path: Path) -> str:
    name = path.stem.lower().replace("_", "-")
    return name[:63].strip("-") or "jaxenstein-job"


def _startup_script(
    *,
    image_uri: str,
    commands: list[str],
    gcs_artifact_uri: str,
) -> str:
    command_block = "set -euo pipefail\n" + "\n".join(
        f"echo '+ {command}'\n{command}" for command in commands
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /workspace
cd /workspace
echo 'Starting jaxenstein_baselines experiment'
docker run --rm --network=host -v /tmp/jaxenstein-results:/workspace/results {shlex.quote(image_uri)} bash -lc {shlex.quote(command_block)}
gcloud storage rsync --recursive /tmp/jaxenstein-results {shlex.quote(gcs_artifact_uri)}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("hyperparam_file", type=Path)
    parser.add_argument("--image-uri", required=True)
    parser.add_argument("--tpu-name", default=None)
    parser.add_argument("--zone", default="us-west4-a")
    parser.add_argument("--accelerator-type", default="v5litepod-4")
    parser.add_argument("--runtime-version", default="tpu-vm-v4-base")
    parser.add_argument("--project", default=None)
    parser.add_argument("--gcs-results-uri", default="gs://jaxenstein-baselines/experiments")
    parser.add_argument("--launch-mode", choices=["startup-script"], default="startup-script")
    parser.add_argument("--provisioning-mode", default="direct")
    parser.add_argument("--max-run-duration", default="6h")
    parser.add_argument("--create-policy", default="always")
    parser.add_argument("--delete-on-complete", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--startup-log-sync-interval-seconds", default="60")
    parser.add_argument("--report-device-memory", action="store_true")
    parser.add_argument("--save-device-memory-profile", action="store_true")
    parser.add_argument("--multi-host", action="store_true")
    args = parser.parse_args()

    command_specs, experiment_name, _, _ = build_command_specs(args.hyperparam_file)
    launch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    maze = str(command_specs[0].run_args.get("maze", "jaxenstein"))
    gcs_launch_uri = f"{args.gcs_results_uri.rstrip('/')}/{maze}/{experiment_name}/{launch_id}"
    gcs_artifact_uri = f"{gcs_launch_uri}/{experiment_name}"
    commands = [shlex.join(spec.command_tokens) for spec in command_specs]
    tpu_name = args.tpu_name or _tpu_name_from_path(args.hyperparam_file)

    startup_script = _startup_script(
        image_uri=args.image_uri,
        commands=commands,
        gcs_artifact_uri=gcs_artifact_uri,
    )
    print(startup_script)

    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8") as file:
        file.write(startup_script)
        startup_path = file.name

    create_cmd = [
        *_gcloud_base(args.project),
        "compute",
        "tpus",
        "tpu-vm",
        "create",
        tpu_name,
        f"--zone={args.zone}",
        f"--accelerator-type={args.accelerator_type}",
        f"--version={args.runtime_version}",
        f"--metadata-from-file=startup-script={startup_path}",
    ]
    _run(create_cmd, args.dry_run)


if __name__ == "__main__":
    main()
