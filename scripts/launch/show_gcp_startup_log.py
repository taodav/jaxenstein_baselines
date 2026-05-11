#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess


PROJECT_ROOT_DIR = Path(__file__).resolve().parents[2]
STARTUP_LOG_RE = re.compile(r"startup-[^/]+\.log$")


def _run_capture(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=PROJECT_ROOT_DIR, capture_output=True, text=True, check=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_id")
    parser.add_argument("launch_id")
    parser.add_argument("--env-name", default=None)
    parser.add_argument("--gcs-results-uri", default=os.environ.get("GCS_RESULTS_URI", "gs://jaxenstein-baselines/experiments"))
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()

    prefix = args.gcs_results_uri.rstrip("/")
    if args.env_name:
        prefix += f"/{args.env_name}"
    prefix += f"/{args.experiment_id}/{args.launch_id}"
    result = _run_capture(["gcloud", "storage", "ls", "--recursive", prefix])
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or result.stdout.strip())
    logs = [line.strip() for line in result.stdout.splitlines() if STARTUP_LOG_RE.search(line)]
    if args.list_only:
        print("\n".join(logs))
        return
    for uri in logs:
        print("=" * 80)
        print(uri)
        print("=" * 80)
        cat = _run_capture(["gcloud", "storage", "cat", uri])
        print(cat.stdout, end="")


if __name__ == "__main__":
    main()
