#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from baselines.utils.results_layout import parse_results_object_uri


PROJECT_ROOT_DIR = Path(__file__).resolve().parents[2]


def _run_capture(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=PROJECT_ROOT_DIR, capture_output=True, text=True, check=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gcs-results-uri", default=os.environ.get("GCS_RESULTS_URI", "gs://jaxenstein-baselines/experiments"))
    parser.add_argument("--env-name", default=None)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    root = args.gcs_results_uri.rstrip("/")
    result = _run_capture(["gcloud", "storage", "ls", "--recursive", root])
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or result.stdout.strip())
    launches: dict[tuple[str | None, str, str], int] = {}
    for line in result.stdout.splitlines():
        parsed = parse_results_object_uri(root, line.strip())
        if parsed is None:
            continue
        if args.env_name and parsed.env_name != args.env_name:
            continue
        key = (parsed.env_name, parsed.experiment_name, parsed.launch_id)
        launches[key] = launches.get(key, 0) + 1
    rows = [
        {"env": env, "experiment": exp, "launch_id": launch, "objects": count}
        for (env, exp, launch), count in sorted(launches.items(), key=lambda item: item[0], reverse=True)[: args.limit]
    ]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for row in rows:
        print(f"{row['env'] or '-':24} {row['experiment']:32} {row['launch_id']:18} objects={row['objects']}")


if __name__ == "__main__":
    main()
