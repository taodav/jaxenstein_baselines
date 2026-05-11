#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/launch/pull_gcp_results.sh [--env-name <maze>] [experiment_id] [launch_id] [-- extra gcloud storage rsync args...]
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

GCS_RESULTS_URI="${GCS_RESULTS_URI:-gs://jaxenstein-baselines/experiments}"
LOCAL_RESULTS_ROOT="${LOCAL_RESULTS_ROOT:-${PROJECT_ROOT}/results/gcp}"

env_name=""
experiment_id=""
launch_id=""
extra_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-name)
      env_name="$2"
      shift 2
      ;;
    --env-name=*)
      env_name="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      extra_args=("$@")
      break
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -z "${experiment_id}" ]]; then
        experiment_id="$1"
      elif [[ -z "${launch_id}" ]]; then
        launch_id="$1"
      else
        echo "Too many positional arguments." >&2
        exit 1
      fi
      shift
      ;;
  esac
done

src_uri="${GCS_RESULTS_URI%/}"
dst_dir="${LOCAL_RESULTS_ROOT%/}"
if [[ -n "${env_name}" ]]; then
  src_uri="${src_uri}/${env_name}"
  dst_dir="${dst_dir}/${env_name}"
fi
if [[ -n "${experiment_id}" ]]; then
  src_uri="${src_uri}/${experiment_id}"
  dst_dir="${dst_dir}/${experiment_id}"
fi
if [[ -n "${launch_id}" ]]; then
  if [[ -z "${experiment_id}" ]]; then
    echo "launch_id requires experiment_id." >&2
    exit 1
  fi
  src_uri="${src_uri}/${launch_id}"
  dst_dir="${dst_dir}/${launch_id}"
fi

mkdir -p "${dst_dir}"
cmd=(gcloud storage rsync --recursive "${src_uri}" "${dst_dir}" "${extra_args[@]}")
printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'
"${cmd[@]}"
