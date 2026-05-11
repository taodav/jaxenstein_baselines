#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/launch/launch_gcp_experiment.sh [--accelerator-type <type>] [--max-run-duration <duration>] <hyperparam-config.py|hyperparam-dir> [extra args...]
EOF
}

collect_hyperparam_files() {
  local hyperparam_dir="$1"
  find "${hyperparam_dir}" -maxdepth 1 -type f -name '*.py' ! -name 'base.py' ! -name '_*.py' | sort
}

ACCELERATOR_TYPE="v5litepod-4"
MAX_RUN_DURATION="6h"
PRE_INPUT_EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --accelerator-type)
      ACCELERATOR_TYPE="$2"
      shift 2
      ;;
    --accelerator-type=*)
      ACCELERATOR_TYPE="${1#*=}"
      shift
      ;;
    --max-run-duration)
      MAX_RUN_DURATION="$2"
      shift 2
      ;;
    --max-run-duration=*)
      MAX_RUN_DURATION="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --dry-run|--delete-on-complete|--report-device-memory|--save-device-memory-profile|--multi-host)
      PRE_INPUT_EXTRA_ARGS+=("$1")
      shift
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
HYPERPARAM_INPUT="$1"
shift
EXTRA_ARGS=("${PRE_INPUT_EXTRA_ARGS[@]}" "$@")

if [[ -d "${HYPERPARAM_INPUT}" ]]; then
  while IFS= read -r hyperparam_file; do
    echo "=== Launching ${hyperparam_file} ==="
    bash "${BASH_SOURCE[0]}" \
      --accelerator-type "${ACCELERATOR_TYPE}" \
      --max-run-duration "${MAX_RUN_DURATION}" \
      "${hyperparam_file}" \
      "${EXTRA_ARGS[@]}"
  done < <(collect_hyperparam_files "${HYPERPARAM_INPUT}")
  exit 0
fi

if [[ ! -f "${HYPERPARAM_INPUT}" ]]; then
  echo "Hyperparameter path not found: ${HYPERPARAM_INPUT}" >&2
  exit 1
fi

HYPERPARAM_PATH="$(cd "$(dirname "${HYPERPARAM_INPUT}")" && pwd)/$(basename "${HYPERPARAM_INPUT}")"
HYPERPARAM_STEM="$(basename "${HYPERPARAM_PATH}" .py)"
TPU_NAME="$(printf '%s' "${HYPERPARAM_STEM}" | tr '[:upper:]_' '[:lower:]-' | sed -E 's/[^a-z0-9-]+/-/g; s/-+/-/g; s/^-+//; s/-+$//')"
if [[ ! "${TPU_NAME}" =~ ^[a-z] ]]; then
  TPU_NAME="jax-${TPU_NAME}"
fi
TPU_NAME="${TPU_NAME:0:63}"

IMAGE_URI="${IMAGE_URI:-us-west4-docker.pkg.dev/tpu-builders/jaxenstein-baselines/jaxenstein-baselines:tpu}"
ZONE="${ZONE:-us-west4-a}"
PROJECT_ID="${PROJECT_ID:-tpu-builders}"
GCS_RESULTS_URI="${GCS_RESULTS_URI:-gs://jaxenstein-baselines/experiments}"
RUNTIME_VERSION="${RUNTIME_VERSION:-tpu-vm-v4-base}"

CMD=(
  "${PYTHON_CMD:-${PROJECT_ROOT}/.venv/bin/python}" "${SCRIPT_DIR}/gcp_tpu_experiment.py"
  "${HYPERPARAM_PATH}"
  --image-uri "${IMAGE_URI}"
  --tpu-name "${TPU_NAME}"
  --zone "${ZONE}"
  --accelerator-type "${ACCELERATOR_TYPE}"
  --runtime-version "${RUNTIME_VERSION}"
  --project "${PROJECT_ID}"
  --gcs-results-uri "${GCS_RESULTS_URI}"
  --max-run-duration "${MAX_RUN_DURATION}"
  "${EXTRA_ARGS[@]}"
)

printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'
"${CMD[@]}"
