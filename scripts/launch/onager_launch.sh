#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
JOBNAMES_FILE="${ONAGER_JOBNAMES_FILE:-${PROJECT_ROOT}/.onager/prelaunch_jobnames.txt}"
ONAGER_CMD=(uv run onager)

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
unset JAX_PLATFORMS
unset TPU_ACCELERATOR_TYPE
unset TPU_WORKER_HOSTNAMES
unset TPU_PROCESS_BOUNDS
unset TPU_PROCESS_ADDRESSES
unset TPU_VISIBLE_CHIPS
unset TPU_CHIPS_PER_HOST_BOUNDS

if [[ ! -f "${JOBNAMES_FILE}" ]]; then
  echo "Prelaunch job-name file not found: ${JOBNAMES_FILE}" >&2
  exit 1
fi

if [[ ! -s "${JOBNAMES_FILE}" ]]; then
  echo "Prelaunch job-name file is empty: ${JOBNAMES_FILE}" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"

while IFS= read -r item || [[ -n "${item}" ]]; do
  if [[ -z "${item}" || "${item}" == \#* ]]; then
    continue
  fi

  echo "---------Launching ${item}---------"
  "${ONAGER_CMD[@]}" launch \
    --backend slurm \
    --jobname "${item}" \
    --mem 64 \
    --cpus 16 \
    --duration 2-23:59:00 \
    --venv .venv \
    --gpus 2 \
    --partition 3090-gcondo
done < "${JOBNAMES_FILE}"
