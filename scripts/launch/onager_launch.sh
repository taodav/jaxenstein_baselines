#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
JOBNAMES_FILE="${ONAGER_JOBNAMES_FILE:-${PROJECT_ROOT}/.onager/prelaunch_jobnames.txt}"
if [[ -n "${ONAGER_BIN:-}" ]]; then
  ONAGER_CMD=("${ONAGER_BIN}")
else
  ONAGER_CMD=(uv run onager)
fi

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

if [[ ! -s "${JOBNAMES_FILE}" ]]; then
  echo "Prelaunch job-name file missing or empty: ${JOBNAMES_FILE}" >&2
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
    --mem "${ONAGER_MEM:-64}" \
    --cpus "${ONAGER_CPUS:-16}" \
    --duration "${ONAGER_DURATION:-2-23:59:00}" \
    --venv .venv \
    --gpus "${ONAGER_GPUS:-1}" \
    --partition "${ONAGER_PARTITION:-3090-gcondo}"
done < "${JOBNAMES_FILE}"
