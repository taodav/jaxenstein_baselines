#!/usr/bin/env bash

set -euo pipefail

IMAGE_URI="${IMAGE_URI:-us-west4-docker.pkg.dev/tpu-builders/jaxenstein-baselines/jaxenstein-baselines:tpu}"

docker buildx build \
  --platform=linux/amd64 \
  -f Dockerfile.tpu \
  -t "${IMAGE_URI}" \
  --push \
  .
