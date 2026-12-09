#!/usr/bin/env bash
# Host configuration shared with the preparation command (Linux, local Docker).
set -euo pipefail
umask 077
: "${STUDY_ROOT:?set STUDY_ROOT to your writable experiment directory}"
: "${MODEL_DIR:?set MODEL_DIR to the materialized Qwen3.6-27B snapshot}"
base=$(realpath -m "$STUDY_ROOT")
model=$(realpath -e "$MODEL_DIR")
image=${MEMORYARENA_DOCKER_IMAGE:-$(cat "$repo/deploy/base-image.txt")}
docker_local=(docker --host unix:///var/run/docker.sock)
runtime=(--network host --user "$(id -u):$(id -g)" --env "USER=$(id -un)" --env "LOGNAME=$(id -un)"
    --env NVIDIA_VISIBLE_DEVICES=void --env HOME=/study/cache/home --env TMPDIR=/study/tmp
    --env UV_CACHE_DIR=/study/cache/uv --env UV_PYTHON_INSTALL_DIR=/study/envs/interpreters
    --env TORCHINDUCTOR_CACHE_DIR=/study/cache/torchinductor --env PYTHONDONTWRITEBYTECODE=1
    --env HF_HOME=/study/cache/huggingface --volume "$base:/study" --volume "$model:/model:ro"
    --volume "$base/repos/MAGE:/workspace/MAGE:ro" --volume "$base/repos/MemoryArena:/workspace/MemoryArena:ro"
    --workdir /study)
for var in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
    if [[ -n "${!var:-}" ]]; then runtime+=(--env "$var"); fi
done
