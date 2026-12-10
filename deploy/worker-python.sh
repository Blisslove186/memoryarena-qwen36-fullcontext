#!/usr/bin/env bash
set -eu
# Keep the CPU worker's extension and libtorch from the same wheel.
export LD_LIBRARY_PATH="/study/envs/worker/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
exec /study/envs/worker/bin/python "$@"
