#!/usr/bin/env bash
set -eu
# The base vLLM image exposes its Python 3.12 libtorch in LD_LIBRARY_PATH.
# Scope the older CPU build to this one Python process.
export LD_LIBRARY_PATH="/study/envs/shop-legacy/lib/python3.8/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
exec /study/envs/shop-legacy/bin/python "$@"
