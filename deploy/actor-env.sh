#!/usr/bin/env bash
export USER="${USER:-runner}" LOGNAME="${USER:-runner}" TORCHINDUCTOR_CACHE_DIR=/study/cache/torchinductor
set -euo pipefail
mkdir -p /study/cache/home /study/tmp
uv venv --allow-existing --python 3.12 /study/envs/actor
export UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=6
shopt -s nullglob
for glob in 'vllm-0.20.0+cu129-*.whl' 'torch-2.11.0+cu129-*.whl' 'torchvision-0.26.0+cu129-*.whl' 'torchaudio-2.11.0+cu129-*.whl'; do
 compgen -G "/study/cache/wheels/$glob" >/dev/null || { echo "Missing verified wheel $glob" >&2; exit 1; }
done
wheels=(/study/cache/wheels/vllm-0.20.0+cu129-*.whl /study/cache/wheels/torch*cu129-*.whl /study/cache/wheels/nvidia_cusolver_cu12-11.7.5.82-*.whl /study/cache/wheels/nvidia_cufft_cu12-11.4.1.4-*.whl /study/cache/wheels/nvidia_cudnn_cu12-9.17.1.4-*.whl /study/cache/wheels/nvidia_nccl_cu12-2.28.9-*.whl /study/cache/wheels/nvidia_cusparselt_cu12-0.7.1-*.whl /study/cache/wheels/flashinfer_cubin-0.6.8.post1-*.whl /study/cache/wheels/triton-3.6.0-*.whl)
uv pip install --default-index https://pypi.org/simple --python /study/envs/actor/bin/python --find-links /study/cache/wheels openai==2.41.0 requests==2.32.5 "${wheels[@]}"
/study/envs/actor/bin/python -c 'import sys,vllm; print(sys.version, vllm.__version__); assert vllm.__version__.split("+")[0]=="0.20.0"'
/study/envs/actor/bin/python /study/deploy/actor-probe.py >/study/logs/vllm-cli-schema.json
uv pip freeze --python /study/envs/actor/bin/python >/study/logs/vllm-freeze.txt
touch /study/envs/actor/.verified
