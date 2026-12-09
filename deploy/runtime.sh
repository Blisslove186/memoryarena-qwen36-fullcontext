#!/usr/bin/env bash
export USER="${USER:-runner}" LOGNAME="${USER:-runner}" TORCHINDUCTOR_CACHE_DIR=/study/cache/torchinductor
export PYTHONPATH=/study/code:/workspace/MemoryArena:/workspace/MAGE
export MAGE_ROOT=/workspace/MAGE MEMORYARENA_ROOT=/workspace/MemoryArena
export MEMORYARENA_TASK_ROOT=/study/assets/tasks MEMORYARENA_TASKS_DIR=/study/assets/tasks
export MEMORYARENA_TRAVEL_DB=/study/assets/travel MEMORYARENA_WEBSHOP_DATA_ROOT=/study/assets/shop
export WEBSHOP_CATALOG_CACHE_DIR=/study/cache/shopping MEMORYARENA_SEARCH_DIR=/study/assets/search-runtime
export MEMORYARENA_SEARCH_BACKEND=bm25 MEMORYARENA_SEARCH_SCORER=qwen
export MEMORYARENA_SHOP_URL="http://127.0.0.1:${SHOP_PORT:-36004}"
export ACTOR_BASE_URL="http://127.0.0.1:${MODEL_PORT:-38004}/v1"
export HOME=/study/cache/home TMPDIR=/study/tmp HF_HOME=/study/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1
export TIKTOKEN_CACHE_DIR=/study/cache/tiktoken
mkdir -p "$WEBSHOP_CATALOG_CACHE_DIR" "$TIKTOKEN_CACHE_DIR"
if [[ -f /study/assets/formal/o200k_base.tiktoken ]]; then
 ln -sfn /study/assets/formal/o200k_base.tiktoken "$TIKTOKEN_CACHE_DIR/fb374d419588a4632f3f557e76b4b70aebbca790"
fi
shop_python=/study/envs/bench/bin/python
export MEMORYARENA_SHOP_PYTHON="$shop_python"
export MEMORYARENA_SHOP_SERVICE_PYTHON="$shop_python"
if [[ -s /study/protocol/cpu-ready.json ]]; then
 MEMORYARENA_SHOP_SERVICE_PYTHON=$(python -c 'import json; print(json.load(open("/study/protocol/cpu-ready.json"))["shopping_service_python"])')
fi
bp=/study/envs/worker/bin/python
export JAVA_HOME="$("$shop_python" -c 'import jdk4py; print(jdk4py.JAVA_HOME)')"
export PATH="$JAVA_HOME/bin:$PATH"
