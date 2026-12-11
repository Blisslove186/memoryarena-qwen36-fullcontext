#!/usr/bin/env bash
set -euo pipefail
umask 077
source /study/deploy/runtime.sh
actor=/study/envs/actor/bin/python
prefix="/study/logs/${LAUNCH_ID:?}"
children=()
cleanup_services() {
    if (( ${#children[@]} )); then
        kill "${children[@]}" 2>/dev/null || true
        for _ in {1..5}; do
            kill -0 "${children[@]}" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "${children[@]}" 2>/dev/null || true
        wait "${children[@]}" 2>/dev/null || true
    fi
}
trap cleanup_services EXIT
trap 'exit 143' TERM INT
# Host inventory and locks are already verified. CPU workers keep an empty mask.
export CUDA_VISIBLE_DEVICES='' VLLM_HOST_IP=127.0.0.1
# Each background shell checks only its assigned devices, then execs the
# actual service. This keeps both PIDs under the existing cleanup trap.
start_embedding() {
    export CUDA_VISIBLE_DEVICES="${EMBED_GPU_UUIDS:?}"
    "$actor" -c 'import os,torch; assert torch.cuda.device_count() == int(os.environ["EMBED_TP"])'
    exec "$actor" -m vllm.entrypoints.cli.main serve /study/assets/mage-embedding \
        --served-model-name Qwen/Qwen3-Embedding-8B --host 127.0.0.1 --port "${EMBED_PORT:?}" \
        --tensor-parallel-size "${EMBED_TP:?}" --data-parallel-size 1 \
        --gpu-memory-utilization 0.92 --max-model-len 40960
}

start_actor() {
    export CUDA_VISIBLE_DEVICES="${ACTOR_GPU_UUIDS:?}"
    "$actor" - <<'PY'
import importlib.metadata as md,json,os,sys,torch
from pathlib import Path
assert sys.version_info[:2]==(3,12)
assert md.version('vllm')=='0.20.0+cu129'
assert torch.cuda.device_count()==int(os.environ['TP'])
cfg=json.loads(Path('/model/generation_config.json').read_bytes())
expect={'temperature':1.0,'top_p':0.95,'top_k':20}
assert all(cfg.get(k)==v for k,v in expect.items()),cfg
from vllm.config import ModelConfig
from vllm.sampling_params import SamplingParams
model=ModelConfig(model="/model",tokenizer="/model",dtype="bfloat16",max_model_len=131072,generation_config="auto")
overrides=model.get_diff_sampling_param()
defaults=SamplingParams()
actual={k:overrides.get(k,getattr(defaults,k)) for k in expect}
assert actual==expect,actual
PY
    exec "$actor" -m vllm.entrypoints.cli.main serve /model --served-model-name Qwen/Qwen3.6-27B --host 127.0.0.1 --port "$MODEL_PORT" --dtype bfloat16 --tensor-parallel-size "$TP" --data-parallel-size 1 --gpu-memory-utilization 0.94 --max-model-len 131072 --reasoning-parser qwen3 --language-model-only --enable-prefix-caching --generation-config auto
}

start_actor >"$prefix-vllm.log" 2>&1 &
model_pid=$!
children+=("$model_pid")
if [[ "$MAGE_EMBEDDING_SOURCE" == managed ]]; then
    start_embedding >"$prefix-embedding.log" 2>&1 &
    embed_pid=$!
    children+=("$embed_pid")
fi
"$MEMORYARENA_SHOP_SERVICE_PYTHON" /study/deploy/mage_webshop_server.py --port "$SHOP_PORT" >"$prefix-shopping.log" 2>&1 &
shopping_pid=$!
children+=("$shopping_pid")
if [[ "$MAGE_EMBEDDING_SOURCE" == managed ]]; then
    ready=false
    for i in $(seq 1 600); do
        for pid in "${children[@]}"; do
            kill -0 "$pid" || { echo "Service $pid failed during startup" >&2; exit 1; }
        done
        if curl --noproxy '*' -fsS --max-time 4 "${VLLM_EMBEDDING_URL%/embeddings}/models" >/dev/null; then ready=true; break; fi
        sleep 3
    done
    if ! "$ready"; then echo 'Embedding service startup deadline reached' >&2; exit 1; fi
fi
# The evaluator starts only after both service checks and the live hybrid query.
timeout 10m "$MEMORYARENA_SEARCH_PYTHON" /study/deploy/mage_search_probe.py --live --output "$MAGE_SEARCH_LIVE_RECEIPT" >"$prefix-search-probe.log" 2>&1
"$bp" - "${children[@]}" <<'PY'
import json,sys,time,os,urllib.request
from pathlib import Path
from importlib import metadata
from urllib.request import urlopen
for attempt in range(600):
    for pid in sys.argv[1:]:os.kill(int(pid),0)
    try:
        base=os.environ['ACTOR_BASE_URL']
        models=json.load(urlopen(base+'/models',timeout=4))
        assert any(x['id']=='Qwen/Qwen3.6-27B' and x.get('max_model_len')==131072 for x in models['data'])
        req=urllib.request.Request(os.environ['MAGE_WEBSHOP_URL']+'/failed', method='HEAD')
        with urlopen(req,timeout=4) as response: assert response.status == 200
        break
    except (OSError,AssertionError):time.sleep(4)
else:raise RuntimeError('startup deadline reached')
cfg=json.loads(Path('/model/generation_config.json').read_bytes())
defaults={k:cfg[k] for k in ('temperature','top_p','top_k')}
receipt={'model':'Qwen/Qwen3.6-27B','revision':'6a9e13bd6fc8f0983b9b99948120bc37f49c13e9','dtype':'bfloat16','vllm':'0.20.0+cu129','python':'3.12','tensor_parallel_size':int(os.environ['TP']),'data_parallel_size':1,'model_window':131072,'max_output_tokens':65536,'reasoning_parser':'qwen3','tool_call_parser':None,'enable_auto_tool_choice':False,'prefix_caching':True,'gpu_memory_utilization':0.94,'generation_config':'auto','model_defaults':defaults}
receipt['shopping_protocol']='mage-webshop-full-context-v2'
receipt['shopping_reference_sha256']='15fe22a3991908182fb1b3cd7937fcf39448cbaa24a5422c567fc6ee140d610a'
receipt['shopping_service_python']=os.environ['MEMORYARENA_SHOP_SERVICE_PYTHON']
receipt['shopping_worker_python']=os.environ['MEMORYARENA_SHOP_PYTHON']
import hashlib
receipt['cpu_readiness_sha256']=hashlib.sha256(Path('/study/protocol/cpu-ready.json').read_bytes()).hexdigest()
receipt['protocol']='mage-full-context-reference-v5'
if os.environ.get('MAGE_MANAGED_EMBED_PROFILE'):
    receipt['embedding'] = {'model': 'Qwen/Qwen3-Embedding-8B', 'revision': '1d8ad4ca9b3dd8059ad90a75d4983776a23d44af',
                            'tensor_parallel_size': int(os.environ['EMBED_TP']), 'data_parallel_size': 1, 'runner': 'pooling',
                            'max_model_len': 40960, 'gpu_memory_utilization': 0.92, 'bind_host': '127.0.0.1'}
receipt['search_live_sha256']=hashlib.sha256(Path(os.environ['MAGE_SEARCH_LIVE_RECEIPT']).read_bytes()).hexdigest()
receipt['code_executor']='per-call offline Docker CPU container'
p=Path(os.environ['MEMORYARENA_SERVICE_RECEIPT'])
if p.exists() and json.loads(p.read_bytes())!=receipt:raise RuntimeError('immutable service settings mismatch')
if not p.exists():p.write_text(json.dumps(receipt,indent=2)+'\n')
PY
cd /workspace/MAGE
services=("${children[@]}")
"$bp" -m full_context.runner sequence --manifest /study/protocol/manifest.json --output "$EXPERIMENT_OUTPUT" >"$prefix-eval.log" 2>&1 &
eval_pid=$!
children+=("$eval_pid")
# The sequence may retry HTTP errors. If a managed local service disappears,
# stop this container's evaluation and let the host supervisor release its locks.
while kill -0 "$eval_pid" 2>/dev/null; do
    for pid in "${services[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo 'A managed service exited during evaluation' >&2
            exit 1
        fi
    done
    sleep 2
done
wait "$eval_pid"
