#!/usr/bin/env bash
# CPU-only container, same repo/data mounts as the experiment. Run once per build.
set -euo pipefail
umask 077
required=/study/logs/bench-freeze.txt
if [[ "${SHOP_CONTROL_PROFILE:-modern}" == "legacy" ]]; then required=/study/logs/shop-legacy-freeze.txt; fi
for i in $(seq 1 720); do
    [[ -s "$required" && -s /study/logs/bench-freeze.txt ]] && break
    sleep 10
done
test -s "$required"
test -s /study/logs/bench-freeze.txt
export SHOP_PORT
SHOP_PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
source /study/deploy/runtime.sh
server=/study/envs/bench/bin/python
client=/study/envs/bench/bin/python
directory=/study/protocol
if [[ "${SHOP_CONTROL_PROFILE:-modern}" == "legacy" ]]; then
    server=/study/deploy/shop-legacy-python.sh
    directory=/study/protocol/shopping-legacy
    mkdir -p "$directory"
    ln -sfn /study/protocol/manifest.json "$directory/manifest.json"
fi
cd /workspace/MemoryArena
prefix="/study/logs/shopping-cpu-proof-$(date -u +%Y%m%dT%H%M%SZ)"
"$server" -m full_context.shopping_server --port "$SHOP_PORT" >"$prefix-server.log" 2>&1 &
child=$!
trap 'kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true' EXIT
for i in $(seq 1 360); do
    if ! kill -0 "$child" 2>/dev/null; then tail -60 "$prefix-server.log"; exit 1; fi
    if curl --noproxy '*' -fsS --max-time 3 "$MEMORYARENA_SHOP_URL/list_envs" 2>/dev/null | grep -Fx '[]'; then break; fi
    sleep 5
done
curl --noproxy '*' -fsS --max-time 5 "$MEMORYARENA_SHOP_URL/list_envs" | grep -Fx '[]'
"$client" -m full_context.shopping_probe --directory "$directory" | tee "$prefix-probe.log"
if [[ "${SHOP_CONTROL_PROFILE:-modern}" == "legacy" ]]; then
    "$server" - "$directory" <<'PY'
import hashlib,json,sys,os
from importlib.metadata import version
from pathlib import Path
p=Path(sys.argv[1])
report={'python':sys.version.split()[0], 'server':sys.executable,
        'deps':{k:version(k) for k in ('torch','pyserini','spacy','numpy','faiss-cpu','pydantic','fastapi','transformers','gym')},
        'live':json.loads((p/'shopping-live-control.json').read_bytes()),
        'native':json.loads((p/'shopping-native-control.json').read_bytes())}
wheel=Path('/study/cache/wheels/en_core_web_lg-3.4.1-py3-none-any.whl')
h=hashlib.sha256()
with wheel.open('rb') as stream:
    for block in iter(lambda: stream.read(4*1024*1024), b''):
        h.update(block)
assert h.hexdigest()=='7b1681d44181b1ae6517044c9beed90cb71faaa0d7dc92bf18fbe590847051d5'
report['spacy_model_wheel']={'release':'en_core_web_lg-3.4.1','bytes':wheel.stat().st_size,'sha256':h.hexdigest()}
target=p.parent/'shopping-legacy-live-control.json'
stage=target.with_suffix('.tmp')
stage.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
os.replace(stage,target)
PY
fi
