#!/usr/bin/env bash
# CPU control against the pinned Flask app, full catalogue and native reward.
set -euo pipefail
umask 077
export SHOP_PORT
SHOP_PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
source /study/deploy/runtime.sh
prefix="/study/logs/mage-webshop-cpu-$(date -u +%Y%m%dT%H%M%SZ)"
"$MEMORYARENA_SHOP_SERVICE_PYTHON" /study/deploy/mage_webshop_server.py --port "$SHOP_PORT" >"$prefix-server.log" 2>&1 &
child=$!
trap 'kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
    if ! kill -0 "$child" 2>/dev/null; then tail -60 "$prefix-server.log"; exit 1; fi
    if curl --noproxy '*' -fsSI --max-time 3 "$MAGE_WEBSHOP_URL/failed" >/dev/null 2>&1; then break; fi
    sleep 2
done
curl --noproxy '*' -fsSI --max-time 5 "$MAGE_WEBSHOP_URL/failed" >/dev/null
timeout 45m "$MEMORYARENA_SHOP_PYTHON" /study/deploy/mage_webshop_probe.py >"$prefix-probe.log" 2>&1
