#!/usr/bin/env bash
# All steps run in the same pinned image, with NVIDIA_VISIBLE_DEVICES=void.
set -euo pipefail
umask 077
cd /study
python -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
python deploy/check_weights.py /model protocol/model-verified.json
bash deploy/repos.sh
python /study/deploy/fetch_mage_webshop_reference.py /study/assets/mage-webshop-reference.py
python -u deploy/assets.py
bash deploy/snippet.sh

# Install uv into private experiment storage, without modifying the base image.
if [[ ! -x /study/bootstrap/bin/uv ]]; then
    python -m pip install --target /study/bootstrap --index-url https://pypi.org/simple 'uv==0.13.13'
fi
export PATH="/study/bootstrap/bin:$PATH"
[[ "$(uv --version)" == "uv 0.13.13"* ]]
python -u deploy/wheels.py
python -u deploy/wheels.py deploy/wheels-pypi.json
bash deploy/actor-env.sh
bash deploy/worker-env.sh
bash deploy/bench-env.sh
bash deploy/shop-legacy-env.sh

source /study/deploy/runtime.sh
"$bp" /study/deploy/build_search_references.py --queries /study/assets/search-queries \
    --tasks /study/assets/tasks/progressive_search/data.jsonl \
    --output /study/assets/search-runtime/references.jsonl --memoryarena /workspace/MemoryArena
"$bp" -m full_context.adapters.search_prepare --corpus /study/assets/search-corpus --dest "$MEMORYARENA_SEARCH_DIR" --bm25
"$bp" -m full_context.adapters.search_probe > /study/protocol/search-probe.json
"$bp" -m full_context.runner freeze --manifest /study/protocol/manifest.json
sha256sum -c - <<'SUM'
51e829c45686ff66528a66d2e173fd9f0f9b66e887f01a409935654407fda15f  /study/protocol/manifest.json
SUM
"$bp" /study/deploy/travel_probe.py
"$bp" /study/deploy/build_mage_webshop.py
bash /study/deploy/check-shopping.sh

/study/envs/actor/bin/python /study/deploy/check_model_config.py > /study/logs/model-config-probe.txt
"$bp" /study/deploy/build_index_receipt.py
"$bp" /study/deploy/audit_dependencies.py --shopping-service-python /study/deploy/shop-legacy-python.sh

cd /study/code
tests_log=/study/logs/final-worker-tests.txt
for test_module in test_protocol test_reasoning_search test_gpu_supervisor test_shopping_travel test_search_comparison test_shopping_reference test_webshop_protocol; do
    echo "=== $test_module ==="
    test -s "tests/$test_module.py"
    python_bin="$bp"
    if [[ "$test_module" == test_shopping_travel || "$test_module" == test_shopping_reference || "$test_module" == test_webshop_protocol ]]; then python_bin="$MEMORYARENA_SHOP_PYTHON"; fi
    "$python_bin" -m unittest discover -s tests -p "$test_module.py" -v
done > "$tests_log" 2>&1
"$bp" -m unittest discover -s tests -p test_protocol.py -v > /study/logs/protocol-tests.txt 2>&1
"$bp" /study/deploy/finish_prep.py
echo 'CPU preparation complete. Start the GPU run separately using deploy/launch.py.'
