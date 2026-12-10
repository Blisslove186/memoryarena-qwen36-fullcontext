#!/usr/bin/env bash
# All steps run in the same pinned image, with NVIDIA_VISIBLE_DEVICES=void.
set -euo pipefail
umask 077
cd /study
python -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
python deploy/check_weights.py /model protocol/model-verified.json
bash deploy/repos.sh
python /study/deploy/fetch_mage_webshop_reference.py /study/assets/mage-webshop-reference.py
python -u deploy/assets.py &
assets_pid=$!
trap 'kill "$assets_pid" 2>/dev/null || true' EXIT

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
wait "$assets_pid"
trap - EXIT

search_jdk=/study/envs/mage-jdk21
if [[ ! -x "$search_jdk/bin/java" ]]; then
    unpacked=$(mktemp -d /study/envs/mage-jdk21.pending.XXXXXXXX)
    tar -xzf /study/assets/mage-jdk/microsoft-jdk-21.0.8-linux-x64.tar.gz \
        --no-same-owner --strip-components=1 -C "$unpacked"
    "$unpacked/bin/java" --list-modules > /study/logs/mage-jdk21-modules.txt
    grep -Fx 'jdk.incubator.vector@21.0.8' /study/logs/mage-jdk21-modules.txt
    mv -T "$unpacked" "$search_jdk"
fi
"$search_jdk/bin/java" --list-modules > /study/logs/mage-jdk21-modules.txt
grep -Fx 'jdk.incubator.vector@21.0.8' /study/logs/mage-jdk21-modules.txt

source /study/deploy/runtime.sh
mkdir -p /study/assets/search-runtime
"$bp" /study/deploy/build_search_references.py --queries /study/assets/search-queries \
    --tasks /study/assets/tasks/progressive_search/data.jsonl \
    --output /study/assets/search-runtime/references.jsonl --memoryarena /workspace/MemoryArena
"$MEMORYARENA_SEARCH_PYTHON" /study/deploy/mage_search_probe.py --cpu --output /study/protocol/mage-search-cpu.json
# freeze() computes the roster again; runner.artifact compares an existing file as JSON.
test -s /study/protocol/manifest.json
"$bp" -m full_context.runner freeze --manifest /study/protocol/manifest.json
"$bp" /study/deploy/travel_probe.py
"$bp" /study/deploy/build_mage_webshop.py
bash /study/deploy/check-shopping.sh

/study/envs/actor/bin/python /study/deploy/check_model_config.py > /study/logs/model-config-probe.txt

"$bp" /study/deploy/audit_dependencies.py --shopping-service-python /study/deploy/shop-legacy-python.sh

cd /study/code
tests_log=/study/logs/final-worker-tests.txt
for test_file in tests/test_*.py; do
    test_module=$(basename "$test_file" .py)
    echo "=== $test_module ==="
    test -s "tests/$test_module.py"
    python_bin="$bp"
    if [[ "$test_module" == test_search_mage ]]; then python_bin="$MEMORYARENA_SEARCH_PYTHON"; fi
    if [[ "$test_module" == test_shopping_travel || "$test_module" == test_shopping_reference || "$test_module" == test_webshop_protocol ]]; then python_bin="$MEMORYARENA_SHOP_PYTHON"; fi
    "$python_bin" -m unittest discover -s tests -p "$test_module.py" -v
done > "$tests_log" 2>&1
"$bp" -m unittest discover -s tests -p test_protocol.py -v > /study/logs/protocol-tests.txt 2>&1
