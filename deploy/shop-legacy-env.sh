#!/usr/bin/env bash
# Build only the text-simulator service's dependencies. The actor and scoring
# client run under separate interpreters, with the frozen official source shared.
set -euo pipefail
umask 077
cd /study
export UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=4
export UV_CONCURRENT_DOWNLOADS=3
uv_index=(--default-index https://pypi.org/simple )
python -u deploy/shop-legacy-assets.py >logs/shop-legacy-assets.log 2>&1 &
assets_pid=$!
trap 'kill "$assets_pid" 2>/dev/null || true; wait "$assets_pid" 2>/dev/null || true' EXIT
interpreter=/study/envs/shop-python-3813/bin/python3.8
until [[ -x "$interpreter" ]] && "$interpreter" -c 'import sys,ssl,venv,encodings; assert sys.version_info[:3] == (3,8,13)' 2>/dev/null; do
    kill -0 "$assets_pid" 2>/dev/null || { wait "$assets_pid"; exit 1; }
    sleep 5
done
uv venv --allow-existing --python "$interpreter" /study/envs/shop-legacy
sp=/study/envs/shop-legacy/bin/python
# MAGE webshop requirements.txt pins, plus FastAPI & uvicorn from the
# MemoryArena service. Only distribution versions used on this server path
# are pinned here (no browser client, RL trainer, notebook or image stack).
uv pip install "${uv_index[@]}" --python "$sp" \
    'numpy==1.22.4' 'pandas==1.4.2' 'scikit-learn==1.1.1' 'scipy==1.9.3' \
    'spacy==3.4.4' 'pydantic==1.10.13' 'fastapi==0.109.0' 'uvicorn==0.27.0' \
    'cleantext==1.1.4' 'rank_bm25==0.2.2' 'gym==0.24.0' 'Flask==2.1.2' 'Werkzeug==2.0.3' 'requests==2.27.1' \
    'beautifulsoup4==4.11.1' 'rich==12.4.4' 'thefuzz==0.19.0' \
    'tqdm==4.64.0' 'faiss-cpu==1.7.4' 'transformers==4.19.2' \
    'nmslib==2.1.2' 'onnxruntime==1.14.1' 'pyjnius==1.5.0' \
    'cymem==2.0.7' 'murmurhash==1.0.9' 'preshed==3.0.9' \
    'python-dotenv==1.0.1' 'PyYAML==6.0' 'python-Levenshtein==0.25.1' \
    'lightgbm==3.3.5' 'sentencepiece==0.1.99' 'Cython==0.29.36' pybind11
wait "$assets_pid"
wh=/study/cache/wheels
uv pip install --no-deps --python "$sp" "$wh"/pyserini-0.17.0-*.whl "$wh"/torch-1.11.0+cpu-cp38-*.whl "$wh"/en_core_web_lg-3.4.1-*.whl
uv pip check --python "$sp"
uv pip freeze --python "$sp" >/study/logs/shop-legacy-freeze.txt
