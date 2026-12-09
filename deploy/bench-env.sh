#!/usr/bin/env bash
export USER="${USER:-runner}" LOGNAME="${USER:-runner}"
set -euo pipefail
cd /study
export UV_HTTP_TIMEOUT=480 UV_HTTP_RETRIES=4 UV_CONCURRENT_DOWNLOADS=6
mkdir -p cache/home tmp
uv venv --python 3.12 --system-site-packages --allow-existing /study/envs/bench
py=/study/envs/bench/bin/python
uv pip install --default-index https://pypi.org/simple --python "$py" 'numpy>=1.26.4,<2' 'faiss-cpu<1.9' 'pyarrow==19.0.1' 'pandas<3' 'gym==0.26.2' 'spacy>=3.8,<3.9' 'Flask<3.1' beautifulsoup4 thefuzz rich python-dotenv 'datasets==3.5.0' openai==2.41.0 requests==2.32.5 fastapi uvicorn tiktoken pyyaml pyjnius 'onnxruntime==1.20.1' 'nmslib-metabrainz>=2.1.3' 'sympy==1.14.0' 'antlr4-python3-runtime==4.11.*' 'pydantic>=2' cleantext rank-bm25 semantic-text-splitter gdown jdk4py==11.0.13.1 ijson 'transformers==4.57.3' 'tokenizers>=0.22,<0.23' sentencepiece nltk lightgbm scipy scikit-learn pybind11
test -s /study/cache/wheels/pyserini-0.17.0-py3-none-any.whl
uv pip install --no-deps --python "$py" /study/cache/wheels/pyserini-0.17.0-py3-none-any.whl
test -s /study/cache/wheels/en_core_web_lg-3.8.0-py3-none-any.whl
echo '293e9547a655b25499198ab15a525b05b9407a75f10255e405e8c3854329ab63  /study/cache/wheels/en_core_web_lg-3.8.0-py3-none-any.whl' | sha256sum --check --status
uv pip install --no-deps --python "$py" /study/cache/wheels/en_core_web_lg-3.8.0-py3-none-any.whl
"$py" -c 'import spacy; assert spacy.load("en_core_web_lg").vocab.vectors_length > 0'
uv pip freeze --python "$py" >/study/logs/bench-freeze.txt
