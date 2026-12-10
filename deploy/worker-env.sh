#!/usr/bin/env bash
export USER="${USER:-runner}" LOGNAME="${USER:-runner}"
set -euo pipefail
cd /study
export UV_HTTP_TIMEOUT=480 UV_HTTP_RETRIES=4 UV_CONCURRENT_DOWNLOADS=6
uv venv --allow-existing --python 3.12 /study/envs/worker
wp=/study/envs/worker/bin/python
# Pyserini imports text/image encoders eagerly, even for Lucene-only queries.
# Install CPU wheels exclusively for these two packages; the GPU actor has a separate venv.
uv pip install --python "$wp" --index https://download.pytorch.org/whl/cpu --default-index https://pypi.org/simple \
    'torch==2.8.0+cpu' 'torchvision==0.23.0+cpu'
uv pip install --python "$wp" --default-index https://pypi.org/simple \
  pyserini==1.2.0 jdk4py==21.0.8.2 pyjnius==1.7.0 onnxruntime==1.23.2 sentencepiece==0.2.1 \
  openai==2.41.0 requests==2.32.5 sympy==1.14.0 'antlr4-python3-runtime==4.11.*' faiss-cpu==1.14.3 numpy==2.2.6 \
  'transformers==4.57.3' 'tokenizers>=0.22,<0.23' datasets==4.4.1 pyarrow==22.0.0 pandas==2.2.3 \
  python-dotenv tqdm pyyaml tiktoken==0.12.0 pydantic==2.11.7 beautifulsoup4 ijson httpx fastapi uvicorn nltk 'scipy>=1.13,<1.16' 'scikit-learn>=1.6,<1.8' thefuzz
"$wp" -c 'import openai,requests,antlr4,faiss,numpy,datasets,pandas,pyarrow,sympy; print(openai.__version__,requests.__version__,sympy.__version__,numpy.__version__,faiss.__version__)'
/study/deploy/search-python.sh -c 'import jdk4py; from pyserini.search.lucene import LuceneSearcher; assert jdk4py.JAVA_VERSION[0] == 21'
uv pip freeze --python "$wp" >/study/logs/worker-freeze.txt
