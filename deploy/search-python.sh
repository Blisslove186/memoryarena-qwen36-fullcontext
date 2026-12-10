#!/usr/bin/env bash
# The benchmark worker has MAGE Search dependencies. Only this entry selects Java 21.
set -euo pipefail
py=/study/envs/worker/bin/python
export JAVA_HOME=$("$py" -c 'import jdk4py; print(jdk4py.JAVA_HOME)')
export PATH="$JAVA_HOME/bin:$PATH" LD_LIBRARY_PATH="$JAVA_HOME/lib/server:${LD_LIBRARY_PATH:-}"
# Pyserini 1.2.0 constructs its optional OpenAI encoder at import time.
export OPENAI_API_KEY=EMPTY
exec "$py" "$@"
