#!/usr/bin/env bash
# The benchmark worker has MAGE Search dependencies. Only this entry selects Java 21.
set -euo pipefail
py=/study/deploy/worker-python.sh
export JAVA_HOME=/study/envs/mage-jdk21
export PATH="$JAVA_HOME/bin:$PATH" LD_LIBRARY_PATH="$JAVA_HOME/lib/server:${LD_LIBRARY_PATH:-}"
# Pyserini 1.2.0 constructs its optional OpenAI encoder at import time.
export OPENAI_API_KEY=EMPTY
exec "$py" "$@"
