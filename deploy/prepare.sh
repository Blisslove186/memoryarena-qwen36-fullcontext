#!/usr/bin/env bash
# Prepare within Docker without requesting a GPU. Run on a Linux x86_64 Docker host.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
source "$repo/deploy/common.sh"
if [[ "$base" == / || "$base" == "$model" || "$base" == "$repo" ]]; then
    echo "Select a dedicated STUDY_ROOT distinct from the model and repository" >&2; exit 2
fi
mkdir -p "$base"
if [[ ! -f "$base/.public-study-mage-full-context-v3" && -n "$(ls -A "$base")" ]]; then
    echo "Select an empty study directory for first use" >&2; exit 2
fi
exec 9>"$base/.study.lock"
flock -n 9 || { echo "This study is being prepared or evaluated" >&2; exit 1; }
if [[ -d "$base/runs" && -n "$(ls -A "$base/runs")" ]]; then
    echo "Existing experiment outputs detected. Resume with launch.py or select a fresh study directory." >&2; exit 1
fi
touch "$base/.public-study-mage-full-context-v3"
mkdir -p "$base"/{deploy,code,protocol,logs,cache/home,cache/wheels,envs,tmp,assets,repos/MemoryArena,repos/MAGE}
# Stage the *public* checkout; the evaluation reads exactly this staged version.
cp -a "$repo/deploy/." "$base/deploy/"
cp -a "$repo/full_context" "$repo/tests" "$base/code/"
cp "$repo/protocol/manifest.json" "$base/protocol/manifest.json"
chmod +x "$base/deploy/shop-legacy-python.sh" "$base/deploy/search-python.sh" "$base/deploy/worker-python.sh"
if ! "${docker_local[@]}" image inspect "$image" >/dev/null 2>&1; then "${docker_local[@]}" pull "$image"; fi
image_id=$("${docker_local[@]}" image inspect --format '{{.Id}}' "$image")
python3 - "$base/protocol/deployment.json" "$image" "$image_id" <<'PY'
import json, sys
from pathlib import Path
p, image, digest = sys.argv[1:]
Path(p).write_text(json.dumps({"image": image, "image_id": digest}, indent=2) + "\n")
PY
"${docker_local[@]}" run --rm "${runtime[@]}" --entrypoint bash "$image_id" /study/deploy/prepare-inside.sh
# Docker stays on the host. Exercise the generated-code gateway without assigning GPUs.
python3 "$base/deploy/check_formal_sandbox.py" "$base" "$image_id"
"${docker_local[@]}" run --rm "${runtime[@]}" --entrypoint /study/envs/worker/bin/python "$image_id" /study/deploy/finish_prep.py
echo 'CPU preparation complete. Start the GPU run separately with deploy/launch.py.'
