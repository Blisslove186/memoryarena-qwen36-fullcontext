set -euo pipefail
cd /study
sha=c1899de289a04d12100db370d81485cdf75e47ca
d=assets/search-runtime/snippet_tokenizer
mkdir -p "$d"
for f in config.json tokenizer.json tokenizer_config.json;do
 curl -fsSL --max-time 300 --retry 5 "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/$sha/$f" -o "$d/$f.part"
 mv "$d/$f.part" "$d/$f"
done
echo "$sha" > "$d/REVISION"
