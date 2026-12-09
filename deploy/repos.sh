#!/usr/bin/env bash
set -euo pipefail
cd /study
for pair in 'MAGE Komorebi660/MAGE 868e36bd3bdb378250f2f7457af5960193c9598c' 'MemoryArena ZexueHe/MemoryArena 6cd9de14b71915e39ac742a20dc33785e14b6aab'; do
 read -r dir repo sha <<<"$pair"
 if [[ ! -f repos/$dir/.ready ]]; then
   mkdir -p "repos/$dir"
   curl -fsSL --retry 4 "https://codeload.github.com/$repo/tar.gz/$sha" -o "cache/$dir.tar.gz"
   tar --extract --gzip --strip-components=1 --no-same-owner -f "cache/$dir.tar.gz" -C "repos/$dir"
   echo "$sha" >"repos/$dir/.ready"
 fi
done
