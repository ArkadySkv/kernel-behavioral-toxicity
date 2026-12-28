#!/usr/bin/env bash
# Paper 5 D4: real SpiderMonkey telemetry via Firefox Profiler CLI.
set -u
OUT="data/raw_sm_profiles"; mkdir -p "$OUT"
DUR=35
run() { # $1=url  $2=outname
  local profdir; profdir=$(mktemp -d /tmp/ffprof.XXXX)
  MOZ_PROFILER_STARTUP=1 \
  MOZ_PROFILER_STARTUP_FEATURES=js,jstracing,stackwalk,cpu \
  MOZ_PROFILER_STARTUP_ENTRIES=10000000 \
  MOZ_PROFILER_SHUTDOWN="$OUT/$2.json" \
  timeout -s TERM "$DUR" firefox --headless --new-instance --profile "$profdir" "$1" >/dev/null 2>&1
  rm -rf "$profdir"
  if [ -s "$OUT/$2.json" ]; then echo "  OK $2 $(du -h "$OUT/$2.json" | cut -f1)"; else echo "  FAIL $2"; fi
}
URLS=("https://www.google.com" "https://www.wikipedia.org" "https://www.github.com"
      "https://www.stackoverflow.com" "https://www.reddit.com")
for i in "${!URLS[@]}"; do echo "[benign $i] ${URLS[$i]}"; run "${URLS[$i]}" "sm_benign_$i"; done
for p in data/sm_adv_pages/page_*.html; do
  i=$(basename "$p" .html); echo "[adv $i] file://$PWD/$p"; run "file://$PWD/$p" "sm_adv_$i"
done
