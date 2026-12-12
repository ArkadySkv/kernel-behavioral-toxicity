#!/usr/bin/env bash
# record_linux_sessions.sh — запись 60 Linux eBPF сессий
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$PROJECT_ROOT/data/raw_linux"
mkdir -p "$OUT_DIR"

# Очистка старых (осторожно!)
# rm -f "$OUT_DIR"/linux*.parquet "$OUT_DIR"/linux*_manifest.json

declare -A REGIMES=(
    [human]=10
    [bot_mem]=12
    [bot_uinput]=12
    [bot_stealth_jitter]=13
    [bot_throttled_burst]=13
)

SID=500
for regime in human bot_mem bot_uinput bot_stealth_jitter bot_throttled_burst; do
    count=${REGIMES[$regime]}
    for i in $(seq 1 "$count"); do
        SID=$((SID + 1))
        echo "=== Session $SID : $regime ==="
        python3 "$PROJECT_ROOT/collector/record_session.py" \
            --session-id "$SID" \
            --regime "$regime" \
            --out-dir "$OUT_DIR" \
            --duration-s 60 \
            --force
    done
done

echo ""
echo "Готово. Манифестов в $OUT_DIR:"
ls -1 "$OUT_DIR"/*_manifest.json | wc -l
