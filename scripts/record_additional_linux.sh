#!/usr/bin/env bash
# record_additional_linux.sh — записывает 50 дополнительных Linux-сессий (s201-s250)
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$PROJECT_ROOT/data/raw_linux"
REC="$PROJECT_ROOT/collector/record_session.py"

mkdir -p "$OUT_DIR"

[ -f "$REC" ] || { echo "❌ $REC not found"; exit 1; }

echo "=== Recording 50 additional Linux sessions (s201-s250) ==="

# Phase 1: 10 human sessions (ID 201-210)
echo "--- Phase 1: 10 HUMAN sessions (201-210) ---"
for sid in $(seq 201 210); do
    echo "  [$sid] human"
    sudo /usr/bin/python3 "$REC" \
        --session-id "$sid" \
        --mode human \
        --out-dir "$OUT_DIR" \
        --duration 60 \
        --force
done

# Phase 2: 40 bot sessions (ID 211-250) — по 10 каждого типа
echo "--- Phase 2: 40 BOT sessions (211-250) ---"
MODES=(bot_mem bot_uinput bot_stealth_jitter bot_throttled_burst)
sid=211

for mode in "${MODES[@]}"; do
    echo "--- Mode: $mode (sessions $sid-$((sid+9))) ---"
    for i in $(seq 1 10); do
        echo "  [$sid] $mode"
        sudo /usr/bin/python3 "$REC" \
            --session-id "$sid" \
            --mode "$mode" \
            --out-dir "$OUT_DIR" \
            --duration 60 \
            --force
        sid=$((sid + 1))
    done
done

# Verify
echo ""
echo "=== Verify ==="
python3 - << 'PYEOF'
import json, glob, os
from collections import Counter
counts = Counter()
broken = 0
for f in glob.glob('data/raw_linux/*_manifest.json'):
    meta = json.load(open(f))
    counts[meta.get('mode') or meta.get('regime')] += 1
    for key in ('actions_file', 'kernel_file'):
        p = meta.get('artifacts', {}).get(key)
        if p and not os.path.exists(os.path.join('data/raw_linux', p)):
            broken += 1
print("By mode:", dict(counts), "| Total:", sum(counts.values()), "| Broken:", broken)
PYEOF
