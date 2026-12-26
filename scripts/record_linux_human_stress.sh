#!/usr/bin/env bash
# Record 15 Linux human stress sessions (s740-s754)
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$PROJECT_ROOT/data/raw_linux"
REC="$PROJECT_ROOT/collector/record_session.py"

mkdir -p "$OUT_DIR"

echo "=== Recording 15 Linux human stress sessions (s740-s754) ==="
for sid in $(seq 740 754); do
    echo "  [$sid] human audio_train"
    sudo /usr/bin/python3 "$REC" \
        --session-id "$sid" \
        --mode human \
        --workload audio_train \
        --out-dir "$OUT_DIR" \
        --duration 60 \
        --force
done

echo ""
echo "=== Verify ==="
python3 - << 'PY'
import json, glob
from collections import Counter
c = Counter()
for f in glob.glob('data/raw_linux/*_manifest.json'):
    m = json.load(open(f))
    w = 'stress' if 'audio_train' in f else 'calm'
    mode = 'human' if 'human' in f else 'bot'
    c[(w, mode)] += 1
print(dict(c))
PY
