#!/usr/bin/env python3
"""Create SHA-256 manifests ONLY where missing. Never overwrites existing."""
import hashlib, json
from pathlib import Path
import pandas as pd

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(65536), b''): h.update(c)
    return h.hexdigest()

for d in (Path('data/raw_linux'), Path('data/raw_win')):
    made = 0
    for af in sorted(d.glob('*_actions.parquet')):
        mf = af.with_name(af.name.replace('_actions.parquet', '_manifest.json'))
        kf = af.with_name(af.name.replace('_actions.parquet', '_kernel.parquet'))
        if mf.exists() or not kf.exists(): continue
        head = pd.read_parquet(af, columns=[c for c in ('session_id','regime') if c in pd.read_parquet(af, columns=[]).columns or True])
        sid = int(head['session_id'].iloc[0])
        mode = str(head['regime'].iloc[0]) if 'regime' in head.columns else 'unknown'
        meta = {"session_id": sid, "mode": mode,
                "artifacts": {"actions_file": af.name, "kernel_file": kf.name,
                              "actions_sha256": sha(af), "kernel_sha256": sha(kf)},
                "target_binary": None}
        mf.write_text(json.dumps(meta, indent=2), encoding='utf-8')
        made += 1
    print(f'{d}: created {made} manifests')
