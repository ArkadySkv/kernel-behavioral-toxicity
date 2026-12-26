#!/usr/bin/env python3
"""Paper 4: per-OS provenance fix + K-shot calibration curve (cost of onboarding a new OS/runtime)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paper4_block90_fixed as B

A, K, wl = B.load()
S = B.rows(A, K, wl)
# Provenance fix: on Windows irq is NOT provenance (Win32k disabled => hw_irq=1 universally;
# irq measures registry-noise density, humans med=0.400). Keep mem (handle-poll) only.
for s in S:
    if s['os'] == 'win10':
        s['f']['prov'][0] = 1.0

lines = []
print('== K-shot curve: K01A, calm, cross-OS (prov fixed) ==')
for tr, te in (('linux', 'win10'), ('win10', 'linux')):
    for Kk in (0, 4, 8, 16, 32):
        r = B.run(S, 'K01A', tr, te, 42, Kk, False, False, 'calm')
        if r:
            ln = f'K={Kk:2d} {tr:6s}->{te:6s} AUC={r[0]:.4f} TPR={r[1]:.3f} FPR={r[2]:.3f}'
            lines.append(ln); print(ln)
    for Kk in (8, 16):
        rg = B.run(S, 'K01A', tr, te, 42, Kk, True, False, 'calm')
        if rg:
            ln = f'K={Kk:2d} +guard {tr:6s}->{te:6s} AUC={rg[0]:.4f} TPR={rg[1]:.3f} FPR={rg[2]:.3f}'
            lines.append(ln); print(ln)
open('paper4/kshot_results.md', 'w').write('# K-shot calibration curve\n\n```\n' + '\n'.join(lines) + '\n```\n')
open('DECISIONS.md', 'a').write(
    '\n22. Per-OS provenance + K-shot onboarding cost (2026-12-26)\n'
    'Windows irq dropped from provenance (Win32k disabled => hw_irq=1 universally; irq = registry density, human med 0.400); prov_win = mem_read_bytes only. Cross-OS deploy protocol = K-shot human calibration of target OS, not zero-label transfer. K-shot curve: paper4/kshot_results.md; K* = smallest K with FPR<=0.10 both directions. Stress 2x2 still open (linux stress humans absent; within-win n~30 underpowered).\n')
print('== K* = smallest K with FPR<=0.10 in both directions (read table above) ==')
