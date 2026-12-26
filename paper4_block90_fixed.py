import time
import glob, json
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata, skew, kurtosis
from src.run_benchmark import load_verified_raw_sessions
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

T0 = time.time()
Q = 0.95
DELTA = 500.0

def mad_mask(x, k=3.0):
    """Robust outlier mask using MAD (Median Absolute Deviation)."""
    med = np.median(x)
    s = 1.4826 * np.median(np.abs(x - med)) + 1e-9
    m = np.abs(x - med) <= k * s
    return m if m.sum() >= 8 else np.ones(len(x), bool)

def safe_corr(x):
    """Lag-1 autocorrelation, returns 0.0 if constant or too short."""
    if len(x) < 4:
        return 0.0
    if np.std(x) < 1e-12:
        return 0.0
    c = np.corrcoef(x[:-1], x[1:])[0, 1]
    return float(c) if np.isfinite(c) else 0.0

def sf(lg, iv):
    """Scale-free features: CV, skew, kurtosis, autocorr, entropy, ratios."""
    # Percentiles
    q = np.percentile(lg, [10, 25, 50, 75, 90])
    sg = (q[3] - q[1]) / 1.349 + 1e-9  # robust sigma
    
    # CV
    std_iv = iv.std()
    mean_iv = iv.mean()
    cv = float(std_iv / max(mean_iv, 1e-9)) if mean_iv > 1e-12 else 0.0
    
    # Skew/Kurtosis
    std_lg = lg.std()
    if std_lg < 1e-6 or len(lg) < 4:
        sk = 0.0
        ku = 0.0
    else:
        z = (lg - lg.mean()) / std_lg
        sk = float(np.mean(z**3))
        ku = float(np.mean(z**4)) - 3.0
    
    # Sanitize
    if not np.isfinite(sk): sk = 0.0
    if not np.isfinite(ku): ku = 0.0
    if not np.isfinite(cv): cv = 0.0
    
    # Autocorrelation
    ac = safe_corr(lg)
    
    # Rank entropy (pattern complexity)
    r = rankdata(lg)
    dr = np.diff(r)
    sgn = np.sign(dr).astype(int) + 1  # 0, 1, 2 for -, 0, +
    cnt = np.bincount(sgn, minlength=3).astype(float)
    cnt = cnt / max(1, cnt.sum())
    H = float(-(cnt[cnt > 0] * np.log(cnt[cnt > 0])).sum())
    
    # Ratios (scale-free)
    r1 = q[4] / max(q[2], 1e-9)  # P90/P50
    r2 = q[3] / max(q[2], 1e-9)  # P75/P50
    r3 = q[2] / max(q[0], 1e-9)  # P50/P10
    
    return [cv, sk, ku, ac, H, r1, r2, r3], sg

def load():
    """Load all verified sessions."""
    wl = {}
    for d in ('data/raw_linux', 'data/raw_win'):
        for f in glob.glob(d + '/*_manifest.json'):
            m = json.load(open(f))
            b = f.split('/')[-1]
            o = 'linux' if b.startswith('linux') else 'win10'
            wl[(o, int(m['session_id']))] = m.get('workload', 'desktop')
    
    As, Ks = [], []
    for d, o in ((Path('data/raw_linux'), 'linux'), (Path('data/raw_win'), 'win10')):
        a, k, _ = load_verified_raw_sessions(d)
        a = a.copy()
        a['os'] = o
        k = k.copy()
        k['os'] = o
        As.append(a)
        Ks.append(k)
    
    return pd.concat(As, ignore_index=True), pd.concat(Ks, ignore_index=True), wl

def rows(A, K, wl):
    """Extract features per session."""
    out = []
    cens = {}
    Kg = {key: sub.sort_values('kernel_ts_ms') for key, sub in K.groupby(['os', 'session_id'], sort=False)}
    
    for (o, sid), g in A.groupby(['os', 'session_id'], sort=False):
        ats = np.sort(g['action_ts_ms'].to_numpy(float))
        if len(ats) < 12:
            continue
        
        kg = Kg.get((o, sid))
        if kg is None or len(kg) < 12:
            continue
        
        kts = kg['kernel_ts_ms'].to_numpy(float)
        hw = kg['hw_irq'].to_numpy(float) == 1
        mem = float(kg['mem_read_bytes'].to_numpy(float).sum())
        
        # Kernel-side censoring
        ivk = np.diff(kts)
        lgk = np.log(np.maximum(ivk, 1e-3))
        mk = mad_mask(lgk)
        ck = float(1 - mk.mean())
        
        # Kernel-to-action lag
        idx = np.searchsorted(kts, ats, 'right') - 1
        ok = idx >= 0
        lag = ats[ok] - kts[idx[ok]]
        llg = np.log(np.maximum(lag, 1e-3))
        ml = mad_mask(llg)
        cl = float(1 - ml.mean())
        
        # IRQ ratio
        hts = kts[hw]
        l = np.searchsorted(hts, ats - DELTA, 'left')
        r = np.searchsorted(hts, ats, 'right')
        irq = float(((r - l) > 0).mean())
        
        # K0: robust statistics
        K0 = [
            float(np.median(lgk[mk])),
            (np.percentile(lgk[mk], 75) - np.percentile(lgk[mk], 25)) / 1.349 + 1e-9,
            ck,
            float(np.median(lag[ml])),
            (np.percentile(lag[ml], 75) - np.percentile(lag[ml], 25)) / 1.349 + 1e-9,
            cl
        ]
        
        # K1: scale-free kernel features
        K1, _ = sf(lgk[mk], ivk[mk]) if mk.sum() > 0 else ([0.0]*8, 1e-9)
        
        # K1b: scale-free lag features
        K1b, _ = sf(llg[ml], lag[ml]) if ml.sum() > 0 else ([0.0]*8, 1e-9)
        
        K1 = K1 + K1b
        
        # A1: action-side scale-free features
        iva = np.diff(ats)
        lga = np.log(np.maximum(iva, 1e-3))
        ma = mad_mask(lga)
        A1, _ = sf(lga[ma], iva[ma]) if ma.sum() > 0 else ([0.0]*8, 1e-9)
        
        # Workload
        w = wl.get((o, int(sid)), 'desktop')
        w = 'stress' if w == 'audio_train' else 'calm'
        
        cens.setdefault((o, w), []).append((ck, cl))
        
        out.append({
            'os': o,
            'sid': int(sid),
            'label': int(g['is_toxic'].mode()[0]),
            'w': w,
            'f': {'K0': K0, 'K1': K1, 'A1': A1, 'prov': [irq, float(mem > 0)]}
        })
    
    for kk, v in sorted(cens.items()):
        v = np.array(v)
        print(f'  L0-kernel censor {kk[0]}/{kk[1]}: kernel med={np.median(v[:, 0]):.3f} lag med={np.median(v[:, 1]):.3f}')
    
    return out

MODES = {'K0': ['K0'], 'K1': ['K1'], 'K01': ['K0', 'K1'], 'K01A': ['K0', 'K1', 'A1']}

def fv(s, m):
    """Feature vector with NaN sanitization."""
    vec = np.concatenate([s['f'][k] for k in MODES[m]])
    # Replace NaN/Inf with 0.0
    vec = np.where(np.isfinite(vec), vec, 0.0)
    return vec

def run(S, m, tr, te, seed, calib, guard, perm, subset=None):
    """Run experiment."""
    rng = np.random.default_rng(seed)
    P = [s for s in S if subset is None or s['w'] == subset]
    Str = [s for s in P if s['os'] == tr]
    Ste = [s for s in P if s['os'] == te]
    cal = []
    
    if calib > 0 and tr != te:
        h = [s for s in Ste if s['label'] == 0]
        if len(h) < calib:
            return None
        idx = rng.permutation(len(h))
        cal = [h[i] for i in idx[:calib]]
        cid = {id(x) for x in cal}
        Ste = [s for s in Ste if id(s) not in cid]
    
    if tr == te:
        if len(Str) < 20:
            return None
        idx = rng.permutation(len(Str))
        hh = len(Str) // 2
        trs = [Str[i] for i in idx[:hh]]
        tes = [Str[i] for i in idx[hh:]]
        cal = []
    else:
        trs, tes = Str, Ste
    
    if len(trs) < 10 or len(tes) < 10:
        return None
    
    Xtr = np.array([fv(s, m) for s in trs])
    Xte = np.array([fv(s, m) for s in tes])
    ytr = np.array([s['label'] for s in trs])
    yte = np.array([s['label'] for s in tes])
    
    if perm:
        yte = rng.permutation(yte)
    
    if calib > 0 and tr != te:
        Xc = np.array([fv(s, m) for s in cal])
        mu, sd = Xc.mean(0), Xc.std(0) + 1e-9
        Xh = np.array([fv(s, m) for s in trs if s['label'] == 0])
        mt, st = Xh.mean(0), Xh.std(0) + 1e-9
        Xtr = (Xtr - mt) / st
        Xte = (Xte - mu) / sd
        Xhs = (np.array([fv(s, m) for s in cal]) - mu) / sd
        irq_thr = float(np.quantile([s['f']['prov'][0] for s in cal], 0.05))
    else:
        sc = StandardScaler().fit(Xtr)
        Xtr = sc.transform(Xtr)
        Xte = sc.transform(Xte)
        Xhs = sc.transform(np.array([fv(s, m) for s in trs if s['label'] == 0]))
        irq_thr = 0.80
    
    # Final NaN check
    Xtr = np.where(np.isfinite(Xtr), Xtr, 0.0)
    Xte = np.where(np.isfinite(Xte), Xte, 0.0)
    Xhs = np.where(np.isfinite(Xhs), Xhs, 0.0)
    
    mdl = make_pipeline(LogisticRegression(max_iter=2000))
    mdl.fit(Xtr, ytr)
    tau = np.quantile(mdl.predict_proba(Xhs)[:, 1], Q)
    p = mdl.predict_proba(Xte)[:, 1]
    
    if guard:
        pv = np.array([s['f']['prov'] for s in tes])
        p = np.where((pv[:, 0] < irq_thr) | (pv[:, 1] > 0), np.maximum(p, 0.92), p)
    
    if len(np.unique(yte)) < 2:
        return None
    
    auc = roc_auc_score(yte, p)
    tpr = float(((p >= tau) & (yte == 1)).sum() / max(1, (yte == 1).sum()))
    fpr = float(((p >= tau) & (yte == 0)).sum() / max(1, (yte == 0).sum()))
    
    return auc, tpr, fpr

def main():
    import glob, json
    A, K, wl = load()
    S = rows(A, K, wl)
    print(f'sessions={len(S)} linux={sum(s["os"]=="linux" for s in S)} win={sum(s["os"]=="win10" for s in S)}')
    
    print('== guard diagnostics: prov by os/class ==')
    for o in ('linux', 'win10'):
        for lab in (0, 1):
            g = [s['f']['prov'] for s in S if s['os'] == o and s['label'] == lab]
            if not g:
                continue
            g = np.array(g)
            print(f'  {o} label={lab}: irq med={np.median(g[:, 0]):.3f} frac(irq<0.8)={np.mean(g[:, 0]<0.8):.3f} frac(mem>0)={np.mean(g[:, 1]>0):.3f}')
    
    lines = []
    print('== calm: within + cross ==')
    for m in MODES:
        for tr, te in (('linux', 'linux'), ('win10', 'win10'), ('linux', 'win10'), ('win10', 'linux')):
            for cb in ((0,) if tr == te else (0, 8)):
                r = run(S, m, tr, te, 42, cb, False, False, 'calm')
                if r:
                    ln = f'{m:5s} calm calib={cb} {tr:6s}->{te:6s} AUC={r[0]:.4f} TPR={r[1]:.3f} FPR={r[2]:.3f}'
                    lines.append(ln)
                    print('  ' + ln)
    
    print('== stress: within-OS only ==')
    for m in MODES:
        for tr, te in (('linux', 'linux'), ('win10', 'win10')):
            r = run(S, m, tr, te, 42, 0, False, False, 'stress')
            if r:
                ln = f'{m:5s} stress calib=0 {tr:6s}->{te:6s} AUC={r[0]:.4f} TPR={r[1]:.3f} FPR={r[2]:.3f}'
                lines.append(ln)
                print('  ' + ln)
            else:
                print(f'  {m:5s} stress {tr}->{te}: SKIP (insufficient)')
    
    print('== guard per-OS calibrated (cross, calib=8) ==')
    grows = []
    for m in ('K01', 'K01A'):
        for tr, te in (('linux', 'win10'), ('win10', 'linux')):
            rg = run(S, m, tr, te, 42, 8, True, False, 'calm')
            if rg:
                ln = f'{m:5s} +guard(per-OS) {tr}->{te} AUC={rg[0]:.4f} TPR={rg[1]:.3f} FPR={rg[2]:.3f}'
                grows.append(ln)
                print('  ' + ln)
    
    print('== permutation control (K01A cross calm calib=8) ==')
    pr = run(S, 'K01A', 'linux', 'win10', 42, 8, False, True, 'calm')
    pl = f'perm AUC={pr[0]:.4f} (expect ~0.5)'
    print('  ' + pl)
    
    open('paper4/block90_results.md', 'w').write('# Paper 4 block90 results\n\n```\n' + '\n'.join(lines + grows + [pl]) + '\n```\n')
    
    print('== READ THESE ==')
    print('\n'.join(lines[-4:] + grows + [pl]))
    print(f'elapsed={time.time()-T0:.0f}s')

if __name__ == '__main__':
    main()
