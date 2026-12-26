import sys
code = open('paper4/block90.py').read()

old_sf = """def sf(lg,iv):
    q=np.percentile(lg,[10,25,50,75,90]); sg=(q[3]-q[1])/1.349+1e-9
    cv=float(iv.std()/max(iv.mean(),1e-9)); sk=float(skew(lg)); ku=float(kurtosis(lg))"""

new_sf = """def sf(lg,iv):
    q=np.percentile(lg,[10,25,50,75,90]); sg=(q[3]-q[1])/1.349+1e-9
    std_iv=iv.std(); mean_iv=iv.mean()
    cv=float(std_iv/max(mean_iv,1e-9)) if mean_iv>1e-12 else 0.0
    # Robust skew/kurtosis: fallback to 0 if variance too small
    std_lg=lg.std()
    if std_lg<1e-6:
        sk=0.0; ku=0.0
    else:
        z=(lg-lg.mean())/std_lg
        sk=float(np.mean(z**3)); ku=float(np.mean(z**4))-3.0
    # Sanitize NaN/Inf
    if not np.isfinite(sk): sk=0.0
    if not np.isfinite(ku): ku=0.0"""

code = code.replace(old_sf, new_sf)
open('paper4/block90.py','w').write(code)
print('fixed sf() to handle degenerate intervals')
