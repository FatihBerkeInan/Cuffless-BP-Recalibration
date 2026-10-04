"""Feasibility: beat-to-beat pulse arrival time (ECG R -> PPG foot) and ABP around insufflation, one case."""
import sys, numpy as np, pandas as pd, vitaldb, scipy.signal as ss, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
cid = int(sys.argv[1]); t0 = float(sys.argv[2])  # insufflation time (s)
FS = 500; span = 20 * 60
x = vitaldb.load_case(cid, ['SNUADC/ECG_II', 'SNUADC/PLETH', 'SNUADC/ART'], 1 / FS)
a, b = int((t0 - span) * FS), int((t0 + span) * FS)
ecg, ppg, art = (pd.Series(x[a:b, k]).interpolate(limit=50).fillna(0).values for k in range(3))
bb, aa = ss.butter(2, [5, 25], 'band', fs=FS); e = ss.filtfilt(bb, aa, ecg)
r, _ = ss.find_peaks(e, distance=int(.33 * FS), height=np.percentile(e, 98) * .4)
bb, aa = ss.butter(2, [.5, 8], 'band', fs=FS); p = ss.filtfilt(bb, aa, ppg)
dp = np.gradient(p); dap = np.gradient(ss.filtfilt(bb, aa, art))
rows = []
for i in range(len(r) - 1):
    s, f = r[i] + int(.10 * FS), min(r[i] + int(.70 * FS), r[i + 1] + int(.1 * FS))
    if f - s < 20: continue
    k = s + np.argmax(dp[s:f])                       # max-slope point of PPG upstroke
    j = max(s, k - int(.2 * FS)); k = j + np.argmin(p[j:k + 1])    # foot = trough before upstroke
    s2, f2 = r[i] + int(.05 * FS), min(r[i] + int(.5 * FS), r[i + 1])
    m = s2 + np.argmax(dap[s2:f2]); j2 = max(s2, m - int(.15 * FS)); m = j2 + np.argmin(art[j2:m + 1])  # ABP foot
    seg = art[r[i]:r[i + 1]]
    rows.append(dict(t=(a + r[i]) / FS - t0, pat=(k - r[i]) / FS * 1000, apat=(m - r[i]) / FS * 1000, sbp=seg.max(), dbp=seg.min(),
                     ppga=p[r[i]:r[i + 1]].ptp(), hr=60 * FS / (r[i + 1] - r[i])))
df = pd.DataFrame(rows)
df = df[(df.pat > 100) & (df.pat < 600) & (df.sbp < 250) & (df.dbp > 20) & (df.hr.between(35, 150))]
df['m'] = (df.t // 30) * 30; g = df.groupby('m').median()
fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
for axi, k in zip(ax, ['pat', 'sbp', 'ppga', 'hr']):
    axi.plot(g.index / 60, g[k]); axi.set_ylabel(k); axi.axvline(0, color='k', ls='--')
ax[-1].set_xlabel('min from detected insufflation'); ax[0].set_title(f'case {cid}: {len(df)} valid beats')
plt.tight_layout(); plt.savefig(f'results/feasibility/pat_probe_{cid}.png', dpi=80)
pre, post = df[df.t.between(-600, -60)], df[df.t.between(120, 600)]
df['lag'] = df.pat - df.apat; gl = df.groupby('m').lag.median()
print(f"30s-median lag SD {gl.std():.0f} ms, range {gl.min():.0f}-{gl.max():.0f}; beat lag autocorr {df.lag.autocorr():.2f}")
print(f"ABP-PAT {df.apat.median():.0f} ms; PPG-ABP lag {df.lag.median():.0f} ms (IQR {df.lag.quantile(.25):.0f}-{df.lag.quantile(.75):.0f}); "
      f"ABP-PAT {pre.apat.median():.0f}->{post.apat.median():.0f}; corr(ABP-PAT,SBP)={g.apat.corr(g.sbp):.2f}")
print(f"valid beats {len(df)}; PPG-PAT {pre.pat.median():.0f}->{post.pat.median():.0f} ms; SBP {pre.sbp.median():.0f}->{post.sbp.median():.0f}; "
      f"PPGamp ratio {post.ppga.median()/pre.ppga.median():.2f}; corr(PPG-PAT,SBP)={g.pat.corr(g.sbp):.2f}")
