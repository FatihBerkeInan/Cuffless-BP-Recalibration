"""C6: cohort-wide characterisation of VitalDB SNUADC/PLETH timing and gain.
Timing: per 30-s window, lag maximising cross-correlation between the first derivatives of band-passed PPG and radial ABP
(search 0-1.5 s). ECG->PPG delay = ECG->ABP PAT (beat files) + PPG-ABP lag. Physiological radial->finger delay is
~0.05-0.15 s, so lag beyond that is device delay. Within-case variability is computed in 'stable' windows
(|SBP change from case median| < 5 mmHg) so that real PAT changes contribute little.
Gain: distribution of raw PPG beat amplitude (auto-gain target), relation to ABP pulse pressure.
"""
import glob, os, numpy as np, pandas as pd, scipy.signal as ss
from concurrent.futures import ProcessPoolExecutor
R = 'results/full'; OUT = 'results/c6'; os.makedirs(OUT, exist_ok=True)
keep = set(pd.read_csv(f'{R}/H3_cases.csv').caseid)
B_, A_ = ss.butter(2, [.5, 8], 'band', fs=100)


def one(cid):
    try:
        w = np.load(f'{R}/wave/{cid}.npz'); p, a = w['ppg'], w['art']
        out = []
        for s in range(0, len(p) - 3000, 3000):
            x, y = p[s:s + 3000], a[s:s + 3000]
            if np.isnan(x).any() or np.isnan(y).any() or np.ptp(x) < 1 or np.ptp(y) < 10: continue
            dx = np.gradient(ss.filtfilt(B_, A_, x)); dy = np.gradient(ss.filtfilt(B_, A_, y))
            dx, dy = (dx - dx.mean()) / dx.std(), (dy - dy.mean()) / dy.std()
            cc = [np.dot(dx[k:], dy[:len(dy) - k]) / (len(dy) - k) for k in range(0, 151)]
            k = int(np.argmax(cc)); out.append((cid, s / 100 - 1200, k / 100, cc[k], np.median(y[ss.find_peaks(y, distance=33)[0]]) if len(ss.find_peaks(y, distance=33)[0]) else np.nan))
        return out
    except Exception:
        return []


if __name__ == '__main__':
    ids = [int(os.path.basename(f)[:-4]) for f in glob.glob(f'{R}/wave/*.npz') if int(os.path.basename(f)[:-4]) in keep]
    with ProcessPoolExecutor(12) as ex:
        L = pd.DataFrame([r for rr in ex.map(one, ids, chunksize=8) for r in rr], columns=['caseid', 't', 'lag', 'cc', 'sbp'])
    L = L[L.cc > 0.5]
    L.to_csv(f'{OUT}/ppg_abp_lag_windows.csv', index=False)
    L['stable'] = (L.sbp - L.groupby('caseid').sbp.transform('median')).abs() < 5
    per = L[L.stable].groupby('caseid').lag.agg(['median', 'std', lambda s: s.quantile(.95) - s.quantile(.05), 'size'])
    per.columns = ['med', 'sd', 'p90range', 'n']; per = per[per.n >= 10]
    B = pd.concat([pd.read_parquet(f'{R}/beats/{c}.parquet', columns=['src', 'pat_abp', 'amp_raw', 'sbp', 'dbp', 't']).assign(caseid=c) for c in per.index])
    pat = B[B.src == 'ecg'].groupby('caseid').pat_abp.median()
    ecg_ppg = (per.med + pat).dropna()
    amp = B[B.src == 'ppg'].amp_raw.dropna()
    txt = '\n'.join([
        f'windows with good PPG-ABP cross-correlation (r>0.5): {len(L)} in {L.caseid.nunique()} cases; per-case analysis on {len(per)} cases with >=10 stable windows',
        f'PPG-ABP lag (per-case median): median {per.med.median()*1000:.0f} ms, IQR {per.med.quantile(.25)*1000:.0f}-{per.med.quantile(.75)*1000:.0f} ms, range {per.med.min()*1000:.0f}-{per.med.max()*1000:.0f}',
        f'ECG->ABP PAT (per-case median): {pat.median()*1000:.0f} ms; implied ECG->PPG delay: median {ecg_ppg.median()*1000:.0f} ms (IQR {ecg_ppg.quantile(.25)*1000:.0f}-{ecg_ppg.quantile(.75)*1000:.0f})',
        f'within-case SD of lag in stable windows: median {per.sd.median()*1000:.0f} ms (IQR {per.sd.quantile(.25)*1000:.0f}-{per.sd.quantile(.75)*1000:.0f}); '
        f'5-95% within-case range: median {per.p90range.median()*1000:.0f} ms; cases with SD > 20 ms: {(per.sd > .02).mean():.0%}',
        f'raw PPG beat amplitude (all beats): median {amp.median():.1f}, IQR {amp.quantile(.25):.1f}-{amp.quantile(.75):.1f}; share of beats within 34-42 units: {amp.between(34, 42).mean():.0%}',
    ])
    # amplitude vs pulse pressure: within-case correlation of 30-s medians
    b = B.copy(); b['bin'] = (b.t // 30) * 30
    pa = b[b.src == 'ppg'].groupby(['caseid', 'bin']).amp_raw.median(); pp = b[b.src == 'ecg'].assign(pp=lambda d: d.sbp - d.dbp).groupby(['caseid', 'bin']).pp.median()
    J = pd.concat([pa, pp], axis=1).dropna()
    rc = J.groupby(level=0).apply(lambda d: d.amp_raw.corr(d.pp) if len(d) > 20 and d.amp_raw.std() > 0 else np.nan).dropna()
    txt += f'\nwithin-case correlation of PPG amplitude with ABP pulse pressure (30-s bins): median r = {rc.median():.2f} (IQR {rc.quantile(.25):.2f}-{rc.quantile(.75):.2f})'
    print(txt); open(f'{OUT}/summary.txt', 'w').write(txt); per.to_csv(f'{OUT}/per_case_lag.csv')
