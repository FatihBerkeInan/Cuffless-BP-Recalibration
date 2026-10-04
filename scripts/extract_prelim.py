"""Preliminary feature extraction around insufflation (or pseudo-event in open surgery).

Per case: load ECG II, PLETH, ART at 250 Hz for [event-20 min, event+30 min].
PPG beats are segmented on the PPG itself (ECG->PPG timing is unusable in VitalDB: ~400 ms
drifting device delay), and only gain-invariant shape features are kept as primary features
(Solar8000 pleth output is auto-gained). Outputs one parquet of beat-level rows per case.
"""
import sys, os, numpy as np, pandas as pd, vitaldb, scipy.signal as ss
from concurrent.futures import ProcessPoolExecutor

FS = 250
PRE, POST = 20 * 60, 30 * 60
OUT = 'results/prelim/beats'


def bp(x, lo, hi):
    b, a = ss.butter(2, [lo, hi], 'band', fs=FS)
    return ss.filtfilt(b, a, x)


def ppg_beats(p):
    """Return list of (foot, peak, next_foot) indices from a band-passed PPG."""
    pk, _ = ss.find_peaks(p, distance=int(.33 * FS), prominence=np.nanpercentile(np.abs(p), 90) * .3)
    feet = []
    for i in range(1, len(pk)):
        j = pk[i - 1] + np.argmin(p[pk[i - 1]:pk[i]])
        feet.append(j)
    return [(feet[i], pk[i + 1], feet[i + 1]) for i in range(len(feet) - 1) if feet[i] < pk[i + 1] < feet[i + 1]]


def shape_features(seg, raw_seg):
    n = len(seg); T = n / FS
    y = (seg - seg.min()) / (np.ptp(seg) + 1e-9)
    k = int(np.argmax(y))
    above50 = np.where(y >= .5)[0]; above25 = np.where(y >= .25)[0]
    d1 = np.gradient(y); d2 = np.gradient(d1)
    a_i = int(np.argmax(d2[:max(k, 2)]))                  # APG 'a' wave: max of 2nd derivative in upstroke
    a = d2[a_i]
    b = d2[a_i:max(k, a_i + 2)].min()                     # 'b' wave: following minimum
    dia = y[k:]
    return dict(T=T, rt=k / FS, rt_ratio=k / n, w50=len(above50) / FS / T, w25=len(above25) / FS / T,
                sys_area=y[:k + 1].sum() / (y.sum() + 1e-9), dia_decay=dia[len(dia) // 2] if len(dia) > 4 else np.nan,
                skew=pd.Series(y).skew(), b_a=b / (a + 1e-9), amp_raw=np.ptp(raw_seg))


def one(args):
    cid, t0, group = args
    fn = f'{OUT}/{cid}.parquet'
    if os.path.exists(fn):
        return cid, 'cached'
    try:
        x = vitaldb.load_case(int(cid), ['SNUADC/ECG_II', 'SNUADC/PLETH', 'SNUADC/ART'], 1 / FS)
        a, b = int((t0 - PRE) * FS), int((t0 + POST) * FS)
        if a < 0 or b > len(x):
            return cid, 'window out of range'
        x = x[a:b]
        ecg, ppg, art = (pd.Series(x[:, k]).interpolate(limit=FS // 5).values for k in range(3))
        rows = []
        # --- PPG beats (gain-invariant shape) ---
        ok = np.isfinite(ppg)
        pf = bp(np.nan_to_num(ppg), .5, 10)
        for f0, pk_, f1 in ppg_beats(pf):
            if not ok[f0:f1].all() or not (.33 * FS < f1 - f0 < 1.7 * FS):
                continue
            r = shape_features(pf[f0:f1], ppg[f0:f1]); r.update(src='ppg', t=f0 / FS - PRE)
            rows.append(r)
        # --- ECG R-peaks (HR / HRV) and ABP per beat incl. ECG->ABP PAT ---
        e = bp(np.nan_to_num(ecg), 5, 25)
        rp, _ = ss.find_peaks(e, distance=int(.33 * FS), height=np.nanpercentile(e, 98) * .4)
        ga = bp(np.nan_to_num(art), .5, 10); dga = np.gradient(ga)
        for i in range(len(rp) - 1):
            s, f = rp[i], rp[i + 1]
            seg = art[s:f]
            if not np.isfinite(seg).all() or not (.33 * FS < f - s < 1.7 * FS):
                continue
            m = s + int(.04 * FS) + int(np.argmax(dga[s + int(.04 * FS):min(s + int(.45 * FS), f)]))
            j = max(s, m - int(.15 * FS)); m = j + int(np.argmin(art[j:m + 1]))
            rows.append(dict(src='ecg', t=s / FS - PRE, rr=(f - s) / FS, sbp=seg.max(), dbp=seg.min(),
                             map=seg.mean(), pat_abp=(m - s) / FS))
        df = pd.DataFrame(rows); df['caseid'] = cid; df['group'] = group
        df.to_parquet(fn)
        return cid, len(df)
    except Exception as ex:
        return cid, f'error {ex}'


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    jobs = pd.read_csv('results/prelim/cohort_prelim.csv')
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as ex:
        for cid, msg in ex.map(one, zip(jobs.caseid, jobs.t0, jobs.group)):
            print(cid, msg, flush=True)
