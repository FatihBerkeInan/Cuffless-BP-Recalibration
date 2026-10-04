"""Full extraction.
  python extract_full.py cohort N   -> per-case beats parquet + 100 Hz PPG/ABP window npz + vasoactive flags
  python extract_full.py dev N      -> per-case 10-s PPG training windows with ABP SBP labels
"""
import sys, os, numpy as np, pandas as pd, vitaldb, scipy.signal as ss
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from extract_prelim import FS, PRE, POST, bp, ppg_beats, shape_features

VASO = [f'Orchestra/{k}_RATE' for k in ['PHEN', 'NEPI', 'EPI', 'DOPA', 'DOBU', 'VASO']]
W = 1000  # 10 s at 100 Hz


def abp_beats(art, fs):
    """Beat SBP/DBP from a raw ABP trace (peak/trough pairs)."""
    g = pd.Series(art).interpolate(limit=fs // 5).values
    if np.isfinite(g).sum() < fs * 600:
        return np.array([]), np.array([]), np.array([])
    pk, _ = ss.find_peaks(np.nan_to_num(g), distance=int(.33 * fs), prominence=10)
    t, s, dd = [], [], []
    for i in range(1, len(pk)):
        seg = g[pk[i - 1]:pk[i]]
        if np.isnan(seg).any():
            continue
        t.append(pk[i]); s.append(g[pk[i]]); dd.append(seg.min())
    return np.array(t), np.array(s), np.array(dd)


def cohort_case(args):
    cid, t0, group = args
    fn = f'results/full/beats/{cid}.parquet'
    if os.path.exists(fn):
        return cid, 'cached'
    try:
        WT = ['SNUADC/ECG_II', 'SNUADC/PLETH', 'SNUADC/ART']
        vf = vitaldb.VitalFile(f'{vitaldb.dataset.api_url}/{vitaldb.dataset.DATASET_VERSION}/{int(cid)}.vital', WT + VASO)  # one download
        x = vf.to_numpy(WT, 1 / FS)
        a, b = int((t0 - PRE) * FS), int((t0 + POST) * FS)
        if a < 0 or b > len(x):
            return cid, 'window out of range'
        x = x[a:b]
        ecg, ppg, art = (pd.Series(x[:, k]).interpolate(limit=FS // 5).values for k in range(3))
        rows = []
        ok = np.isfinite(ppg); pf = bp(np.nan_to_num(ppg), .5, 10)
        for f0, pk_, f1 in ppg_beats(pf):
            if not ok[f0:f1].all() or not (.33 * FS < f1 - f0 < 1.7 * FS):
                continue
            r = shape_features(pf[f0:f1], ppg[f0:f1]); r.update(src='ppg', t=f0 / FS - PRE); rows.append(r)
        e = bp(np.nan_to_num(ecg), 5, 25)
        rp, _ = ss.find_peaks(e, distance=int(.33 * FS), height=np.nanpercentile(e, 98) * .4)
        ga = bp(np.nan_to_num(art), .5, 10); dga = np.gradient(ga)
        for i in range(len(rp) - 1):
            s, f = rp[i], rp[i + 1]; seg = art[s:f]
            if not np.isfinite(seg).all() or not (.33 * FS < f - s < 1.7 * FS):
                continue
            m = s + int(.04 * FS) + int(np.argmax(dga[s + int(.04 * FS):min(s + int(.45 * FS), f)]))
            j = max(s, m - int(.15 * FS)); m = j + int(np.argmin(art[j:m + 1]))
            rows.append(dict(src='ecg', t=s / FS - PRE, rr=(f - s) / FS, sbp=seg.max(), dbp=seg.min(), map=seg.mean(), pat_abp=(m - s) / FS))
        df = pd.DataFrame(rows); df['caseid'] = cid; df['group'] = group
        # 100 Hz PPG and ABP for the CNN models
        ppg100 = ss.resample_poly(np.nan_to_num(ppg), 2, 5).astype(np.float32)
        art100 = ss.resample_poly(np.nan_to_num(art), 2, 5).astype(np.float32)
        ppg100[ss.resample_poly(np.isnan(ppg).astype(float), 2, 5) > .01] = np.nan
        art100[ss.resample_poly(np.isnan(art).astype(float), 2, 5) > .01] = np.nan
        # vasoactive infusions (10 s), active in [-15, +15] min
        v = vf.to_numpy(VASO, 10)
        lo, hi = int((t0 - 900) / 10), int((t0 + 900) / 10)
        vaso = bool(np.nansum(np.abs(v[lo:hi])) > 0) if v is not None and v.size else False
        np.savez_compressed(f'results/full/wave/{cid}.npz', ppg=ppg100, art=art100, vaso=vaso)
        df.to_parquet(fn)
        return cid, len(df)
    except Exception as ex:
        return cid, f'error {ex}'


def dev_case(args, outdir='results/full/dev', with_map=False):
    cid, opstart, opend, split = args
    fn = f'{outdir}/{cid}.npz'
    if os.path.exists(fn):
        return cid, 'cached'
    try:
        x = vitaldb.load_case(int(cid), ['SNUADC/PLETH', 'SNUADC/ART'], 1 / 100)
        ppg, art = x[:, 0], x[:, 1]
        bt, bs, bd = abp_beats(art, 100)
        if len(bt) < 100:
            return cid, 'no abp beats'
        lo, hi = int(max(opstart - 1800, 0) * 100), int(min(opend + 600, len(ppg) / 100) * 100) - W
        rng = np.random.default_rng(int(cid))
        X, Y, T = [], [], []
        for s in rng.integers(lo, max(hi, lo + 1), 200):
            p = ppg[s:s + W]
            if np.isnan(p).any() or np.ptp(p) < 1:
                continue
            m = (bt >= s) & (bt < s + W)
            if m.sum() < 5:
                continue
            sbp, dbp = np.median(bs[m]), np.median(bd[m])
            if not (50 <= sbp <= 230 and 20 <= dbp <= 150 and sbp - dbp > 15) or np.std(bs[m]) > 15:
                continue
            X.append(p.astype(np.float32)); Y.append(np.nanmean(art[s:s + W]) if with_map else sbp); T.append(s / 100)
            if len(X) >= 60:
                break
        if len(X) < 10:
            return cid, 'too few windows'
        np.savez_compressed(fn, X=np.stack(X), y=np.array(Y, np.float32), t=np.array(T), split=split)
        return cid, len(X)
    except Exception as ex:
        return cid, f'error {ex}'


if __name__ == '__main__':
    mode, n = sys.argv[1], int(sys.argv[2])
    if mode == 'cohort':
        for dd in ['beats', 'wave']: os.makedirs(f'results/full/{dd}', exist_ok=True)
        c = pd.read_csv('results/full/cohort.csv'); jobs = list(zip(c.caseid, c.t0, c.group)); fn = cohort_case
    elif mode == 'devmap':
        os.makedirs('results/full/dev_map', exist_ok=True)
        from functools import partial
        c = pd.read_csv('results/full/devset.csv'); jobs = list(zip(c.caseid, c.opstart, c.opend, c.split))
        fn = partial(dev_case, outdir='results/full/dev_map', with_map=True)
    else:
        os.makedirs('results/full/dev', exist_ok=True)
        c = pd.read_csv('results/full/devset.csv'); jobs = list(zip(c.caseid, c.opstart, c.opend, c.split)); fn = dev_case
    with ProcessPoolExecutor(n) as ex:
        for cid, msg in ex.map(fn, jobs, chunksize=1):
            print(cid, msg, flush=True)
