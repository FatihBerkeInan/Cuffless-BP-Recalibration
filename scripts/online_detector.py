"""Real-time (causal) insufflation detector, rule fixed before evaluation.

At each ventilator sample t (10-s grid; Primus numerics ~7 s, resampled):
  baseline = median compliance over [t-6 min, t-1 min); now = median over [t-1 min, t]
  same for PIP. Fire if (baseline-now)/baseline > 20% AND PIP_now - PIP_baseline > 3 mbar
  for 2 consecutive samples. Search from opstart-10 min to opstart+60 min; first firing only.
Evaluation against the offline (look-ahead) detector: latency, sensitivity, false alarms in open surgery.
  python online_detector.py load   (download numerics once)
  python online_detector.py eval
"""
import sys, os, numpy as np, pandas as pd, vitaldb
from concurrent.futures import ThreadPoolExecutor

OUT = 'results/online'; os.makedirs(OUT, exist_ok=True)
coh = pd.read_csv('results/full/cohort.csv')
keep = set(pd.read_csv('results/full/H3_cases.csv').caseid)
d = pd.read_csv('data/cases_flags.csv').set_index('caseid')
coh = coh[coh.caseid.isin(keep)].copy(); coh['opstart'] = coh.caseid.map(d.opstart)


def load(cid):
    try:
        x = vitaldb.load_case(int(cid), ['Primus/COMPLIANCE', 'Primus/PIP_MBAR'], 10)
        return pd.DataFrame(dict(caseid=cid, t=np.arange(len(x)) * 10, comp=x[:, 0], pip=x[:, 1]))
    except Exception:
        return None


def detect(c, opstart, drop=.20, prise=3.0, persist=2):
    c = c.set_index('t'); comp = c.comp.where((c.comp > 0) & (c.comp < 200)); pip = c.pip.where((c.pip > 0) & (c.pip < 80))
    base_c = comp.rolling(31, min_periods=15).median().shift(6)     # [t-6min, t-1min)
    now_c = comp.rolling(7, min_periods=4).median()                 # [t-1min, t]
    base_p = pip.rolling(31, min_periods=15).median().shift(6)
    now_p = pip.rolling(7, min_periods=4).median()
    cond = ((base_c - now_c) / base_c > drop) & ((now_p - base_p) > prise)
    run = cond.astype(int).groupby((~cond).cumsum()).cumsum()
    hits = run[(run >= persist) & (run.index >= opstart - 600) & (run.index <= opstart + 3600)]
    return hits.index[0] if len(hits) else np.nan


if __name__ == '__main__':
    if sys.argv[1] == 'load':
        with ThreadPoolExecutor(8) as ex:
            res = [r for r in ex.map(load, coh.caseid) if r is not None]
        pd.concat(res).to_parquet(f'{OUT}/vent_numerics.parquet'); print('loaded', len(res))
    else:
        V = pd.read_parquet(f'{OUT}/vent_numerics.parquet')
        grid = [(.20, 3.0), (.15, 2.0), (.25, 4.0), (.30, 5.0)]   # first = pre-specified rule
        rows = []
        for cid, c in V.groupby('caseid'):
            r = coh[coh.caseid == cid].iloc[0]
            row = dict(caseid=cid, group=r.group, t0=r.t0, opstart=r.opstart)
            for dr, pr in grid:
                row[f'det_{dr}_{pr}'] = detect(c, r.opstart, dr, pr)
            rows.append(row)
        D = pd.DataFrame(rows); D.to_csv(f'{OUT}/online_detections.csv', index=False)
        ins = D.group != 'open'
        lines = []
        for dr, pr in grid:
            k = f'det_{dr}_{pr}'; lat = (D[k] - D.t0)[ins]
            ok = lat.between(-120, 300)
            lines.append(f'rule drop>{dr:.0%} PIP>{pr}: insufflated n={ins.sum()} | fired {D.loc[ins, k].notna().mean():.1%} | '
                         f'within [-2,+5] min of offline event {ok.mean():.1%} | latency median {lat[ok].median()/60:.2f} min '
                         f'(IQR {lat[ok].quantile(.25)/60:.2f}-{lat[ok].quantile(.75)/60:.2f}) | early (<-2 min) {(lat < -120).mean():.1%} | '
                         f'late (>+5 min) {(lat > 300).mean():.1%} || open n={(~ins).sum()}: false alarm {D.loc[~ins, k].notna().mean():.1%}')
        txt = '\n'.join(lines); print(txt); open(f'{OUT}/summary.txt', 'w').write(txt)
