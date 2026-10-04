"""Detect pneumoperitoneum onset (insufflation) and end (desufflation) from ventilator numerics.
Rule: largest sustained compliance drop (median 5 min after vs 5 min before) within
[opstart-10, opstart+60] min; desufflation = largest sustained rise in last part of surgery."""
import pandas as pd, numpy as np, vitaldb
from concurrent.futures import ThreadPoolExecutor
d = pd.read_csv('data/cases_flags.csv')
NONAB = ['Thyroid']
cand = d[d.full & (d.approach.isin(['Robotic', 'Videoscopic'])) & ~d.optype.isin(NONAB)
         & ~d.opname.str.contains('Lung|lobectomy|segment|wedge|Metastasectomy|Thymectomy|thyroid|Mediastin', case=False, regex=True)]
DT = 10; W = 30  # 10 s samples, 5-min windows

def step(x, i):
    return np.nanmedian(x[i:i + W]) - np.nanmedian(x[i - W:i])

def detect(cid):
    row = d[d.caseid == cid].iloc[0]
    try:
        x = vitaldb.load_case(int(cid), ['Primus/COMPLIANCE', 'Primus/PIP_MBAR'], DT)
    except Exception as e:
        return dict(caseid=cid, err=str(e))
    c, p = x[:, 0].astype(float), x[:, 1].astype(float)
    c[(c <= 0) | (c > 200)] = np.nan
    n = len(c); os_, oe = int(row.opstart / DT), int(row.opend / DT)
    def scan(lo, hi, sign):
        best, bi = 0, None
        for i in range(max(lo, W), min(hi, n - W)):
            s = step(c, i) * sign
            if np.isfinite(s) and s > best: best, bi = s, i
        return best, bi
    ins, ii = scan(os_ - 60, os_ + 360, -1)
    des, di = scan(int(os_ + 0.6 * (oe - os_)), oe + 30, +1)
    pre = np.nanmedian(c[ii - W:ii]) if ii else np.nan
    return dict(caseid=cid, approach=row.approach, opname=row.opname, position=row.position,
                ins_t=ii * DT if ii else np.nan, ins_drop=ins, ins_rel=ins / pre if ii else np.nan,
                pip_rise=step(p, ii) if ii else np.nan, des_t=di * DT if di else np.nan, des_rise=des,
                opstart=row.opstart, opend=row.opend)

with ThreadPoolExecutor(8) as ex:
    res = pd.DataFrame(list(ex.map(detect, cand.caseid)))
res.to_csv('results/feasibility/insufflation_detect.csv', index=False)
res['ok'] = (res.ins_rel > 0.2) & (res.pip_rise > 3)
print(len(res), 'candidate cases')
print(res.groupby('approach').agg(n=('ok', 'size'), detected=('ok', 'sum'), med_rel_drop=('ins_rel', 'median'), med_pip=('pip_rise', 'median')))
print(res[res.approach == 'Robotic'].groupby('opname').ok.agg(['size', 'sum']).sort_values('size', ascending=False).head(10))
