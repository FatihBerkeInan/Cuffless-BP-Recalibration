"""Confirmatory cohorts (ANALYSIS_PLAN §1-2) and the disjoint model-development set."""
import pandas as pd, numpy as np
d = pd.read_csv('data/cases_flags.csv')
r = pd.read_csv('results/feasibility/insufflation_detect.csv')
pilot = set(pd.read_csv('results/prelim/cohort_prelim.csv').caseid)
ABD = ['General surgery', 'Urology', 'Gynecology']; EXC = 'Biopsy|Excision|sympath|Thoracic'
abd = d.department.isin(ABD) & ~d.opname.str.contains(EXC, case=False)

r = r.merge(d[['caseid', 'department']], on='caseid')
r = r[r.department.isin(ABD) & ~r.opname.str.contains(EXC, case=False)]
r['det'] = (r.ins_rel > .2) & (r.pip_rise > 3) & (r.ins_t >= r.opstart - 300)
r['det_strict'] = (r.ins_rel > .3) & (r.pip_rise > 5) & (r.ins_t >= r.opstart - 300)
flow = {'insuff_candidates': len(r), 'detected': int(r.det.sum())}
ins = r[r.det & (r.ins_t >= 1200)]
flow['event>=20min'] = len(ins)
ins = ins[~ins.caseid.isin(pilot)]; flow['minus_pilot'] = len(ins)
lag = (ins.ins_t - ins.opstart).values

op = d[d.full & (d.approach == 'Open') & abd].copy(); flow['open_candidates'] = len(op)
rng = np.random.default_rng(1); op['t0'] = op.opstart + rng.choice(lag, len(op))
op = op[(op.t0 >= 1200) & (op.opend - op.t0 >= 1800)]; flow['open_window_ok'] = len(op)
op = op[~op.caseid.isin(pilot)]; flow['open_minus_pilot'] = len(op)

coh = pd.concat([
    pd.DataFrame(dict(caseid=ins.caseid, t0=ins.ins_t, group=np.where(ins.approach == 'Robotic', 'robotic', 'lap'),
                      dose=ins.ins_rel, pip=ins.pip_rise, strict=ins.det_strict)),
    pd.DataFrame(dict(caseid=op.caseid, t0=op.t0, group='open', dose=0.0, pip=0.0, strict=True))])
coh = coh.merge(d[['caseid', 'subjectid', 'age', 'sex', 'bmi', 'asa', 'department', 'opname', 'position']], on='caseid')
coh.to_csv('results/full/cohort.csv', index=False)

# development set: PPG+ART, not in cohorts, not pilot, and no shared subject with cohorts
t = pd.read_csv('data/trks.csv', encoding='utf-8-sig')
has = lambda n: set(t.caseid[t.tname == n])
dev = d[d.caseid.isin(has('SNUADC/PLETH') & has('SNUADC/ART'))]
dev = dev[~dev.caseid.isin(set(coh.caseid) | pilot) & ~dev.subjectid.isin(set(coh.subjectid))]
subj = dev.subjectid.unique(); rng = np.random.default_rng(2); val = set(rng.choice(subj, int(.15 * len(subj)), replace=False))
dev = dev[['caseid', 'subjectid', 'opstart', 'opend']].assign(split=lambda x: np.where(x.subjectid.isin(val), 'val', 'train'))
dev.to_csv('results/full/devset.csv', index=False)
flow['dev_cases'] = len(dev); flow['dev_train'] = int((dev.split == 'train').sum())
print(flow); print(coh.group.value_counts())
pd.Series(flow).to_csv('results/full/flow_counts.csv')
