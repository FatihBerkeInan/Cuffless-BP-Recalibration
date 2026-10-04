"""Download the VitalDB case and track lists and build data/cases_flags.csv (per-case signal availability).
Usage: python scripts/fetch_data.py            (downloads from api.vitaldb.net)
       python scripts/fetch_data.py --local    (rebuilds flags from existing data/cases.csv and data/trks.csv)"""
import os, sys
import pandas as pd

os.makedirs('data', exist_ok=True)
if '--local' not in sys.argv:
    pd.read_csv('https://api.vitaldb.net/cases').to_csv('data/cases.csv', index=False, encoding='utf-8-sig')
    pd.read_csv('https://api.vitaldb.net/trks').to_csv('data/trks.csv', index=False, encoding='utf-8-sig')

d = pd.read_csv('data/cases.csv', encoding='utf-8-sig')
t = pd.read_csv('data/trks.csv', encoding='utf-8-sig')
has = lambda n: set(t.caseid[t.tname == n])
ecg, ppg, art = has('SNUADC/ECG_II'), has('SNUADC/PLETH'), has('SNUADC/ART')
resp = has('Primus/COMPLIANCE') | has('Primus/PIP_MBAR')
co2 = has('Primus/ETCO2') | has('Solar8000/ETCO2')
d['ecg'] = d.caseid.isin(ecg); d['ppg'] = d.caseid.isin(ppg); d['art'] = d.caseid.isin(art)
d['resp'] = d.caseid.isin(resp & co2)
d['full'] = d.ecg & d.ppg & d.art & d.resp
d['noninv'] = d.ecg & d.ppg & d.resp
d.to_csv('data/cases_flags.csv', index=False)
print(len(d), 'cases;', int(d.full.sum()), 'with ECG, PPG, arterial line and ventilator data')
