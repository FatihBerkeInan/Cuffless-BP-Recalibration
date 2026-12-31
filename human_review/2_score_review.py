"""Compare the blinded human answers with the detector. Put human_review_answers.csv in this folder first."""
import numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent
a = pd.read_csv(H / 'human_review_answers.csv'); k = pd.read_csv(H / 'answer_key_DO_NOT_OPEN.csv'); m = k.merge(a, on='item', validate='1:1'); assert len(m) == 60 and m.answer.isin(['clear', 'unsure', 'none']).all()
i, o = m[m.kind == 'insufflated'], m[m.kind == 'open']; d = (i.marked_min - i.detected_min).abs(); n = len(i)
print('insufflated operations:', i.answer.value_counts().to_dict()); print('open operations, no insufflation marked: %d of %d' % ((o.answer == 'none').sum(), len(o)))
for w in (1, 2, 5): print('marked within %d min of the detector: %d of %d' % (w, (d <= w).sum(), n))
print('median absolute difference %.1f min; marked - detected median %.1f min' % (d.median(), (i.marked_min - i.detected_min).median()))
m.to_csv(H / 'human_review_scored.csv', index=False)
