"""Figure S1: flow of operations (counts from the first-stage logs and results/timing/cohort_flow.csv)."""
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'Arial', 'svg.fonttype': 'none', 'pdf.fonttype': 42}); O = Path(__file__).resolve().parents[1] / 'figures'; O.mkdir(exist_ok=True)
f, a = plt.subplots(figsize=(6.85, 7.9)); a.set(xlim=(1, 102.5), ylim=(0, 100)); a.axis('off'); K, G = '#000000', '#555555'
def box(x, y, w, h, t, ec=K, fc='white', fs=8.2, b=False): a.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle='square,pad=0', ec=ec, fc=fc, lw=1.1)); a.text(x + w / 2, y, t, ha='center', va='center', fontsize=fs, color=K, fontweight='bold' if b else 'normal', linespacing=1.25)
ar = lambda x, y, u, v: a.annotate('', (u, v), (x, y), arrowprops=dict(arrowstyle='-|>', color=G, lw=1.1, shrinkA=0, shrinkB=0))
def col(x0, color, tint, steps):
    W, y, last = 27, 88, None
    for t, ex, hi in steps:
        if last is not None:
            ar(x0 + W / 2, last - 3.4, x0 + W / 2, y + 3.4)
        box(x0, y, W, 6.8, t, color, tint if hi else 'white', b=hi); last = y
        if ex: m = y - 5.75; a.plot([x0 + W / 2, x0 + W + 1.6], [m, m], color=G, lw=1.1); box(x0 + W + 1.6, m, 20.4, 5.4, ex, '#8a8a8a', 'white', 7.4)
        y -= 11.5
box(28, 97, 44, 5, 'VitalDB: 6,388 non-cardiac operations', b=True, fs=9)
for x in (15.5, 66.5): a.plot([50, 50, x], [94.5, 93, 93], color=G, lw=1.1); ar(x, 93, x, 91.4)
col(2, '#000000', '#e6e6e6', [('Laparoscopic or robotic, all\nsignals available, n = 1,984', '981 not abdominal\nor pelvic', 0), ('Abdominal or pelvic\nn = 1,003', '172 insufflation\nnot detected', 0), ('Insufflation detected\nn = 831', '18 event < 20 min\nafter recording start', 0), ('Sufficient recording\nn = 813', '50 used in pilot', 0), ('Study cohort, n = 763\n(59 robotic)', '19 window outside\nrecord; 34 no valid bin', 0), ('Valid bins\nn = 710', '39 too few calibration\nor late bins', 0), ('First-stage analysis\nn = 671 (52 robotic)', '494 without suitable\nrecorded cuffs', 1), ('Recorded-cuff analysis\nn = 177 (12 robotic)', None, 1)])
col(53, '#000000', '#e6e6e6', [('Open surgery, all signals\navailable, n = 1,427', '214 not abdominal or\nexcluded type', 0), ('Abdominal, pseudo-event\nassigned, n = 1,213', '58 too little recording\naround event', 0), ('Sufficient recording\nn = 1,155', '24 used in pilot', 0), ('Study cohort\nn = 1,131', '111 no valid 30-s bin', 0), ('Valid bins\nn = 1,020', '31 too few calibration\nor late bins', 0), ('First-stage analysis\nn = 989', '761 without suitable\nrecorded cuffs', 1), ('Recorded-cuff analysis\nn = 228', None, 1)])
box(53, 7.5, 49, 7, 'Development set (other patients): 1,464\noperations; 71 without usable windows; 1,185 for\ntraining and 208 for validation', K, 'white', 8)
for e in ('png', 'pdf', 'svg'): f.savefig(O / f'FigS1.{e}', dpi=300, bbox_inches='tight', pad_inches=.04)
