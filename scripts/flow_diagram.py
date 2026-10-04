"""Fig. S1/flow: STROBE-style participant flow."""
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
INK, MUTED, EDGE, FILL, EXF = '#1a1a19', '#6b6a63', '#9a998f', '#ffffff', '#f3f2ec'
fig, ax = plt.subplots(figsize=(7.5, 8.6)); ax.set_xlim(0, 124); ax.set_ylim(0, 112); ax.axis('off')

def box(x, y, w, h, text, fill=FILL, bold=False, size=6.4):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.25,rounding_size=0.8', fc=fill, ec=EDGE, lw=.8))
    ax.text(x, y, text, ha='center', va='center', fontsize=size, color=INK, weight='bold' if bold else 'normal', linespacing=1.25)

def arrow(x0, y0, x1, y1):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=.8, mutation_scale=7, shrinkA=0, shrinkB=0))

box(49, 108, 50, 5, 'VitalDB: 6,388 non-cardiac surgical cases', bold=True)
# columns
cols = {'ins': 19, 'open': 79}
W, H, XW = 34, 7.4, 24
steps = {
 'ins': [('Laparoscopic or robotic with ECG,\nPPG, arterial line, ventilator data\nn = 1,984', '981 non-abdominal\n(thoracic, thyroid, other)'),
         ('Abdominal / pelvic\nn = 1,003', '172 no insufflation\ndetected'),
         ('Insufflation detected\nn = 831', '18 event < 20 min after\nrecording start'),
         ('n = 813', '50 used in pilot'),
         ('Confirmatory insufflated\ncohort, n = 763\n(59 robotic, 704 lap.)', '19 window outside\nrecording\n34 no valid 30-s bin'),
         ('With valid bins\nn = 710', '39 < 10 calibration or\n< 5 late bins'),
         ('Primary analysis (H3)\nn = 671\n(52 robotic, 619 lap.)', '22 no valid bin\nat +3 min'),
         ('Recalibration analysis (H3b)\nn = 649', None)],
 'open': [('Open surgery with ECG,\nPPG, arterial line, ventilator data\nn = 1,427', '214 non-abdominal or\nexcluded operation type'),
          ('Abdominal, pseudo-event\nassigned\nn = 1,213', '58 < 20 min before or\n< 30 min after event'),
          ('', None),
          ('n = 1,155', '24 used in pilot'),
          ('Confirmatory open cohort\nn = 1,131', '111 no valid 30-s bin'),
          ('With valid bins\nn = 1,020', '31 < 10 calibration or\n< 5 late bins'),
          ('Primary analysis (H3)\nn = 989', None)],
}
ys = [99, 87, 75, 63, 51, 39, 27, 15]
for k, x in cols.items():
    ax.plot([49, 49], [105.5, 104], color=MUTED, lw=.8); ax.plot([cols['ins'], cols['open']], [104, 104], color=MUTED, lw=.8)
    arrow(x, 104, x, ys[0] + H / 2 + .3)
    prev = None
    for i, (main, exc) in enumerate(steps[k]):
        if not main:
            continue
        y = ys[i]
        final = i >= 6
        box(x, y, W, H, main, bold=final)
        if prev is not None:
            arrow(x, prev - H / 2 - .3, x, y + H / 2 + .3)
        prev = y
        if exc:
            ey = (y + ys[i + 1]) / 2 if i + 1 < len(ys) else y
            ex = x + W / 2 + 2 + XW / 2 - 1
            ax.plot([x, ex - XW / 2], [ey, ey], color=MUTED, lw=.8)
            box(ex, ey, XW - 2, 6.4, exc, fill=EXF, size=5.9)
# development set
box(62, 4, 112, 5.8, 'Model-development set (no shared patients): 1,464 cases with PPG and arterial line\n71 without usable windows  ->  1,393 cases (1,185 train / 208 validation by patient)', fill=EXF, size=6.6)
fig.savefig('figures/figS_flow.pdf', bbox_inches='tight'); fig.savefig('figures/figS_flow.png', dpi=200, bbox_inches='tight')
