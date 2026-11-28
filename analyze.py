"""analyze.py -- mean +/- SD tables, LaTeX rows and IEEE-width figures from eval_logs.csv.
Needs only numpy + matplotlib (already in requirements.txt).   Usage: python analyze.py [eval_logs.csv]
"""
import sys
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PATH = sys.argv[1] if len(sys.argv) > 1 else 'eval_logs.csv'
ORDER = ['E1', 'E2', 'A1', 'A2', 'A3', 'A4', 'A5']
LABEL = {'E1': 'E1\nstandard', 'E2': 'E2\nBD mix', 'A1': 'A1\ndensity', 'A2': 'A2\nclasses',
         'A3': 'A3\naggr.', 'A4': 'A4\nped.', 'A5': 'A5\nspeed'}
NUM = ['collision', 'timesteps', 'total_reward', 'speed_kmh', 'waypoint_dist_m', 'dist_m', 'low_ttc_pct', 'freeze_pct']

rows = [r for r in csv.DictReader(open(PATH)) if r['valid'] == '1']
data = {}
for r in rows:
    d = data.setdefault(r['cond'], {k: [] for k in NUM})
    for k in NUM:
        d[k].append(float(r[k]))
conds = [c for c in ORDER if c in data]
if not conds:
    sys.exit('no valid rows found')


def ms(c, k, nd=2):
    x = np.array(data[c][k])
    return f'{x.mean():.{nd}f}$\\pm${x.std(ddof=1) if len(x) > 1 else 0:.{nd}f}'


# ---- summary CSV --------------------------------------------------------------------------------
with open('summary_table.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['cond', 'n'] + [f'{k}_{s}' for k in NUM for s in ('mean', 'sd')])
    for c in conds:
        n = len(data[c]['collision'])
        w.writerow([c, n] + [round(v, 3) for k in NUM for v in
                             (np.mean(data[c][k]), np.std(data[c][k], ddof=1) if n > 1 else 0.0)])

# ---- LaTeX rows ---------------------------------------------------------------------------------
with open('latex_rows.txt', 'w') as f:
    f.write('% Table II rows (collision as k/N episodes; mean$\\pm$SD for the rest)\n')
    for c in [c for c in ('E1', 'E2') if c in data]:
        k, n = int(sum(data[c]['collision'])), len(data[c]['collision'])
        f.write(f'{c} & {k}/{n} & {ms(c, "dist_m", 1)} & {ms(c, "speed_kmh")} & {ms(c, "waypoint_dist_m")} & '
                f'{ms(c, "total_reward", 0)} & {ms(c, "timesteps", 0)} & {ms(c, "low_ttc_pct", 1)} \\\\\n')
    if 'E1' in data and 'E2' in data:
        diffs = [np.mean(data['E2'][m]) - np.mean(data['E1'][m]) for m in
                 ('dist_m', 'speed_kmh', 'waypoint_dist_m', 'total_reward', 'timesteps', 'low_ttc_pct')]
        dc = np.mean(data['E2']['collision']) - np.mean(data['E1']['collision'])
        f.write(f'Diff (E2$-$E1) & {100 * dc:+.0f} pts & {diffs[0]:+.1f} & {diffs[1]:+.2f} & {diffs[2]:+.2f} & '
                f'{diffs[3]:+.0f} & {diffs[4]:+.0f} & {diffs[5]:+.1f} \\\\\n')
    f.write('% Table III rows\n')
    for c in [c for c in conds if c.startswith('A')]:
        k, n = int(sum(data[c]['collision'])), len(data[c]['collision'])
        f.write(f'{c} & {k}/{n} & {ms(c, "speed_kmh")} & {ms(c, "low_ttc_pct", 1)} & {ms(c, "freeze_pct", 1)} \\\\\n')
print(open('latex_rows.txt').read())

# ---- figures (IEEE column width ~3.4 in) ------------------------------------------------------------
plt.rcParams.update({'font.size': 7, 'axes.linewidth': 0.6, 'figure.dpi': 150})
x = np.arange(len(conds))
lab = [LABEL[c] for c in conds]


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(name + '.png', dpi=300)
    fig.savefig(name + '.pdf')
    plt.close(fig)


fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.1))
ax[0].bar(x, [100 * np.mean(data[c]['collision']) for c in conds], color='#4C72B0')
for i, c in enumerate(conds):
    ax[0].text(i, 100 * np.mean(data[c]['collision']) + 2, f'n={len(data[c]["collision"])}', ha='center', fontsize=5)
ax[0].set_ylabel('Collision rate (%)'); ax[0].set_ylim(0, 115)
m = [np.mean(data[c]['timesteps']) for c in conds]
s = [np.std(data[c]['timesteps'], ddof=1) if len(data[c]['timesteps']) > 1 else 0 for c in conds]
ax[1].bar(x, m, yerr=s, capsize=2, color='#55A868')
ax[1].set_ylabel('Steps survived (max 512)')
for a in ax:
    a.set_xticks(x); a.set_xticklabels(lab, fontsize=5)
finish(fig, 'fig_collision_length')

fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.1))
for a, k, yl in zip(ax, ('speed_kmh', 'dist_m'), ('Mean speed (km/h)', 'Distance travelled (m)')):
    a.boxplot([data[c][k] for c in conds], positions=x, widths=0.5)
    for i, c in enumerate(conds):
        a.scatter(np.full(len(data[c][k]), i), data[c][k], s=4, color='k', zorder=3)
    a.set_ylabel(yl); a.set_xticks(x); a.set_xticklabels(lab, fontsize=5)
finish(fig, 'fig_speed_distance')

fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.1))
for a, k, yl in zip(ax, ('low_ttc_pct', 'freeze_pct'), ('Low-TTC steps (%)', 'Freezing steps (%)')):
    mm = [np.mean(data[c][k]) for c in conds]
    ss = [np.std(data[c][k], ddof=1) if len(data[c][k]) > 1 else 0 for c in conds]
    a.bar(x, mm, yerr=ss, capsize=2, color='#C44E52')
    a.set_ylabel(yl); a.set_xticks(x); a.set_xticklabels(lab, fontsize=5)
finish(fig, 'fig_ttc_freezing')
print('wrote summary_table.csv, latex_rows.txt, fig_collision_length / fig_speed_distance / fig_ttc_freezing (.png,.pdf)')
