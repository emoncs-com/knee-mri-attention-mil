import json, gzip, base64
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()})
md("""
# 09 · Closing the generalisation and in-plane localisation gaps (E12, E13)
Two weaknesses remained after notebooks 04 and 08:
1. **External generalisation.** The MRNet model reached only AUC 0.71 / 0.58 / 0.64 zero-shot on fastMRI+ (different scanner, coronal PD only).
2. **In-plane meniscus localisation.** Even the best CAM put its peak within 15 px of the radiologist box on only ~11% of meniscal lesion slices.

**E12 – transfer to fastMRI+** (coronal, 721 volumes / 458 patients, the patient-grouped 5 folds from notebook 01; test fold *k*, validation fold *k*+1, training on the other three; out-of-fold predictions pooled):
* zero-shot MRNet model (notebook 05, 3 seeds) and **AdaBN** (batch-norm statistics re-estimated on unlabelled fastMRI volumes, no labels used);
* fine-tuning from **MRNet** weights with 10%, 25% and 100% of training patients, and from **ImageNet** with 25% and 100% (to measure what MRNet pre-training is worth).

**E13 – box-supervised in-plane localiser.** A light FPN head on the fine-tuned ResNet-18 (layers 2–4 fused at 28×28) is trained on fastMRI+ radiologist boxes (ACL, meniscus) with BCE + Dice, using 25% or 100% of training patients, 5-fold out-of-fold. Evaluated exactly like the CAMs in notebook 08 (pointing, within 15 px, energy in box, chance, centre prior) and as a slice ranker (top-1 slice = heat-map maximum).

No MRNet test data are touched here; every fastMRI+ number is out-of-fold.
""")
for f in ['mil.py', 'fmlib.py', 'run_e12.py', 'run_e13.py']:
    code(f"%%writefile {f}\n" + open(f).read())
code("""
# cache every fastMRI+ coronal volume once as uint8 (S,224,224); write the exam and box tables used by the lanes
import os, sys, glob, time, numpy as np, pandas as pd, torch
from concurrent.futures import ThreadPoolExecutor
lib = sorted(glob.glob('/kaggle/input/**/kneelib.py', recursive=True)); sys.path.insert(1, os.path.dirname(lib[0])); sys.path.insert(0, '/kaggle/working')
from kneelib import fastmri_index, load_fastmri, prep01
def find(pat): return sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))[0]
TAB = os.path.dirname(find('tables/fastmri_plus_exams.csv')) + '/'
ex = pd.read_csv(TAB + 'fastmri_plus_exams.csv'); bx = pd.read_csv(TAB + 'fastmri_plus_boxes.csv')
path = fastmri_index(); ex = ex[ex.file.isin(path)].reset_index(drop=True)
os.makedirs('/kaggle/working/fmcache', exist_ok=True)
def one(f):
    out = f'/kaggle/working/fmcache/{f}.npy'
    if not os.path.exists(out):
        v, _ = load_fastmri(path[f]); np.save(out, (prep01(v)[:, 0].numpy() * 255).round().astype(np.uint8))
    return f
t0 = time.time()
with ThreadPoolExecutor(8) as pool:
    for i, _ in enumerate(pool.map(one, ex.file)):
        if i % 100 == 0: print(i, f'{time.time() - t0:.0f}s', flush=True)
ex[['file', 'patient', 'fold', 'abnormal', 'acl', 'meniscus']].to_csv('/kaggle/working/fm_exams.csv', index=False)
bx.to_csv('/kaggle/working/fm_boxes.csv', index=False)
print(len(ex), 'volumes cached in', f'{time.time() - t0:.0f}s', '| positives', ex[['abnormal', 'acl', 'meniscus']].sum().to_dict(), '| folds', ex.fold.value_counts().sort_index().tolist())
""")
code("""
# two GPU lanes (subprocesses); logs in e12/*.log and e13/e13.log
import subprocess
lanes = {0: 'python run_e12.py MR_100 && python run_e12.py MR_10 && python run_e12.py IN_100',
         1: 'python run_e13.py && python run_e12.py MR_25 && python run_e12.py IN_25'}
procs = {g: subprocess.Popen(f'cd /kaggle/working && CUDA_VISIBLE_DEVICES={g} bash -c "{c}" > lane{g}.out 2>&1', shell=True) for g, c in lanes.items()}
print('started', {g: p.pid for g, p in procs.items()})
""")
code("""
# wait for both lanes (needed for Save & Run All); prints the latest log lines every 10 min
import time, subprocess
t0 = time.time()
while any(p.poll() is None for p in procs.values()):
    time.sleep(600)
    print(f'--- {(time.time() - t0) / 60:.0f} min', flush=True)
    print(subprocess.run('tail -qn 1 /kaggle/working/e12/*.log /kaggle/working/e13/e13.log 2>/dev/null', shell=True, capture_output=True, text=True).stdout, flush=True)
print({g: p.returncode for g, p in procs.items()})
print(subprocess.run('tail -n 5 /kaggle/working/lane0.out /kaggle/working/lane1.out', shell=True, capture_output=True, text=True).stdout)
""")
code("""
# E12 summary: pooled out-of-fold AUC with 95% bootstrap CI (patient-level resampling) and paired difference vs zero-shot
import numpy as np, pandas as pd, pickle, os
from sklearn.metrics import roc_auc_score
os.makedirs('/kaggle/working/results', exist_ok=True)
ex = pd.read_csv('/kaggle/working/fm_exams.csv'); TASKS = ['abnormal', 'acl', 'meniscus']; Y = ex[TASKS].values
preds = {'Zero-shot (MRNet, 3 seeds)': np.mean([np.load(f'/kaggle/working/e13/zeroshot_s{s}.npy') for s in range(3)], 0),
         'AdaBN (MRNet, 3 seeds, no labels)': np.mean([np.load(f'/kaggle/working/e13/adabn_s{s}.npy') for s in range(3)], 0)}
names = {'IN_25': 'ImageNet init, 25% patients', 'IN_100': 'ImageNet init, 100% patients', 'MR_10': 'MRNet init, 10% patients', 'MR_25': 'MRNet init, 25% patients', 'MR_100': 'MRNet init, 100% patients'}
for k, n in names.items():
    f = f'/kaggle/working/e12/{k}_oof.npy'
    if os.path.exists(f): preds[n] = np.load(f)
pats = ex.patient.values; up = np.unique(pats); idx = {p: np.where(pats == p)[0] for p in up}
rng = np.random.RandomState(0); boots = [np.concatenate([idx[p] for p in rng.choice(up, len(up))]) for _ in range(2000)]
def auc(y, p): return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
ref = preds['Zero-shot (MRNet, 3 seeds)']; rows = []
for n, P in preds.items():
    r = {'model': n}
    for t, task in enumerate(TASKS):
        a = auc(Y[:, t], P[:, t]); bs = np.array([auc(Y[b, t], P[b, t]) for b in boots]); d = np.array([auc(Y[b, t], P[b, t]) - auc(Y[b, t], ref[b, t]) for b in boots])
        r[task] = round(a, 3); r[task + '_ci'] = f'{np.nanpercentile(bs, 2.5):.3f}-{np.nanpercentile(bs, 97.5):.3f}'
        r[task + '_delta_vs_zeroshot'] = round(a - auc(Y[:, t], ref[:, t]), 3); r[task + '_p_le0'] = round(float(np.mean(d <= 0)), 4)
    r['mean'] = round(np.mean([r[t] for t in TASKS]), 3); rows.append(r)
E12 = pd.DataFrame(rows); E12.to_csv('/kaggle/working/results/E12_fastmri_transfer.csv', index=False)
pd.set_option('display.width', 250); print(E12[['model'] + TASKS + ['mean'] + [t + '_ci' for t in TASKS]].to_string(index=False))
print(E12[['model'] + [t + '_delta_vs_zeroshot' for t in TASKS] + [t + '_p_le0' for t in TASKS]].to_string(index=False))
# slice localisation of the fine-tuned attention (meniscus / ACL hit@1 on positive volumes), vs zero-shot attention
bx = pd.read_csv('/kaggle/working/fm_boxes.csv'); MEN = ['Meniscus Tear', 'Displaced Meniscal Tissue']; ACL = ['Ligament - ACL High Grade Sprain']
def hit1(att, t, lab):
    h = []
    for f, a in att.items():
        s = set(bx[(bx.file == f) & bx.label.isin(lab)]['slice'])
        if s: h.append(int(np.argmax(a[t])) in s)
    return np.mean(h), len(h)
loc = []
for n, fn in [('Zero-shot (MRNet s0)', '/kaggle/working/e13/zeroshot_attn.pkl')] + [(names[k], f'/kaggle/working/e12/{k}_attn.pkl') for k in names]:
    if os.path.exists(fn):
        att = pickle.load(open(fn, 'rb')); (hm, nm), (ha, na) = hit1(att, 2, MEN), hit1(att, 1, ACL)
        loc.append({'model': n, 'meniscus_hit1': round(hm, 3), 'n_men': nm, 'acl_hit1': round(ha, 3), 'n_acl': na})
LOC = pd.DataFrame(loc); LOC.to_csv('/kaggle/working/results/E12_attention_hit1.csv', index=False); print(LOC.to_string(index=False))
""")
code("""
# E13 summary: box-supervised localiser vs chance, centre prior and the best CAM of notebook 08
d = pd.read_csv('/kaggle/working/e13/E13_box_localiser.csv')
sl = d[~d.task.str.endswith('_3d')]; v3 = d[d.task.str.endswith('_3d')]
S = sl.groupby(['task', 'budget']).agg(n=('hit', 'size'), hit=('hit', 'mean'), hit_tol15=('hit_tol15', 'mean'), energy_in_box=('energy_in_box', 'mean'), chance=('chance', 'mean'), chance_tol15=('chance_tol15', 'mean'), centre_tol15=('centre_tol15', 'mean')).round(3).reset_index()
V = v3.groupby(['task', 'budget']).agg(n=('hit', 'size'), top1_slice_is_lesion=('hit', 'mean'), top1_slice_and_peak_tol15=('hit_tol15', 'mean')).round(3).reset_index()
# bootstrap CI (by volume) for within-15-px pointing
ci = []
for (t, b), g in sl.groupby(['task', 'budget']):
    files = g.file.unique(); grp = {f: g[g.file == f].hit_tol15.values for f in files}; r = np.random.RandomState(0)
    bs = [np.mean(np.concatenate([grp[f] for f in r.choice(files, len(files))])) for _ in range(1000)]
    ci.append(f'{np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f}')
S['hit_tol15_ci'] = ci
S.to_csv('/kaggle/working/results/E13_box_localiser_summary.csv', index=False); V.to_csv('/kaggle/working/results/E13_box_localiser_3d.csv', index=False)
print(S.to_string(index=False)); print(V.to_string(index=False))
print('Reference (notebook 08, fine-tuned CAM, within 15 px): ACL fused LayerCAM .786 (centre prior .931); meniscus HiResCAM/LayerCAM L3 .106 (chance .030, centre .028)')
""")
code("""
# figure: E12 transfer AUC and E13 localisation
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs('/kaggle/working/figures', exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
order = [n for n in ['Zero-shot (MRNet, 3 seeds)', 'AdaBN (MRNet, 3 seeds, no labels)', 'ImageNet init, 25% patients', 'MRNet init, 10% patients', 'MRNet init, 25% patients', 'ImageNet init, 100% patients', 'MRNet init, 100% patients'] if n in preds]
x = np.arange(3); w = 0.8 / len(order)
for i, n in enumerate(order):
    r = E12[E12.model == n].iloc[0]; ax[0].bar(x + i * w, [r[t] for t in TASKS], w, label=n)
ax[0].set_xticks(x + 0.4 - w / 2); ax[0].set_xticklabels(['Abnormal', 'ACL', 'Meniscus']); ax[0].set_ylim(0.5, 1); ax[0].set_ylabel('Out-of-fold AUC (fastMRI+)'); ax[0].legend(fontsize=6.5, loc='upper left')
for j, (t, ref_cam) in enumerate([('acl', .786), ('meniscus', .106)]):
    g = S[S.task == t]
    ax[1].bar(j * 3 + np.arange(len(g)) , g.hit_tol15, 0.8, color=['#8da0cb', '#4c72b0'][:len(g)])
    ax[1].bar(j * 3 + len(g), ref_cam, 0.8, color='#bbbbbb'); ax[1].plot([j * 3 - .4, j * 3 + len(g) + .4], [g.centre_tol15.iloc[0]] * 2, 'k--', lw=1); ax[1].plot([j * 3 - .4, j * 3 + len(g) + .4], [g.chance_tol15.iloc[0]] * 2, 'k:', lw=1)
ax[1].set_xticks([0, 1, 2, 3, 4, 5]); ax[1].set_xticklabels(['ACL\\nbox 25%', 'ACL\\nbox 100%', 'ACL\\nbest CAM', 'Men.\\nbox 25%', 'Men.\\nbox 100%', 'Men.\\nbest CAM'], fontsize=7)
ax[1].set_ylabel('Peak within 15 px of box'); ax[1].set_title('dashed = centre prior, dotted = chance', fontsize=8)
plt.tight_layout(); plt.savefig('/kaggle/working/figures/fig_e12_e13.png', dpi=200); plt.show()
""")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open('09_transfer_and_box_localiser.ipynb', 'w'), indent=1)
raw = open('09_transfer_and_box_localiser.ipynb', 'rb').read(); b64 = base64.b64encode(gzip.compress(raw)).decode()
open('/tmp/nb09/nb09.b64', 'w').write(b64); print(len(raw), len(b64))
