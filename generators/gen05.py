import json
mil = open('mil.py').read(); tr = open('train_e2e.py').read(); st = open('stats.py').read()
cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip()})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip()})
md("""
# 05 · End-to-end fine-tuning on MRNet: proposed model vs baselines under one recipe
Notebook 02 showed that on **frozen** ImageNet features every aggregator lands at ≈0.87–0.88 mean test AUC, so the encoder is the bottleneck.
Here the shared ResNet-18 is **fine-tuned end to end** (conv1–layer2 frozen, layer3–4 trained) together with the aggregator, with the **same recipe for every model**:

* volume-consistent GPU augmentation (one random rotation ±10°, scale 0.9–1.1, shift ±5 %, horizontal flip, contrast/brightness jitter per volume), random ordered subset of ≤32 slices per plane while training
* AdamW (backbone 1e-4, head 5e-4, weight decay 1e-2), one-cycle schedule, ≤14 epochs, patience 5, gradient accumulation 8 exams, fp16, positive-class weighted BCE
* model selection on an **internal validation fold** of the training set (fold 0 of split s{seed}); the 120-exam MRNet validation set is our **test set** and is touched once, after training
* test-time augmentation = mean of identity and horizontal flip; seed ensemble = mean of the 3 seeds' probabilities

Models: **P** (gated attention, one branch per task), **B2** (max pooling, MRNet-style), **B6** (gated attention, shared), **B1** (mean pooling). Seeds 0, 1, 2. Two runs at a time, one per T4.
""")
code("%%writefile mil.py\n" + mil)
code("%%writefile stats.py\n" + st)
code("%%writefile train_e2e.py\n" + tr)
code("""
import os, sys, glob, json, time, subprocess, numpy as np, pandas as pd
lib = sorted(glob.glob('/kaggle/working/kneelib.py') + glob.glob('/kaggle/input/**/kneelib.py', recursive=True))
if not os.path.exists('/kaggle/working/kneelib.py'): import shutil; shutil.copy(lib[0], '/kaggle/working/kneelib.py')
print('MRNet:', sorted(glob.glob('/kaggle/input/**/train/axial/0000.npy', recursive=True))[:1])
print('tables:', sorted(glob.glob('/kaggle/input/**/tables/mrnet_train_folds.csv', recursive=True))[:1])
# queue: two lanes, one per GPU, most important runs first
QUEUE = {0: [('P', 0), ('P', 1), ('P', 2), ('B6', 0), ('B6', 1), ('B6', 2)],
         1: [('B2', 0), ('B2', 1), ('B2', 2), ('B1', 0), ('B1', 1), ('B1', 2)]}
os.makedirs('/kaggle/working/e2e', exist_ok=True)
lane_cmd = {g: ' && '.join(f'(test -f e2e/{m}_s{s}.json || python train_e2e.py {m} {s} > e2e/{m}_s{s}.log 2>&1)' for m, s in q) for g, q in QUEUE.items()}
procs = {g: subprocess.Popen(f'cd /kaggle/working && CUDA_VISIBLE_DEVICES={g} bash -c "{c}"', shell=True) for g, c in lane_cmd.items()}
print('started', {g: p.pid for g, p in procs.items()})
""")
code("""
# live progress (re-run any time); the loop keeps the session busy until both lanes finish
def status():
    rows = []
    for f in sorted(glob.glob('/kaggle/working/e2e/*.log')):
        tail = [l for l in open(f).read().splitlines() if l.strip()][-1:] or ['']
        rows.append((os.path.basename(f)[:-4], tail[0][:160]))
    return rows
while any(p.poll() is None for p in procs.values()):
    from IPython.display import clear_output; clear_output(wait=True)
    for r in status(): print(*r)
    time.sleep(120)
for r in status(): print(*r)
print('exit codes', {g: p.poll() for g, p in procs.items()})
""")
md("## Results on the MRNet test set (120 exams)")
code("""
from stats import bootstrap_auc, delong, holm
from sklearn.metrics import roc_auc_score
TAB = os.path.dirname(sorted(glob.glob('/kaggle/input/**/tables/mrnet_test.csv', recursive=True))[0]) + '/'
TASKS = ['abnormal', 'acl', 'meniscus']; yte = pd.read_csv(TAB + 'mrnet_test.csv', dtype={'id': str})[TASKS].values
R = [json.load(open(f)) for f in sorted(glob.glob('/kaggle/working/e2e/*.json'))]
runs = pd.DataFrame([{'model': r['model'], 'seed': r['seed'], 'epochs': r['epochs'], 'min': round(r['minutes'], 1), 'val': round(r['best_val_mean'], 3),
                      **{f'{t}': v for t, v in zip(TASKS, r['test_auc'])}, **{f'{t}_tta': v for t, v in zip(TASKS, r['test_auc_tta'])}} for r in R])
runs['mean'] = runs[TASKS].mean(1); runs['mean_tta'] = runs[[t + '_tta' for t in TASKS]].mean(1)
os.makedirs('/kaggle/working/results', exist_ok=True); runs.to_csv('/kaggle/working/results/E10_e2e_runs.csv', index=False)
order = [m for m in ['B1', 'B2', 'B6', 'P'] if m in set(runs.model)]
summ = runs.groupby('model').agg(['mean', 'std'])[[c for c in TASKS + ['mean'] + [t + '_tta' for t in TASKS] + ['mean_tta']]].loc[order].round(3)
summ.to_csv('/kaggle/working/results/E10_e2e_summary.csv'); summ
""")
code("""
# seed ensemble (mean probability of the available seeds, with TTA) + 95% bootstrap CI
ens, rows = {}, []
for m in order:
    P = [np.load(f) for f in sorted(glob.glob(f'/kaggle/working/e2e/{m}_s*_test_tta.npy'))]; ens[m] = np.mean(P, 0)
    for t, task in enumerate(TASKS):
        a, lo, hi = bootstrap_auc(yte[:, t], ens[m][:, t])
        rows.append({'model': m, 'seeds': len(P), 'task': task, 'AUC': round(a, 3), 'CI95': f'{lo:.3f}-{hi:.3f}'})
E10 = pd.DataFrame(rows).pivot(index='model', columns='task', values='AUC').loc[order][TASKS]; E10['mean'] = E10.mean(1)
pd.DataFrame(rows).to_csv('/kaggle/working/results/E10_e2e_ensemble.csv', index=False)
print(pd.DataFrame(rows).pivot(index='model', columns='task', values='CI95').loc[order][TASKS]); E10.round(3)
""")
code("""
# paired DeLong tests: proposed P vs each baseline (seed ensembles), Holm-corrected over the 3 baselines x 3 tasks
if 'P' in ens:
    tests = []
    for b in [m for m in order if m != 'P']:
        for t, task in enumerate(TASKS):
            a1, a2, p = delong(yte[:, t], ens['P'][:, t], ens[b][:, t]); tests.append({'P vs': b, 'task': task, 'AUC_P': round(a1, 3), 'AUC_b': round(a2, 3), 'dAUC': round(a1 - a2, 3), 'p': p})
    tests = pd.DataFrame(tests); tests['p_holm'] = holm(tests.p.values); tests.round(4).to_csv('/kaggle/working/results/E10_delong.csv', index=False); display(tests.round(4))
""")
code("""
# frozen (notebook 02) vs fine-tuned, and published MRNet numbers for context (different test protocol: Bien et al. report the hidden test set)
ref = pd.DataFrame({'abnormal': [.937], 'acl': [.965], 'meniscus': [.847]}, index=['Bien et al. 2018 (MRNet, hidden test)'])
ref['mean'] = ref.mean(1); display(pd.concat([E10.round(3), ref]))
""")
code("sorted(os.listdir('/kaggle/working/e2e'))")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open('05_e2e_finetune.ipynb', 'w'), indent=1); print('ok')
