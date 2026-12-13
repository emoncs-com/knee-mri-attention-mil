import json
mil = open('mil.py').read(); tr = open('train_e2e3.py').read(); st = open('stats.py').read()
cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip()})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip()})
md("""
# 10 · Meniscus-focused round
Meniscus is the weakest task (MRNet test AUC ~0.81–0.85 in notebooks 05–06). Same splits, augmentation, TTA and 3 seeds as notebook 06 (ConvNeXt-Tiny), with three meniscus-oriented changes fixed **before** any test result was seen:
1. native **256×256** input (no downscale to 224, so thin meniscal tears keep more pixels);
2. task loss weights abnormal 0.75 / ACL 0.75 / **meniscus 1.5**;
3. checkpoint selected on the **internal-validation meniscus AUC** (12 epochs, patience 4).

Declared final systems: (a) *P meniscus ensemble* = mean of P ResNet-18 (nb 05), P ConvNeXt (nb 06) and P meniscus-focused (this notebook); (b) *all-model ensemble* = mean of every end-to-end run. The 120-exam MRNet validation set stays the untouched test set; DeLong + Holm for every comparison.
""")
code("%%writefile mil.py\n" + mil)
code("%%writefile stats.py\n" + st)
code("%%writefile train_e2e3.py\n" + tr)
code("""
import os, sys, glob, json, time, subprocess, shutil, numpy as np, pandas as pd
lib = sorted(glob.glob('/kaggle/working/kneelib.py') + glob.glob('/kaggle/input/**/kneelib.py', recursive=True))
if not os.path.exists('/kaggle/working/kneelib.py'): shutil.copy(lib[0], '/kaggle/working/kneelib.py')
print('MRNet:', sorted(glob.glob('/kaggle/input/**/train/axial/0000.npy', recursive=True))[:1])
print('NB05:', sorted(glob.glob('/kaggle/input/**/e2e/P_s*_test_tta.npy', recursive=True)))
print('NB06:', sorted(glob.glob('/kaggle/input/**/e2e_cnxt/*_test_tta.npy', recursive=True)))
MAX_S = 20
QUEUE = {0: [('P', 0), ('P', 1), ('P', 2)], 1: [('B6', 0), ('B6', 1), ('B6', 2)]}
os.makedirs('/kaggle/working/e2e_men', exist_ok=True)
for f in glob.glob('/kaggle/input/**/e2e_men/*', recursive=True):   # resume finished runs from an earlier version
    if not os.path.exists('/kaggle/working/e2e_men/' + os.path.basename(f)): shutil.copy(f, '/kaggle/working/e2e_men/')
lane_cmd = {g: ' && '.join(f'(test -f e2e_men/{m}_s{s}.json || python train_e2e3.py {m} {s} {MAX_S} > e2e_men/{m}_s{s}.log 2>&1)' for m, s in q) for g, q in QUEUE.items()}
procs = {g: subprocess.Popen(f'cd /kaggle/working && CUDA_VISIBLE_DEVICES={g} bash -c "{c}"', shell=True) for g, c in lane_cmd.items()}
print('started', {g: p.pid for g, p in procs.items()})
""")
code("""
# progress (re-run any time, returns immediately)
for f in sorted(glob.glob('/kaggle/working/e2e_men/*.log')):
    tail = [l for l in open(f).read().splitlines() if l.strip()][-1:] or ['']
    print(os.path.basename(f)[:-4], tail[0][:240])
""")
md("## Results on the MRNet test set (120 exams)")
code("""
from stats import bootstrap_auc, delong, holm
TAB = os.path.dirname(sorted(glob.glob('/kaggle/input/**/tables/mrnet_test.csv', recursive=True))[0]) + '/'
TASKS = ['abnormal', 'acl', 'meniscus']; yte = pd.read_csv(TAB + 'mrnet_test.csv', dtype={'id': str})[TASKS].values
def rdir(pat): return os.path.dirname(sorted(glob.glob(pat, recursive=True))[0]) + '/'
R5, R6, R7 = rdir('/kaggle/input/**/e2e/P_s0_test_tta.npy'), rdir('/kaggle/input/**/e2e_cnxt/P_s0_test_tta.npy'), '/kaggle/working/e2e_men/'
def ens(d, m):
    fs = sorted(glob.glob(f'{d}{m}_s*_test_tta.npy')); print(d.split('/')[-2], m, len(fs), 'seeds'); return np.mean([np.load(f) for f in fs], 0)
E = {}
for m in ['P', 'B6', 'B2', 'B1']: E[f'{m} ResNet-18'] = ens(R5, m)
for m in ['P', 'B6']: E[f'{m} ConvNeXt-T'] = ens(R6, m)
for m in ['P', 'B6']:
    if glob.glob(f'{R7}{m}_s*_test_tta.npy'): E[f'{m} ConvNeXt-256 men'] = ens(R7, m)
E['P R18+ConvNeXt (old final)'] = (E['P ResNet-18'] + E['P ConvNeXt-T']) / 2
if 'P ConvNeXt-256 men' in E: E['P men ensemble (final a)'] = (E['P ResNet-18'] + E['P ConvNeXt-T'] + E['P ConvNeXt-256 men']) / 3
singles = [k for k in E if 'R18+' not in k and 'ensemble' not in k]; E['All-model ensemble (final b)'] = np.mean([E[k] for k in singles], 0)
rows = []
for n, p in E.items():
    for t, task in enumerate(TASKS):
        a, lo, hi = bootstrap_auc(yte[:, t], p[:, t]); rows.append({'model': n, 'task': task, 'AUC': round(a, 3), 'CI95': f'{lo:.3f}-{hi:.3f}'})
E14 = pd.DataFrame(rows); os.makedirs('/kaggle/working/results', exist_ok=True); E14.to_csv('/kaggle/working/results/E14_meniscus_round.csv', index=False)
T14 = E14.pivot(index='model', columns='task', values='AUC')[TASKS]; T14['mean'] = T14.mean(1); T14 = T14.round(3); T14.to_csv('/kaggle/working/results/E14_table.csv'); print(T14.to_string())
""")
code("""
# DeLong: each new system vs the old final (P R18+ConvNeXt) and vs the best single baseline of nb 06 (B6 ConvNeXt-T), Holm per task
tests = []
for ref in ['P R18+ConvNeXt (old final)', 'B6 ConvNeXt-T']:
    for n in E:
        if n == ref or not any(k in n for k in ['men', 'All-model']): continue
        for t, task in enumerate(TASKS):
            a1, a2, p = delong(yte[:, t], E[n][:, t], E[ref][:, t]); tests.append({'new': n, 'vs': ref, 'task': task, 'AUC_new': round(a1, 3), 'AUC_ref': round(a2, 3), 'dAUC': round(a1 - a2, 3), 'p': p})
tests = pd.DataFrame(tests)
for task in TASKS:
    sel = tests.task == task; tests.loc[sel, 'p_holm'] = holm(tests.loc[sel, 'p'].values)
tests.round(4).to_csv('/kaggle/working/results/E14_delong.csv', index=False)
print('XX' + tests.round(4).to_json(orient='records').replace('=', ':'))
print('XX' + T14.reset_index().to_json(orient='records').replace('=', ':'))
""")
code("print(os.listdir('/kaggle/working/e2e_men'), os.listdir('/kaggle/working/results'))")
nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}
json.dump(nb, open('10_meniscus_round.ipynb','w'), indent=1)
