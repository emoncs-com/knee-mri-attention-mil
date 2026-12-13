import json
mil = open('mil.py').read(); tr = open('train_e2e2.py').read(); st = open('stats.py').read()
cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip()})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip()})
md("""
# 06 · Improvement round: stronger backbone (ConvNeXt-Tiny) and backbone ensemble
Same protocol as notebook 05 (same splits, augmentation, internal-validation early stopping, TTA, 3 seeds); only the encoder changes:
**ConvNeXt-Tiny** (ImageNet-1k), stem + stage 1 frozen, stages 2–4 fine-tuned, backbone LR 5e-5, weight decay 0.05, ≤10 epochs (early-stopping patience 3), ≤20 slices per plane while training (ConvNeXt is ~4x slower per slice than ResNet-18, so the budget was cut after epoch 1 timing, before any test-set result was seen).

Models: **P** (proposed, task-wise gated attention) and **B6** (strongest baseline in notebook 05, shared gated attention).
Declared before looking at the test set: the final system is the **backbone ensemble** (mean probability of the ResNet-18 run of notebook 05 and the ConvNeXt run, 3 seeds each, TTA).
The 120-exam MRNet validation set stays the untouched test set.
""")
code("%%writefile mil.py\n" + mil)
code("%%writefile stats.py\n" + st)
code("%%writefile train_e2e2.py\n" + tr)
code("""
import os, sys, glob, json, time, subprocess, numpy as np, pandas as pd
lib = sorted(glob.glob('/kaggle/working/kneelib.py') + glob.glob('/kaggle/input/**/kneelib.py', recursive=True))
if not os.path.exists('/kaggle/working/kneelib.py'): import shutil; shutil.copy(lib[0], '/kaggle/working/kneelib.py')
print('MRNet:', sorted(glob.glob('/kaggle/input/**/train/axial/0000.npy', recursive=True))[:1])
print('NB05 runs:', sorted(glob.glob('/kaggle/input/**/e2e/P_s0.json', recursive=True))[:1])
QUEUE = {0: [('P', 0), ('P', 1), ('P', 2)], 1: [('B6', 0), ('B6', 1), ('B6', 2)]}
os.makedirs('/kaggle/working/e2e_cnxt', exist_ok=True)
import shutil
for f in glob.glob('/kaggle/input/**/e2e_cnxt/*', recursive=True):   # resume: finished runs saved in an earlier version of this notebook
    if not os.path.exists('/kaggle/working/e2e_cnxt/' + os.path.basename(f)): shutil.copy(f, '/kaggle/working/e2e_cnxt/')
print('resumed:', sorted(f for f in os.listdir('/kaggle/working/e2e_cnxt') if f.endswith('.json')))
lane_cmd = {g: ' && '.join(f'(test -f e2e_cnxt/{m}_s{s}.json || python train_e2e2.py {m} {s} > e2e_cnxt/{m}_s{s}.log 2>&1)' for m, s in q) for g, q in QUEUE.items()}
procs = {g: subprocess.Popen(f'cd /kaggle/working && CUDA_VISIBLE_DEVICES={g} bash -c "{c}"', shell=True) for g, c in lane_cmd.items()}
print('started', {g: p.pid for g, p in procs.items()})
""")
code("""
# progress (re-run any time, returns immediately)
for f in sorted(glob.glob('/kaggle/working/e2e_cnxt/*.log')):
    tail = [l for l in open(f).read().splitlines() if l.strip()][-1:] or ['']
    print(os.path.basename(f)[:-4], tail[0][:220])
""")
md("## Results on the MRNet test set (120 exams)")
code("""
from stats import bootstrap_auc, delong, holm
TAB = os.path.dirname(sorted(glob.glob('/kaggle/input/**/tables/mrnet_test.csv', recursive=True))[0]) + '/'
TASKS = ['abnormal', 'acl', 'meniscus']; yte = pd.read_csv(TAB + 'mrnet_test.csv', dtype={'id': str})[TASKS].values
R5 = os.path.dirname(sorted(glob.glob('/kaggle/input/**/e2e/P_s0_test_tta.npy', recursive=True))[0]) + '/'
R6 = '/kaggle/working/e2e_cnxt/'
def ens(d, m): return np.mean([np.load(f) for f in sorted(glob.glob(f'{d}{m}_s*_test_tta.npy'))], 0)
E = {}
for m in ['P', 'B6', 'B2', 'B1']: E[f'{m} ResNet-18'] = ens(R5, m)
for m in ['P', 'B6']:
    if glob.glob(f'{R6}{m}_s*_test_tta.npy'):
        E[f'{m} ConvNeXt-T'] = ens(R6, m); E[f'{m} R18+ConvNeXt'] = (E[f'{m} ResNet-18'] + E[f'{m} ConvNeXt-T']) / 2
rows = []
for n, p in E.items():
    for t, task in enumerate(TASKS):
        a, lo, hi = bootstrap_auc(yte[:, t], p[:, t]); rows.append({'model': n, 'task': task, 'AUC': round(a, 3), 'CI95': f'{lo:.3f}-{hi:.3f}'})
E11 = pd.DataFrame(rows); os.makedirs('/kaggle/working/results', exist_ok=True); E11.to_csv('/kaggle/working/results/E11_backbone_ensemble.csv', index=False)
T11 = E11.pivot(index='model', columns='task', values='AUC')[TASKS]; T11['mean'] = T11.mean(1); T11.round(3)
""")
code("""
# DeLong: final proposed system (P R18+ConvNeXt) vs every other entry, Holm-corrected per task
ref = 'P R18+ConvNeXt'; tests = []
if ref in E:
    for n in E:
        if n == ref: continue
        for t, task in enumerate(TASKS):
            a1, a2, p = delong(yte[:, t], E[ref][:, t], E[n][:, t]); tests.append({'vs': n, 'task': task, 'AUC_P': round(a1, 3), 'AUC_other': round(a2, 3), 'dAUC': round(a1 - a2, 3), 'p': p})
    tests = pd.DataFrame(tests)
    for task in TASKS:
        sel = tests.task == task; tests.loc[sel, 'p_holm'] = holm(tests.loc[sel, 'p'].values)
    tests.round(4).to_csv('/kaggle/working/results/E11_delong.csv', index=False); display(tests.round(4))
""")
code("print(os.listdir('/kaggle/working/e2e_cnxt'), os.listdir('/kaggle/working/results'))")
nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}
json.dump(nb, open('06_convnext_backbone.ipynb','w'), indent=1)
