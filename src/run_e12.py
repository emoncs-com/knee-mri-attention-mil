# run_e12.py SETTING  - few-shot transfer MRNet -> fastMRI+ (coronal), patient-grouped 5-fold CV, out-of-fold predictions
import sys, os, json, time, numpy as np, pandas as pd, torch
sys.path.insert(0, '/kaggle/working')
from fmlib import *
name = sys.argv[1]; init, budget = {'IN_100': ('imagenet', 1.0), 'IN_25': ('imagenet', .25), 'MR_10': ('mrnet', .10), 'MR_25': ('mrnet', .25), 'MR_100': ('mrnet', 1.0)}[name]
dev = 'cuda'; torch.manual_seed(0); np.random.seed(0); torch.backends.cudnn.benchmark = True
R5 = os.path.dirname(find('e2e/P_s0.pt')) + '/'; ex = pd.read_csv('/kaggle/working/fm_exams.csv')
OUTD = '/kaggle/working/e12/'; os.makedirs(OUTD, exist_ok=True); logf = open(f'{OUTD}{name}.log', 'w')
def log(*a): print(*a, file=logf, flush=True)
Y = ex[TASKS].values.astype(np.float32); P = np.zeros_like(Y); ATT = {}
rng = np.random.RandomState(0)
for k in range(5):
    t0 = time.time(); te = ex.fold == k; va = ex.fold == (k + 1) % 5; tr = ~(te | va)
    trf = ex[tr]
    if budget < 1:
        pats = trf.patient.unique(); keep = rng.choice(pats, max(1, int(round(budget * len(pats)))), replace=False); trf = trf[trf.patient.isin(keep)]
    model = CorMIL(init, R5 + 'P_s0.pt').to(dev).to(memory_format=torch.channels_last)
    b = fit(model, trf.file.tolist(), trf[TASKS].values.astype(np.float32), ex[va].file.tolist(), Y[va.values], dev, log=log)
    p, a = predict(model, ex[te].file.tolist(), dev); P[te.values] = p
    for f, aa in zip(ex[te].file, a): ATT[f] = aa
    log(f'fold {k}: train {len(trf)} vols, best val {b:.3f}, test AUC {np.round(aucs(Y[te.values], p), 3).tolist()}, {(time.time() - t0) / 60:.1f} min')
np.save(f'{OUTD}{name}_oof.npy', P); import pickle; pickle.dump(ATT, open(f'{OUTD}{name}_attn.pkl', 'wb'))
log('DONE', name, np.round(aucs(Y, P), 3).tolist())
