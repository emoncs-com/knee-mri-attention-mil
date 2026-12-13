# E15 summary: guided vs unguided end-to-end model on fastMRI+ (OOF exam AUC + attention localization, patient bootstrap CIs)
import numpy as np, pandas as pd, pickle, os, glob
from sklearn.metrics import roc_auc_score
ex = pd.read_csv('/kaggle/working/fm_exams.csv'); bx = pd.read_csv('/kaggle/working/fm_boxes.csv'); TASKS = ['abnormal', 'acl', 'meniscus']; Y = ex[TASKS].values
MEN = ['Meniscus Tear', 'Displaced Meniscal Tissue']; ACL = ['Ligament - ACL High Grade Sprain']; files = ex.file.tolist()
SL = {t: {f: set(g[g.label.isin(L)]['slice'].astype(int)) for f, g in bx.groupby('file')} for t, L in [(1, ACL), (2, MEN)]}
pats = ex.patient.values; up = np.unique(pats); idx = {p: np.where(pats == p)[0] for p in up}
rng = np.random.RandomState(0); boots = [np.concatenate([idx[p] for p in rng.choice(up, len(up))]) for _ in range(2000)]
def load(name, seeds):
    P = [np.load(f'/kaggle/working/e15/{name}_s{s}_oof.npy') for s in seeds if os.path.exists(f'/kaggle/working/e15/{name}_s{s}_oof.npy')]
    A = [pickle.load(open(f'/kaggle/working/e15/{name}_s{s}_attn.pkl', 'rb')) for s in seeds if os.path.exists(f'/kaggle/working/e15/{name}_s{s}_attn.pkl')]
    if not P: return None
    return np.mean(P, 0), {f: np.mean([a[f] for a in A], 0) for f in files}, len(P)
def locrows(att, t):
    h1 = np.full(len(files), np.nan); h3 = h1.copy(); sa = h1.copy(); fs = h1.copy()
    for i, f in enumerate(files):
        s = SL[t].get(f, set())
        if not s or Y[i, t] == 0: continue
        a = att[f][t]; n = len(a); g = np.array([k in s for k in range(n)]); o = np.argsort(-a)
        h1[i] = g[o[0]]; h3[i] = g[o[:3]].any(); fs[i] = np.argmax(g[o]) + 1
        sa[i] = roc_auc_score(g, a) if 0 < g.sum() < n else np.nan
    return h1, h3, sa, fs
def ci(v, fn=np.nanmean):
    b = [fn(v[bb]) for bb in boots]; return f'{fn(v):.3f} [{np.nanpercentile(b, 2.5):.3f}-{np.nanpercentile(b, 97.5):.3f}]'
def auc(y, p): return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
centre = {f: np.stack([-np.abs(np.arange(len(a)) - (len(a) - 1) / 2)] * 3) for f, a in [(f, load('U', [0])[1][f][0]) for f in files]}
out = []; H = {}
for name, seeds in [('U', [0, 1, 2]), ('G25', [0, 1, 2]), ('U', [0]), ('G5', [0]), ('G25', [0]), ('G100', [0])]:
    r = load(name, seeds)
    if r is None: continue
    P, A, ns = r; tag = f'{name} x{ns}seed'
    line = [tag, 'AUC ' + ' '.join(f'{auc(Y[:, t], P[:, t]):.3f}' for t in range(3))]
    line.append('AUCci men ' + f'[{np.nanpercentile([auc(Y[b, 2], P[b, 2]) for b in boots], 2.5):.3f}-{np.nanpercentile([auc(Y[b, 2], P[b, 2]) for b in boots], 97.5):.3f}]')
    for t, tn in [(2, 'men'), (1, 'acl')]:
        h1, h3, sa, fs = locrows(A, t); H[(tag, t)] = h1
        line.append(f'{tn} h1 {ci(h1)} h3 {np.nanmean(h3):.3f} sAUC {np.nanmean(sa):.3f} first {np.nanmean(fs):.2f} n {np.sum(~np.isnan(h1))}')
    out.append(' | '.join(line))
for t, tn in [(2, 'men'), (1, 'acl')]:
    h1, h3, sa, fs = locrows(centre, t); out.append(f'centre {tn} h1 {np.nanmean(h1):.3f} h3 {np.nanmean(h3):.3f} sAUC {np.nanmean(sa):.3f}')
for a, b in [('G25 x3seed', 'U x3seed'), ('G5 x1seed', 'U x1seed'), ('G100 x1seed', 'U x1seed')]:
    for t, tn in [(2, 'men'), (1, 'acl')]:
        if (a, t) in H and (b, t) in H:
            d = H[(a, t)] - H[(b, t)]; bs = [np.nanmean(d[bb]) for bb in boots]
            out.append(f'diff {a}-{b} {tn} {np.nanmean(d):+.3f} [{np.nanpercentile(bs, 2.5):+.3f} {np.nanpercentile(bs, 97.5):+.3f}]')
    if a == 'G25 x3seed' and os.path.exists('/kaggle/working/e15/U_s0_oof.npy'):
        Pa, Pb = load('G25', [0, 1, 2])[0], load('U', [0, 1, 2])[0]
        for t in range(3):
            d = [auc(Y[bb, t], Pa[bb, t]) - auc(Y[bb, t], Pb[bb, t]) for bb in boots]
            out.append(f'AUCdiff G25-U {TASKS[t]} {auc(Y[:, t], Pa[:, t]) - auc(Y[:, t], Pb[:, t]):+.3f} [{np.nanpercentile(d, 2.5):+.3f} {np.nanpercentile(d, 97.5):+.3f}]')
os.makedirs('/kaggle/working/results', exist_ok=True); open('/kaggle/working/results/E15_e2e_guidance.txt', 'w').write('\n'.join(out))
print('XX' + ' ;; '.join(out))
