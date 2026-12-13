import json
mil = open('mil.py').read()
cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip()})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip()})
md("""
# 02 · MRNet exam-level models: E1 baselines, E2 proposed, E3 ablations
Frozen slice features from notebook 01 → slice aggregator per plane → 3-plane fusion → abnormal / ACL / meniscus.

**Protocol (fixed for every model):** 5-fold stratified CV on the 1,130 MRNet training exams (early stopping on the held-out fold), the 5 fold models are averaged on the 120-exam MRNet validation set, which is never used for any choice and serves as our test set. Seeds 0, 1, 2 → mean ± SD. AdamW, one-cycle LR 1e-3, weight decay 1e-2, batch 32, ≤60 epochs, patience 12, positive-class weighted BCE, 10% random slice drop.

| ID | Aggregator | Notes |
|---|---|---|
| B1 | mean pool | |
| B2 | max pool | MRNet-style (Bien et al. 2018) pooling |
| B3 | Bi-GRU | sequence model over slices |
| B4 | Transformer (2 layers, CLS) | TransMIL-style |
| B5 | attention MIL (Ilse 2018), shared | |
| B6 | gated attention MIL, shared | proposal baseline |
| **P** | **gated attention MIL, one attention branch per task** | **proposed** |
""")
code("%%writefile mil.py\n" + mil)
code("""
import sys, glob, time, itertools
sys.path.insert(0, '/kaggle/working')
import os
lib = sorted(glob.glob('/kaggle/working/kneelib.py') + glob.glob('/kaggle/input/**/kneelib.py', recursive=True))
sys.path.insert(1, os.path.dirname(lib[0]))
from kneelib import *
from mil import *
from sklearn.model_selection import StratifiedKFold
FEAT = os.path.dirname(sorted(glob.glob('/kaggle/input/**/feats/mrnet_valid_axial_r18.pt', recursive=True) + glob.glob('/kaggle/working/feats/mrnet_valid_axial_r18.pt'))[-1]) + '/'
os.makedirs(OUT + 'results', exist_ok=True); dev = 'cuda'
print('features from', FEAT)
""")
code("""
TAB = FEAT[:-len('feats/')] + 'tables/'          # labels + fixed splits saved by notebook 01
lab = {'train': pd.read_csv(TAB + 'mrnet_train_folds.csv', dtype={'id': str}), 'valid': pd.read_csv(TAB + 'mrnet_test.csv', dtype={'id': str})}
Y = {s: torch.tensor(lab[s][TASKS].values, dtype=torch.float32, device=dev) for s in lab}
DATA = {}
def load_enc(enc):
    if enc in DATA: return DATA[enc]
    X, M = {}, {}
    for p in PLANES:
        tr = torch.load(f'{FEAT}mrnet_train_{p}_{enc}.pt'); va = torch.load(f'{FEAT}mrnet_valid_{p}_{enc}.pt')
        smax = max(max(len(t) for t in tr.values()), max(len(t) for t in va.values()))
        Xt, Mt = pad_stack(tr, lab['train'].id.tolist(), smax); Xv, Mv = pad_stack(va, lab['valid'].id.tolist(), smax)
        X[p] = torch.cat([Xt, Xv]).to(dev); M[p] = torch.cat([Mt, Mv]).to(dev)
    DATA[enc] = (X, M); return DATA[enc]
X, M = load_enc('r18')
YA = torch.cat([Y['train'], Y['valid']]); NTR = len(lab['train']); TEST = torch.arange(NTR, len(YA))
strat = (lab['train'][TASKS].values * [4, 2, 1]).sum(1)
print({p: tuple(X[p].shape) for p in PLANES})
""")
code("""
def run(name, kind='gated', T=3, enc='r18', planes=PLANES, seeds=(0, 1, 2), **kw):
    X, M = load_enc(enc); X = {p: X[p] for p in planes}; M = {p: M[p] for p in planes}
    d = X[planes[0]].shape[-1]; rows = []
    for seed in seeds:
        seed_all(seed); t0 = time.time()
        oof = np.zeros((NTR, 3)); test = np.zeros((len(TEST), 3)); attn = None
        for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(NTR), strat)):
            model = KneeMIL(d, planes, kind, T).to(dev)
            fit(model, X, M, YA, torch.tensor(a), torch.tensor(b), **kw)
            oof[b] = predict(model, X, M, torch.tensor(b))
            pt, at = predict(model, X, M, TEST, return_attn=True); test += pt / 5
            if at: attn = {p: (attn[p] if attn else 0) + at[p].numpy() / 5 for p in at}
            if seed == seeds[0] and k == 0: torch.save(model.state_dict(), f'{OUT}results/{name}_seed{seed}_fold0.pt')
        np.save(f'{OUT}results/{name}_seed{seed}_test.npy', test); np.save(f'{OUT}results/{name}_seed{seed}_oof.npy', oof)
        if attn: np.savez_compressed(f'{OUT}results/{name}_seed{seed}_attn.npz', **attn)
        cv, te = aucs(YA[:NTR].cpu().numpy(), oof), aucs(Y['valid'].cpu().numpy(), test)
        rows.append({'model': name, 'seed': seed, **{f'cv_{t}': v for t, v in zip(TASKS, cv)}, **{f'test_{t}': v for t, v in zip(TASKS, te)},
                     'test_mean': np.mean(te), 'params': sum(p.numel() for p in model.parameters()), 'min': round((time.time() - t0) / 60, 1)})
        print(name, seed, ' '.join(f'{t}={v:.3f}' for t, v in zip(TASKS, te)), f'| mean {np.mean(te):.3f}')
    return pd.DataFrame(rows)

def summary(df):
    cols = [c for c in df.columns if c.startswith('test_') or c.startswith('cv_')]
    g = df.groupby('model', sort=False)[cols].agg(['mean', 'std'])
    return pd.DataFrame({c: g[c]['mean'].map('{:.3f}'.format) + ' ± ' + g[c]['std'].map('{:.3f}'.format) for c in cols}).assign(params=df.groupby('model', sort=False).params.first())
""")
md("## E1 · Baselines and E2 · proposed model (ResNet-18 features)")
code("""
res = []
for name, kind, T in [('B1_mean', 'mean', 1), ('B2_max', 'max', 1), ('B3_bigru', 'gru', 1), ('B4_transformer', 'transformer', 1),
                      ('B5_attn', 'attn', 1), ('B6_gated_shared', 'gated', 1), ('P_gated_taskwise', 'gated', 3)]:
    res.append(run(name, kind, T))
E12 = pd.concat(res); E12.to_csv(OUT + 'results/E1_E2_runs.csv', index=False)
summary(E12)
""")
md("## E3 · Ablations of the proposed model")
code("""
res = [run('A1_dinov2_features', enc='dinov2s'),
       run('A2_no_pos_weight', pos_weight=False),
       run('A3_no_slice_drop', slice_drop=0),
       run('A4_axial_only', planes=['axial']), run('A5_coronal_only', planes=['coronal']), run('A6_sagittal_only', planes=['sagittal']),
       run('A7_plain_attn_taskwise', kind='attn', T=3)]
E3 = pd.concat(res); E3.to_csv(OUT + 'results/E3_runs.csv', index=False)
summary(pd.concat([E12[E12.model == 'P_gated_taskwise'], E3]))
""")
code("""
allres = pd.concat([E12, E3]); allres.to_csv(OUT + 'results/E1_E2_E3_runs.csv', index=False)
s = summary(allres); s.to_csv(OUT + 'results/E1_E2_E3_summary.csv'); s
""")
nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}
json.dump(nb, open('02_mrnet_models.ipynb','w'), indent=1)
