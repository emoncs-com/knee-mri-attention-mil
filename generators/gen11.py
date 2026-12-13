import json
cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip()})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip()})
md("""
# 11 · Reviewer-requested experiments (fastMRI+, cached frozen ResNet-18 features)
* **R1** guidance is not specific to task-wise attention: KL guidance on **B6 shared attention** (budgets 5/25/100 %)
* **R2** same-label-budget baselines: (a) **slice classifier** trained directly on the labelled slices (+ all slices of exam-negative volumes), (b) **MIL + instance-BCE head** (P with an extra per-slice classifier trained on the labelled slices, ranking by the instance head)
* **R3** patient-level bootstrap 95% CIs (2,000 resamples) for hit@1 / hit@3 / slice AUC, and paired differences
* **R4** qualitative figure: unguided vs guided attention with the radiologist box
Same patient-grouped 5-fold protocol, seeds 0/1/2 and the same labelled-exam draws as notebook 03.
""")
for f in ['mil.py', 'fmloc.py', 'stats.py']:
    code(f"%%writefile {f}\n" + open(f).read())
code("""
import os, sys, glob, time
lib = sorted(glob.glob('/kaggle/working/kneelib.py') + glob.glob('/kaggle/input/**/kneelib.py', recursive=True)); sys.path.insert(1, os.path.dirname(lib[0]))
from kneelib import *
from mil import *
from fmloc import *
from stats import *
import matplotlib.pyplot as plt, matplotlib.patches as patches, torch.nn as nn
def find(pat): return sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))[0]
D1 = os.path.dirname(os.path.dirname(find('feats/fastmri_r18.pt'))) + '/'
R3 = os.path.dirname(find('results/E4_exam_auc.csv')) + '/'
RES = OUT + 'results/'; FIG = OUT + 'figures/'; os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
exams = pd.read_csv(D1 + 'tables/fastmri_plus_exams.csv'); boxes = pd.read_csv(D1 + 'tables/fastmri_plus_boxes.csv')
X, M, Y, G, folds = build_fm(torch.load(D1 + 'feats/fastmri_r18.pt'), exams, boxes); Yn = Y.cpu().numpy(); N, S = Yn.shape[0], X['coronal'].shape[1]
OLD = {'P unguided': 'P_gated_taskwise_attn.npy', 'B6 unguided': 'B6_gated_shared_attn.npy'}
OLD.update({f'P guided {b}%': f'G_b{b}_l0.5_attn.npy' for b in (5, 10, 25, 100)})
RANK = {k: np.load(R3 + v).astype(np.float32) for k, v in OLD.items()}      # each (3 seeds, N, 3, S)
print(D1, R3, len(exams), {k: v.shape for k, v in RANK.items()}, 'patient' in exams.columns)
""")
md("## R1 · KL guidance on B6 (shared attention)")
code("""
t0 = time.time(); R1 = []
for b in (0.05, 0.25, 1.0):
    df, oof, att = run_fm(f'B6_G_b{int(b*100)}', X, M, Y, G, folds, budget=b, lam=0.5, kind='gated', T=1)
    RANK[f'B6 guided {int(b*100)}%'] = att; np.save(f'{RES}B6_G_b{int(b*100)}_attn.npy', att.astype(np.float16)); R1.append(df)
R1 = pd.concat(R1); R1.to_csv(RES + 'R1_B6_guided_auc.csv', index=False); print(f'{(time.time()-t0)/60:.1f} min'); R1
""")
md("## R2a · Slice classifier trained directly on the same labelled slices")
code("""
def picks(seed):
    # identical draw order to fmloc.run_fm -> same labelled exams per (seed, fold, task)
    rng = np.random.RandomState(seed); out = {}
    for k in range(5):
        tr = np.where((folds != k) & (folds != (k + 1) % 5))[0]
        for t in range(3):
            pos = tr[(G[tr, t].sum(-1) > 0).cpu().numpy()]
            out[(k, t)] = (tr, pos)
    return out, rng

def labelled_sets(seed, budget):
    rng = np.random.RandomState(seed); out = {}
    for k in range(5):
        tr = np.where((folds != k) & (folds != (k + 1) % 5))[0]
        for t in range(3):
            pos = tr[(G[tr, t].sum(-1) > 0).cpu().numpy()]
            out[(k, t)] = (tr, rng.choice(pos, int(round(budget * len(pos))), replace=False) if len(pos) else np.array([], int))
    return out

Xf = X['coronal'].float(); Mc = M['coronal']
def train_slice_clf(t, tr, lab, seed, epochs=40):
    torch.manual_seed(seed)
    neg = tr[Yn[tr, t] == 0]
    ex = np.concatenate([lab, neg]); xs = Xf[ex][Mc[ex]]; ys = torch.cat([G[lab, t][Mc[lab]], torch.zeros(int(Mc[neg].sum()), device=Xf.device)])
    net = nn.Sequential(nn.Dropout(0.25), nn.Linear(xs.shape[1], 256), nn.GELU(), nn.Dropout(0.25), nn.Linear(256, 1)).to(Xf.device)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); pw = ((1 - ys.mean()) / ys.mean()).clamp(max=50)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(xs), device=xs.device)
        for i in range(0, len(xs), 512):
            j = perm[i:i + 512]; loss = F.binary_cross_entropy_with_logits(net(xs[j])[:, 0], ys[j], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net

t0 = time.time()
for b in (0.05, 0.10, 0.25, 1.0):
    SC = np.full((3, N, 3, S), -1e4, np.float32)
    for seed in range(3):
        L = labelled_sets(seed, b)
        for k in range(5):
            te = np.where(folds == k)[0]
            for t in (1, 2):
                tr, lab = L[(k, t)]
                if len(lab) == 0: continue
                net = train_slice_clf(t, tr, lab, seed)
                with torch.no_grad(): s = net(Xf[te])[..., 0].masked_fill(~Mc[te], -1e4).cpu().numpy()
                SC[seed, te, t] = s
    RANK[f'Slice classifier {int(b*100)}%'] = SC; np.save(f'{RES}SC_b{int(b*100)}_score.npy', SC.astype(np.float16))
    print('slice classifier', b, f'{(time.time()-t0)/60:.1f} min')
""")
md("## R2b · MIL (P) + instance-BCE head on the labelled slices (instead of the KL loss)")
code("""
def run_ib(budget, seeds=(0, 1, 2), lam=0.5):
    INST = np.full((len(seeds), N, 3, S), -1e4, np.float32); ATTN = np.zeros((len(seeds), N, 3, S), np.float32); rows = []
    for si, seed in enumerate(seeds):
        seed_all(seed); L = labelled_sets(seed, budget); oof = np.zeros((N, 3))
        for k in range(5):
            te = np.where(folds == k)[0]; va = np.where(folds == (k + 1) % 5)[0]; tr = L[(k, 0)][0]
            labelled = torch.zeros(N, 3, dtype=torch.bool, device=Y.device)
            for t in range(3): labelled[L[(k, t)][1], t] = True
            model = KneeMIL(512, ['coronal'], 'gated', 3).to(Y.device); model.inst = nn.Linear(256, 3).to(Y.device)
            store = {}
            h = model.agg['coronal'].proj.register_forward_hook(lambda m, i, o: store.__setitem__('z', o))
            def guide(att, b):
                z = store['z']; s = model.inst(z).transpose(1, 2)           # (B,3,S)
                g = G[b][..., :s.shape[-1]]; use = labelled[b] & (g.sum(-1) > 0); valid = Mc[b][:, None, :].expand_as(s) & use[..., None]
                if not valid.any(): return s.sum() * 0
                yy = g[valid]; pw = ((1 - yy.mean()) / yy.mean().clamp(min=1e-3)).clamp(max=50)
                return lam * F.binary_cross_entropy_with_logits(s[valid], yy, pos_weight=pw)
            fit(model, X, M, Y, torch.tensor(tr), torch.tensor(va), guide=guide)
            p, a = predict(model, X, M, torch.tensor(te), return_attn=True); oof[te] = p; ATTN[si, te] = a['coronal'].numpy()
            model.eval()
            with torch.no_grad():
                for i in range(0, len(te), 128):
                    bb = te[i:i + 128]; model({'coronal': Xf[bb]}, {'coronal': Mc[bb]})
                    INST[si, bb] = model.inst(store['z']).transpose(1, 2).masked_fill(~Mc[bb][:, None], -1e4).cpu().numpy()
            h.remove()
        au = aucs(Yn, oof); rows.append({'budget': budget, 'seed': seed, **{f'auc_{t}': v for t, v in zip(FM_TASKS, au)}})
    return pd.DataFrame(rows), INST, ATTN

t0 = time.time(); R2b = []
for b in (0.05, 0.25, 1.0):
    df, inst, att = run_ib(b); R2b.append(df)
    RANK[f'MIL+instance-BCE {int(b*100)}%'] = inst; RANK[f'MIL+instance-BCE {int(b*100)}% (attention)'] = att
    np.save(f'{RES}IB_b{int(b*100)}_inst.npy', inst.astype(np.float16)); print('IB', b, f'{(time.time()-t0)/60:.1f} min', df.mean().round(3).to_dict())
R2b = pd.concat(R2b); R2b.to_csv(RES + 'R2b_IB_auc.csv', index=False); R2b.groupby('budget').mean().round(3)
""")
md("## R3 · Localisation table with patient-level bootstrap CIs and paired differences")
code("""
pat = exams.patient.values; RNG = np.random.RandomState(0); B = 2000
for k_, v in reference_rankings(G, M, 2).items(): pass
def per_volume(sc, t, tol=0):
    # mean over seeds of per-volume metrics; returns DataFrame indexed by volume
    sc = sc if sc.ndim == 4 else sc[None]
    L = [loc_metrics(sc[s][:, t], G, M, Yn, t, tol=tol).set_index('idx') for s in range(sc.shape[0])]
    return sum(l[['hit@1', 'hit@3', 'slice_auc', 'slices_to_first']].astype(float) for l in L) / len(L)
def boot(df, cols=('hit@1', 'hit@3', 'slice_auc')):
    p = pat[df.index.values]; up = np.unique(p); grp = {u: np.where(p == u)[0] for u in up}; out = {}
    stats_ = []
    for _ in range(B):
        idx = np.concatenate([grp[u] for u in RNG.choice(up, len(up))]); stats_.append(df.iloc[idx][list(cols)].mean().values)
    stats_ = np.array(stats_); m = df[list(cols)].mean().values
    for j, c in enumerate(cols): out[c] = m[j]; out[c + '_lo'] = np.nanpercentile(stats_[:, j], 2.5); out[c + '_hi'] = np.nanpercentile(stats_[:, j], 97.5)
    return out
ref = {t: reference_rankings(G, M, t) for t in (1, 2)}
rows, PV = [], {}
for t in (2, 1):
    for name, sc in list(RANK.items()) + [('Center-out', ref[t]['centre-out prior'][None, :, None].repeat(3, 2)), ('Random', ref[t]['random'][None, :, None].repeat(3, 2))]:
        if t == 1 and name.startswith('Slice') is False and False: pass
        pv = per_volume(sc, t); PV[(t, name)] = pv
        rows.append({'task': FM_TASKS[t], 'ranking': name, 'n': len(pv), **boot(pv)})
R3t = pd.DataFrame(rows); R3t.to_csv(RES + 'R3_localisation_CI.csv', index=False)
pd.set_option('display.width', 250); R3t.round(3)
""")
code("""
def paired(t, a, b, col='hit@1'):
    x, y = PV[(t, a)][col], PV[(t, b)][col]; d = (x - y).dropna(); p = pat[d.index.values]; up = np.unique(p); grp = {u: np.where(p == u)[0] for u in up}
    bs = [d.iloc[np.concatenate([grp[u] for u in RNG.choice(up, len(up))])].mean() for _ in range(B)]
    return {'task': FM_TASKS[t], 'A': a, 'B': b, 'metric': col, 'diff': d.mean(), 'lo': np.percentile(bs, 2.5), 'hi': np.percentile(bs, 97.5), 'P(diff<=0)': np.mean(np.array(bs) <= 0)}
pairs = []
for t in (2, 1):
    for bgt in (5, 25, 100):
        for other in [f'Slice classifier {bgt}%', f'MIL+instance-BCE {bgt}%', f'B6 guided {bgt}%']:
            for col in ('hit@1', 'slice_auc'): pairs.append(paired(t, f'P guided {bgt}%', other, col))
    pairs.append(paired(t, 'P guided 25%', 'P unguided')); pairs.append(paired(t, 'P guided 25%', 'B6 unguided')); pairs.append(paired(t, 'B6 guided 25%', 'B6 unguided'))
R3p = pd.DataFrame(pairs); R3p.to_csv(RES + 'R3_paired_differences.csv', index=False); R3p.round(3)
""")
code("""
# compact one-line dump of the key numbers (for copying into the paper)
key = R3t[R3t.ranking.str.match(r'^(P|B6|Slice|MIL\\+instance-BCE \\d+%$|Center|Random)')]
print('XX ' + ' | '.join(f"{r.task[:3]}:{r.ranking}:{r['hit@1']:.3f}[{r['hit@1_lo']:.3f}-{r['hit@1_hi']:.3f}]/{r['hit@3']:.3f}/{r['slice_auc']:.3f}[{r['slice_auc_lo']:.3f}-{r['slice_auc_hi']:.3f}]" for _, r in key.iterrows()).replace('=', ':'))
print('YY ' + ' | '.join(f"{r.task[:3]}:{r.A}>{r.B}:{r.metric}:{r['diff']:.3f}[{r.lo:.3f},{r.hi:.3f}]" for _, r in R3p.iterrows()).replace('=', ':'))
print('ZZ ' + str(R1.groupby('model').mean(numeric_only=True).round(3).to_dict()).replace('=', ':') + ' IB ' + str(R2b.groupby('budget').mean().round(3).to_dict()).replace('=', ':'))
""")
md("## R4 · Qualitative: unguided vs guided (25 %) attention on meniscus-positive volumes")
code("""
FLIP = True; path = fastmri_index()
U, Gd = RANK['P unguided'][0], RANK['P guided 25%'][0]; ex = []
for i in np.where(Yn[:, 2] > 0)[0]:
    n = int(Mc[i].sum()); g = G[i, 2, :n].cpu().numpy() > 0
    if g.sum() and not g[U[i, 2, :n].argmax()] and g[Gd[i, 2, :n].argmax()] and exams.file[i] in path: ex.append(i)
    if len(ex) == 3: break
assert ex, 'no example found'
fig, ax = plt.subplots(len(ex), 2, figsize=(10, 2.9 * len(ex)), gridspec_kw={'width_ratios': [1.7, 1]})
for r, i in enumerate(ex):
    n = int(Mc[i].sum()); g = G[i, 2, :n].cpu().numpy() > 0; f = exams.file[i]; vol, _ = load_fastmri(path[f])
    xs = np.arange(n); ax[r, 0].bar(xs - .2, U[i, 2, :n], .4, color='0.65', label='unguided')
    ax[r, 0].bar(xs + .2, Gd[i, 2, :n], .4, color='k', label='guided (25% labels)')
    for s in np.where(g)[0]: ax[r, 0].axvspan(s - .5, s + .5, color='tab:red', alpha=.15, lw=0)
    ax[r, 0].set_xlim(-.5, n - .5); ax[r, 0].set_ylabel('attention'); ax[r, 0].set_title(f'volume {r+1}: shaded = radiologist slices', fontsize=9)
    s1 = int(Gd[i, 2, :n].argmax()); img = vol[s1]; ax[r, 1].imshow(img, cmap='gray', vmax=np.percentile(img, 99.5))
    bx = boxes[(boxes.file == f) & boxes.label.isin(MENISCUS_LABELS) & (boxes['slice'] == s1)]
    for _, b in bx.iterrows():
        y0 = 320 - b.y - b.height if FLIP else b.y
        ax[r, 1].add_patch(patches.Rectangle((b.x, y0), b.width, b.height, fill=False, ec='yellow', lw=1.5))
    ax[r, 1].set_title(f'guided top-1 slice {s1} + radiologist box', fontsize=9); ax[r, 1].axis('off')
ax[0, 0].legend(fontsize=8); ax[-1, 0].set_xlabel('coronal slice')
plt.tight_layout(); plt.savefig(FIG + 'fig_qualitative_guidance.png', dpi=250); plt.show()
""")
code("import shutil; shutil.copy(lib[0], OUT + 'kneelib.py'); sorted(os.listdir(RES))")
nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}
json.dump(nb, open('11_reviewer_experiments.ipynb','w'), indent=1)
