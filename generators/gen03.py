import json
fm = open('fmloc.py').read(); mil = open('mil.py').read()
cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip()})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip()})
md("""
# 03 · fastMRI+ radiologist-validated slice localisation (E4), faithfulness (E5), label-efficient attention guidance (E6), triage (E7)
Coronal fastMRI knee volumes with fastMRI+ radiologist boxes. Exam labels: abnormal (any finding), ACL tear (high-grade sprain), meniscal tear (tear or displaced tissue).
Protocol: **patient-grouped** 5-fold CV (test fold k, early-stopping fold k+1, train on the other three), seeds 0/1/2, out-of-fold predictions and attention for every volume.

* **RQ1 / E4** – does attention learnt from exam labels only land on the slices radiologists marked? (hit@1, hit@3, recall@|G|, within-volume slice AUC, ±1-slice tolerance)
* **RQ2 / E5** – faithfulness vs plausibility of 5 slice rankings: attention, grad×feature, Grad-CAM energy (notebook 04), centre-out prior, random; deletion / insertion curves
* **RQ3 / E6** – attention guidance L = BCE + λ·KL(q‖a) with slice labels for 0/5/10/25/100 % of training positives, λ ∈ {0.1, 0.5, 1.0}
* **RQ4 / E7** – triage: slices a reader views in model order before reaching the first annotated slice
""")
code("%%writefile mil.py\n" + mil)
code("%%writefile fmloc.py\n" + fm)
code("""
import os, sys, glob, time
lib = sorted(glob.glob('/kaggle/working/kneelib.py') + glob.glob('/kaggle/input/**/kneelib.py', recursive=True))
sys.path.insert(1, os.path.dirname(lib[0]))
from kneelib import *
from mil import *
from fmloc import *
import matplotlib.pyplot as plt
SRC = os.path.dirname(os.path.dirname(sorted(glob.glob('/kaggle/input/**/feats/fastmri_r18.pt', recursive=True))[0])) + '/'
RES = OUT + 'results/'; os.makedirs(RES, exist_ok=True); os.makedirs(OUT + 'figures', exist_ok=True)
exams = pd.read_csv(SRC + 'tables/fastmri_plus_exams.csv'); boxes = pd.read_csv(SRC + 'tables/fastmri_plus_boxes.csv')
print(len(exams), 'volumes |', exams[FM_TASKS].sum().to_dict(), '| folds', exams.fold.value_counts().sort_index().tolist())
DATA = {enc: build_fm(torch.load(f'{SRC}feats/fastmri_{enc}.pt'), exams, boxes) for enc in ['r18', 'dinov2s']}
X, M, Y, G, folds = DATA['r18']; Yn = Y.cpu().numpy()
""")
md("## E4 · Weakly supervised attention (exam labels only) vs radiologist slices")
code("""
runs = {}
for name, kind, T, enc in [('B1_mean', 'mean', 1, 'r18'), ('B6_gated_shared', 'gated', 1, 'r18'),
                           ('P_gated_taskwise', 'gated', 3, 'r18'), ('P_gated_taskwise_dinov2', 'gated', 3, 'dinov2s')]:
    Xe, Me, Ye, Ge, fe = DATA[enc]
    runs[name] = run_fm(name, Xe, Me, Ye, Ge, fe, kind=kind, T=T, out=RES)
E4_auc = pd.concat([r[0] for r in runs.values()]); E4_auc.to_csv(RES + 'E4_exam_auc.csv', index=False)
for name, r in runs.items(): np.save(f'{RES}{name}_oof.npy', r[1]); np.save(f'{RES}{name}_attn.npy', r[2].astype(np.float16))
E4_auc.groupby('model', sort=False)[[c for c in E4_auc if c.startswith('auc_')]].agg(['mean', 'std']).round(3)
""")
code("""
def loc_table(rankings, tasks=(2, 1, 0), tol=(0, 1)):
    rows = []
    for rname, sc in rankings.items():
        for t in tasks:
            for tl in tol:
                for s in range(sc.shape[0]) if sc.ndim == 4 else [None]:
                    score = sc[s][:, t] if s is not None else sc
                    lm = loc_metrics(score, G, M, Yn, t, tol=tl)
                    rows.append({'ranking': rname, 'task': FM_TASKS[t], 'tol': tl, 'seed': s, 'n': len(lm),
                                 **lm[['hit@1', 'hit@3', 'recall@|G|', 'slice_auc', 'slices_to_first']].mean().to_dict()})
    return pd.DataFrame(rows)

rank = {'attention (P, task-wise)': runs['P_gated_taskwise'][2], 'attention (B6, shared)': runs['B6_gated_shared'][2],
        'attention (P, DINOv2)': runs['P_gated_taskwise_dinov2'][2]}
E4 = loc_table(rank)
for t in (2, 1, 0):
    for rn, sc in reference_rankings(G, M, t).items():
        lm = loc_metrics(sc, G, M, Yn, t); lm1 = loc_metrics(sc, G, M, Yn, t, tol=1)
        for tl, l in [(0, lm), (1, lm1)]:
            E4 = pd.concat([E4, pd.DataFrame([{'ranking': rn, 'task': FM_TASKS[t], 'tol': tl, 'seed': None, 'n': len(l),
                                               **l[['hit@1', 'hit@3', 'recall@|G|', 'slice_auc', 'slices_to_first']].mean().to_dict()}])])
E4.to_csv(RES + 'E4_localisation_runs.csv', index=False)
E4s = E4.drop(columns='seed').groupby(['task', 'tol', 'ranking'], sort=False).agg(['mean', 'std']).round(3)
E4s.to_csv(RES + 'E4_localisation_summary.csv'); E4s
""")
md("## E6 · Label-efficient attention guidance (budget × λ)")
code("""
E6 = [runs['P_gated_taskwise'][0].assign(budget=0, **{'lambda': 0})]; E6_att = {(0, 0): runs['P_gated_taskwise'][2]}
for budget in [0.05, 0.10, 0.25, 1.0]:
    r = run_fm(f'G_b{int(budget*100)}_l0.5', X, M, Y, G, folds, budget=budget, lam=0.5); E6.append(r[0]); E6_att[(budget, 0.5)] = r[2]
for lam in [0.1, 1.0]:
    r = run_fm(f'G_b25_l{lam}', X, M, Y, G, folds, budget=0.25, lam=lam); E6.append(r[0]); E6_att[(0.25, lam)] = r[2]
E6 = pd.concat(E6)
for (b, l), A in E6_att.items(): np.save(f'{RES}G_b{int(b*100)}_l{l}_attn.npy', A.astype(np.float16))
rows = []
for (b, l), A in E6_att.items():
    for s in range(A.shape[0]):
        for t in (2, 1):
            lm = loc_metrics(A[s][:, t], G, M, Yn, t)
            rows.append({'budget': b, 'lambda': l, 'seed': s, 'task': FM_TASKS[t], **lm[['hit@1', 'hit@3', 'recall@|G|', 'slice_auc', 'slices_to_first']].mean().to_dict()})
E6loc = pd.DataFrame(rows).merge(E6[['budget', 'lambda', 'seed', 'auc_acl', 'auc_meniscus']], on=['budget', 'lambda', 'seed'])
E6loc.to_csv(RES + 'E6_guidance_runs.csv', index=False)
E6s = E6loc.drop(columns='seed').groupby(['task', 'budget', 'lambda']).agg(['mean', 'std']).round(3); E6s.to_csv(RES + 'E6_guidance_summary.csv'); E6s
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
d = E6loc[(E6loc['lambda'].isin([0, 0.5])) & (E6loc.task == 'meniscus')].drop(columns=['task', 'lambda', 'seed']).groupby('budget').agg(['mean', 'std'])
for a, m in zip(ax, ['hit@1', 'slice_auc', 'auc_meniscus']):
    a.errorbar(d.index * 100, d[m]['mean'], d[m]['std'], marker='o', capsize=4); a.set_xscale('symlog', linthresh=5)
    a.set_xlabel('% of training positives with slice labels'); a.set_title(m.replace('auc_meniscus', 'exam AUC (meniscus)')); a.grid(alpha=.3)
plt.suptitle('E6: label-efficient attention guidance (λ = 0.5), mean ± SD over 3 seeds'); plt.tight_layout()
plt.savefig(OUT + 'figures/fig_E6_guidance.png', dpi=200); plt.show()
""")
md("## E5 · Faithfulness: deletion / insertion curves on meniscus-positive volumes (seed 0 fold models)")
code("""
t = 2; curves = []
for k in range(5):
    te = np.where((folds == k) & (Yn[:, t] > 0))[0]
    model = KneeMIL(X['coronal'].shape[-1], ['coronal'], 'gated', 3).to('cuda')
    model.load_state_dict(torch.load(f'{RES}P_gated_taskwise_seed0_fold{k}.pt'))
    sc = {'attention': runs['P_gated_taskwise'][2][0][:, t], 'grad x feature': np.zeros_like(runs['P_gated_taskwise'][2][0][:, t])}
    sc['grad x feature'][te] = grad_x_feature(model, X, M, torch.tensor(te), t)[:, :sc['attention'].shape[1]]
    sc.update({k2: v for k2, v in reference_rankings(G, M, t).items()})
    sc['radiologist slices (oracle)'] = G[:, t].cpu().numpy() + 1e-3 * runs['P_gated_taskwise'][2][0][:, t]
    for rn, s in sc.items():
        for ins in (False, True):
            curves.append({'fold': k, 'ranking': rn, 'mode': 'insertion' if ins else 'deletion', 'curve': deletion_curve(model, X, M, te, s, t, insertion=ins)})
cv = pd.DataFrame(curves); cv['auc'] = cv.curve.map(lambda c: np.trapezoid(c, dx=1 / (len(c) - 1)))
E5 = cv.groupby(['mode', 'ranking']).auc.agg(['mean', 'std']).round(3); E5.to_csv(RES + 'E5_faithfulness.csv'); E5
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for a, mode in zip(ax, ['deletion', 'insertion']):
    for rn, grp in cv[cv['mode'] == mode].groupby('ranking'):
        c = np.stack(grp.curve.values).mean(0); a.plot(np.linspace(0, 100, len(c)), c, marker='.', label=rn)
    a.set_xlabel(f'% of slices {"removed" if mode == "deletion" else "kept"} (in ranking order)'); a.set_ylabel('mean P(meniscal tear)'); a.set_title(mode); a.grid(alpha=.3)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT + 'figures/fig_E5_deletion_insertion.png', dpi=200); plt.show()
""")
md("## E7 · Triage: slices viewed before the first radiologist-marked slice")
code("""
rows = []
for t in (2, 1):
    srcs = {'attention (P)': runs['P_gated_taskwise'][2][0][:, t], 'attention (guided 25%)': E6_att[(0.25, 0.5)][0][:, t], **reference_rankings(G, M, t)}
    seq = np.zeros_like(srcs['random']); Mn = M['coronal'].cpu().numpy()
    for i in range(len(seq)): seq[i, :int(Mn[i].sum())] = -np.arange(int(Mn[i].sum()))
    srcs['sequential (slice 1 → n)'] = seq
    for rn, s in srcs.items():
        lm = loc_metrics(s, G, M, Yn, t)
        rows.append({'task': FM_TASKS[t], 'order': rn, 'n': len(lm), 'median slices to first': lm.slices_to_first.median(),
                     'mean': lm.slices_to_first.mean().round(2), 'found within 3 slices (%)': (lm.slices_to_first <= 3).mean().round(3) * 100,
                     'mean slices in volume': lm.n_slices.mean().round(1)})
E7 = pd.DataFrame(rows); E7.to_csv(RES + 'E7_triage.csv', index=False); E7
""")
code("""
import shutil; shutil.copy(lib[0], OUT + 'kneelib.py')
sorted(os.listdir(RES))[:40]
""")
nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}
json.dump(nb, open('03_fastmri_localisation.ipynb','w'), indent=1)
