import json
cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip()})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip()})
md("""
# 08 · Improving Grad-CAM localisation (E4e)
Notebook 04 found that Grad-CAM from ResNet-18 **layer4 (7×7 map)** points inside the radiologist box only for the ACL and only after fine-tuning; meniscal boxes are smaller than one 7×7 cell.
Here we test whether higher-resolution and alternative CAMs fix this, on the **same fastMRI+ lesion slices**:

* **Layers:** layer4 (7×7), layer3 (14×14), layer2 (28×28), and a **fused LayerCAM** (layer2+3+4, each normalised, averaged).
* **Methods:** Grad-CAM, Grad-CAM++, HiResCAM, LayerCAM.
* **Encoders:** (a) **frozen ImageNet ResNet-18 + fastMRI+-trained task-wise attention head** (notebook 03 fold models, out-of-fold), (b) **fine-tuned ResNet-18 from MRNet** (notebook 05 P, 3 seeds, CAMs averaged over seeds).
* **Attention-gated CAM:** scores restricted to lesion slices that the model's own attention ranks in its top 3, and an end-to-end 3-D score: top-1 attention slice is a lesion slice **and** the CAM peak lies in (or within 15 px of) the box.

Metrics: pointing hit (CAM maximum inside a box), pointing within 15 px, CAM energy inside the box, each with its chance level (box area fraction). Boxes use the flipped frame of the official fastMRI+ example (FLIP=True, confirmed in notebook 04).
Nothing here is tuned on MRNet test data; fastMRI+ fold models are applied out-of-fold.
""")
for f in ['mil.py', 'camlib.py']:
    code(f"%%writefile {f}\n" + open(f).read())
code("""
import os, sys, glob, time, numpy as np, pandas as pd, torch, torch.nn.functional as F
lib = sorted(glob.glob('/kaggle/input/**/kneelib.py', recursive=True)); sys.path.insert(1, os.path.dirname(lib[0])); sys.path.insert(0, '/kaggle/working')
from kneelib import *
from mil import KneeMIL
from camlib import *
def find(pat): return sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))[0]
TAB = os.path.dirname(find('tables/fastmri_plus_exams.csv')) + '/'
R3 = os.path.dirname(find('results/E4_exam_auc.csv')) + '/'   # notebook 03 (fastMRI+) fold models
R5 = os.path.dirname(find('e2e/P_s0.pt')) + '/'
RES = '/kaggle/working/results/'; FIG = '/kaggle/working/figures/'; os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
MEN = ['Meniscus Tear', 'Displaced Meniscal Tissue']; ACL = ['Ligament - ACL High Grade Sprain']
exams = pd.read_csv(TAB + 'fastmri_plus_exams.csv'); boxes = pd.read_csv(TAB + 'fastmri_plus_boxes.csv')
path = fastmri_index(); print(len(exams), 'volumes', R3, R5)
dev = 'cuda'
frozen = frozen_r18().to(dev).eval()
for p in frozen.parameters(): p.requires_grad = False
heads = {}
for k in range(5):
    m = KneeMIL(512, ['coronal'], 'gated', 3).to(dev).eval(); m.load_state_dict(torch.load(f'{R3}P_gated_taskwise_seed0_fold{k}.pt', map_location=dev)); heads[k] = m
ft = []
for s in range(3):
    e = E2E().to(dev); e.load_state_dict(torch.load(f'{R5}P_s{s}.pt', map_location=dev)); e.eval(); ft.append(e)
    for p in e.parameters(): p.requires_grad = False
print('models loaded')
""")
code("""
def explain(bb, mil, x, t, full_head):
    xx = x.clone().requires_grad_(True)
    f, acts = hooked_forward(bb, xx)
    logit, a = coronal_logit(mil, f, t, full_head)
    logit.backward()
    cams = cams_from(acts)
    return cams, a.detach()

def score_volume(cams_list, att, bx, slices_needed):
    # cams_list: list over models of dict name->(S,h,w); returns name -> (S',320,320) averaged normalised maps for needed slices
    out = {}
    idx = torch.tensor(slices_needed, device=dev)
    for name in cams_list[0]:
        out[name] = torch.stack([up_norm(c[name][idx]) for c in cams_list]).mean(0)
    out['Fused LayerCAM L2+L3+L4'] = (out['LayerCAM L2'] + out['LayerCAM L3'] + out['LayerCAM L4']) / 3
    return out

rows, vol_rows = [], []
todo = exams.index[(exams.meniscus > 0) | (exams.acl > 0)].tolist(); t0 = time.time()
for n_done, i in enumerate(todo):
    f = exams.file[i]; vol, _ = load_fastmri(path[f]); x = prep(vol).to(dev); S = len(x)
    for t, task, lab in [(2, 'meniscus', MEN), (1, 'acl', ACL)]:
        if exams.loc[i, task] == 0: continue
        bx = boxes[(boxes.file == f) & boxes.label.isin(lab)]
        les = sorted(int(s) for s in bx['slice'].unique() if s < S)
        if not les: continue
        for enc in ['frozen + fastMRI+ head', 'fine-tuned (MRNet)']:
            if enc.startswith('frozen'):
                c, a = explain(frozen, heads[int(exams.fold[i])], x, t, False); cl, att = [c], a
            else:
                cl, aa = [], []
                for e in ft:
                    c, a = explain(e.bb, e.mil, x, t, True); cl.append(c); aa.append(a)
                att = torch.stack(aa).mean(0)
            top = att.argsort(descending=True).cpu().numpy()
            top1, top3 = int(top[0]), set(int(v) for v in top[:3])
            need = sorted(set(les) | {top1})
            maps = score_volume(cl, att, bx, need)
            for name, mp in maps.items():
                mp = mp.cpu().numpy()
                for j, s in enumerate(need):
                    bm0 = box_masks(bx[bx['slice'] == s]) if s in les else None
                    if s in les:
                        bm15 = box_masks(bx[bx['slice'] == s], tol=15)
                        y, xq = np.unravel_index(np.argmax(mp[j]), mp[j].shape); e = mp[j].sum()
                        rows.append({'encoder': enc, 'method': name, 'task': task, 'file': f, 'slice': s, 'in_top3_attention': s in top3,
                                     'hit': bool(bm0[y, xq]), 'hit_tol15': bool(bm15[y, xq]), 'energy_in_box': float(mp[j][bm0].sum() / e) if e > 0 else np.nan,
                                     'chance': float(bm0.mean()), 'chance_tol15': float(bm15.mean()), 'centre_hit': bool(bm0[160, 160]), 'centre_hit_tol15': bool(bm15[160, 160])})
                    if s == top1:
                        ok = False
                        if s in les:
                            bm15 = box_masks(bx[bx['slice'] == s], tol=15); y, xq = np.unravel_index(np.argmax(mp[j]), mp[j].shape); ok = bool(bm15[y, xq])
                        vol_rows.append({'encoder': enc, 'method': name, 'task': task, 'file': f, 'top1_is_lesion': s in les, 'top1_and_cam_tol15': ok})
    torch.cuda.empty_cache()
    if n_done % 25 == 0: print(n_done, '/', len(todo), f'{(time.time() - t0) / 60:.1f} min', flush=True)
PG = pd.DataFrame(rows); VR = pd.DataFrame(vol_rows)
PG.to_csv(RES + 'E4e_cam_pointing.csv', index=False); VR.to_csv(RES + 'E4e_cam_3d.csv', index=False)
print('done', len(PG), 'slice rows', f'{(time.time() - t0) / 60:.1f} min')
""")
md("## Results: pointing on all radiologist lesion slices")
code("""
agg = {'hit': 'mean', 'hit_tol15': 'mean', 'energy_in_box': 'mean', 'chance': 'mean', 'chance_tol15': 'mean', 'centre_hit_tol15': 'mean', 'slice': 'size'}
E4e = PG.groupby(['task', 'encoder', 'method']).agg(agg).rename(columns={'slice': 'n'}).round(3)
E4e['tol15_x_chance'] = (E4e.hit_tol15 / E4e.chance_tol15).round(1)
E4e.to_csv(RES + 'E4e_cam_summary.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
for task in ['acl', 'meniscus']:
    print(task); print(E4e.loc[task].sort_values('hit_tol15', ascending=False).to_string())
""")
md("## Attention-gated CAM: only lesion slices in the model's top-3 attention, and end-to-end 3-D localisation")
code("""
G3 = PG[PG.in_top3_attention].groupby(['task', 'encoder', 'method']).agg(agg).rename(columns={'slice': 'n'}).round(3)
G3.to_csv(RES + 'E4e_cam_top3_attention.csv')
V3 = VR.groupby(['task', 'encoder', 'method'])[['top1_is_lesion', 'top1_and_cam_tol15']].mean().round(3)
V3['n_volumes'] = VR.groupby(['task', 'encoder', 'method']).size(); V3.to_csv(RES + 'E4e_cam_3d_summary.csv')
best = E4e.reset_index().sort_values('hit_tol15', ascending=False).groupby(['task', 'encoder']).head(1)
best.to_csv(RES + 'E4e_best_per_encoder.csv', index=False)
print(best.to_string()); print(); print(G3.reset_index().merge(best[['task', 'encoder', 'method']]).to_string()); print(); print(V3.reset_index().merge(best[['task', 'encoder', 'method']]).to_string())
""")
code("""
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
for ax, task in zip(axs, ['acl', 'meniscus']):
    d = E4e.loc[task].reset_index()
    d = d[d.method.str.contains('Grad-CAM L4|Grad-CAM L3|Grad-CAM\\\\+\\\\+ L3|HiResCAM L3|LayerCAM L2|LayerCAM L3|Fused', regex=True)]
    for j, enc in enumerate(d.encoder.unique()):
        e = d[d.encoder == enc]
        ax.bar(np.arange(len(e)) + j * 0.4, e.hit_tol15, 0.4, label=enc)
        ax.set_xticks(np.arange(len(e)) + 0.2); ax.set_xticklabels(e.method, rotation=35, ha='right')
    ax.axhline(d.chance_tol15.mean(), ls='--', c='gray', label='chance (box ±15 px area)')
    ax.set_title(f'{task}: CAM peak within 15 px of radiologist box'); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG + 'fig_cam_improvement.png', dpi=150); plt.show()
""")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open('08_cam_improvement.ipynb', 'w'), indent=1)
print('ok', len(cells))
