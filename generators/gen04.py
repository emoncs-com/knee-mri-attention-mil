import json
cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip()})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip()})
md("""
# 04 · Grad-CAM evaluation, cross-dataset & external tests, efficiency, statistics
* **E4b – Grad-CAM vs radiologist boxes (fastMRI+):** Grad-CAM computed through the whole pipeline (ResNet-18 layer4 → slice attention → task logit); pointing game, CAM energy inside boxes, chance level; Grad-CAM slice energy as a 5th slice-ranking source.
* **E5b – faithfulness of the Grad-CAM slice ranking** (deletion / insertion, same protocol as notebook 03).
* **E8 – generalisation:** MRNet coronal model → fastMRI+ (zero-shot exam AUC + localisation); MRNet sagittal model → KneeMRI ACL (external test).
* **E9 – efficiency:** parameters, GFLOPs and T4 latency per exam.
* **Statistics on the MRNet test set:** seed-ensemble AUC with 1,000× bootstrap 95% CI, DeLong test of the proposed model against every baseline with Holm correction, Youden operating point chosen on out-of-fold predictions; ROC figure.

Inputs: outputs of notebooks 01, 02 and 03.
""")
for f in ['mil.py', 'fmloc.py', 'gradcam.py', 'stats.py']:
    code(f"%%writefile {f}\n" + open(f).read())
code("""
import os, sys, glob, time
lib = sorted(glob.glob('/kaggle/working/kneelib.py') + glob.glob('/kaggle/input/**/kneelib.py', recursive=True)); sys.path.insert(1, os.path.dirname(lib[0]))
from kneelib import *
from mil import *
from fmloc import *
from gradcam import *
from stats import *
import matplotlib.pyplot as plt, matplotlib.patches as patches
def find(pat): return sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))[0]
D1 = os.path.dirname(os.path.dirname(find('feats/fastmri_r18.pt'))) + '/'
R2 = os.path.dirname(find('results/E1_E2_E3_runs.csv')) + '/'
R3 = os.path.dirname(find('results/E4_exam_auc.csv')) + '/'
RES = OUT + 'results/'; FIG = OUT + 'figures/'; os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
FLIP = True    # fastMRI+ official example.ipynb flips the image up-down (img[:, ::-1, :]) before drawing boxes, so boxes live in the flipped frame
exams = pd.read_csv(D1 + 'tables/fastmri_plus_exams.csv'); boxes = pd.read_csv(D1 + 'tables/fastmri_plus_boxes.csv')
X, M, Y, G, folds = build_fm(torch.load(D1 + 'feats/fastmri_r18.pt'), exams, boxes); Yn = Y.cpu().numpy()
ATT = np.load(R3 + 'P_gated_taskwise_attn.npy').astype(np.float32)          # (seeds, N, 3, S)
path = fastmri_index(); print(D1, R2, R3, len(exams))
""")
md("## E4b · Grad-CAM pointing game on radiologist boxes (meniscus and ACL positives, fold models of seed 0)")
code("""
body = R18Body().cuda(); rows, energy = [], np.zeros(ATT.shape[1:], np.float32); keep_examples = []
models = {}
for k in range(5):
    m = KneeMIL(512, ['coronal'], 'gated', 3).cuda(); m.load_state_dict(torch.load(f'{R3}P_gated_taskwise_seed0_fold{k}.pt')); models[k] = m
todo = np.where((Yn[:, 2] > 0) | (Yn[:, 1] > 0))[0]
t0 = time.time()
for n_done, i in enumerate(todo):
    f = exams.file[i]; vol, _ = load_fastmri(path[f]); x = prep(vol)
    for t in (2, 1):
        if Yn[i, t] == 0: continue
        cam, a, p = gradcam_volume(body, models[folds[i]], x, 'coronal', t)
        energy[i, t, :len(cam)] = cam.sum((1, 2)).cpu().numpy()
        up = upsample(cam).cpu().numpy(); lab = TASK_LABELS[FM_TASKS[t]]
        bx = boxes[(boxes.file == f) & boxes.label.isin(lab)]
        top1 = int(a.argmax())
        for s in sorted(bx['slice'].unique()):
            bm = box_mask(bx[bx['slice'] == s], flip=FLIP); hit, inbox, chance = pointing(up[s], bm)
            cy, cx = 160, 160
            rows.append({'file': f, 'task': FM_TASKS[t], 'slice': s, 'is_top1_attention': s == top1, 'pointing_hit': hit,
                         'energy_in_box': inbox, 'chance_hit': chance, 'centre_hit': bool(bm[cy, cx])})
        if t == 2 and len(keep_examples) < 4 and top1 in set(bx['slice']):
            keep_examples.append((f, vol, up, a.cpu().numpy(), bx, top1))
    if n_done % 50 == 0: print(n_done, '/', len(todo), f'{(time.time() - t0) / 60:.1f} min')
PG = pd.DataFrame(rows); PG.to_csv(RES + 'E4b_gradcam_pointing.csv', index=False); np.save(RES + 'gradcam_slice_energy.npy', energy)
E4b = PG.groupby('task')[['pointing_hit', 'energy_in_box', 'chance_hit', 'centre_hit']].mean().round(3)
E4b['n_slices'] = PG.groupby('task').size(); E4b.to_csv(RES + 'E4b_gradcam_summary.csv'); E4b
""")
code("""
rows = []
for t in (2, 1):
    for rn, sc in [('attention (P)', ATT[0][:, t]), ('Grad-CAM slice energy', energy[:, t])]:
        lm = loc_metrics(sc, G, M, Yn, t)
        rows.append({'task': FM_TASKS[t], 'ranking': rn, 'n': len(lm), **lm[['hit@1', 'hit@3', 'recall@|G|', 'slice_auc', 'slices_to_first']].mean().round(3).to_dict()})
E4c = pd.DataFrame(rows); E4c.to_csv(RES + 'E4c_attention_vs_gradcam_ranking.csv', index=False); E4c
""")
code("""
fig, ax = plt.subplots(len(keep_examples), 3, figsize=(15, 4.4 * len(keep_examples)))
for r, (f, vol, up, a, bx, top1) in enumerate(keep_examples):
    n = len(a); gt = np.zeros(n); gt[bx['slice'].unique()] = 1
    ax[r, 0].bar(range(n), a[:n], color=['tab:red' if g else 'tab:blue' for g in gt]); ax[r, 0].set_title(f'{f}: attention per slice (red = radiologist slices)')
    img = vol[top1]; ax[r, 1].imshow(img, cmap='gray', vmax=np.percentile(img, 99.5)); ax[r, 1].set_title(f'top-1 attention slice {top1}')
    ax[r, 2].imshow(img, cmap='gray', vmax=np.percentile(img, 99.5)); ax[r, 2].imshow(up[top1], cmap='jet', alpha=.4); ax[r, 2].set_title('Grad-CAM (meniscus) + radiologist box')
    for _, b in bx[bx['slice'] == top1].iterrows():
        y0 = 320 - b.y - b.height if FLIP else b.y
        for a_ in ax[r, 1:]: a_.add_patch(patches.Rectangle((b.x, y0), b.width, b.height, fill=False, ec='yellow', lw=1.5))
    for a_ in ax[r, 1:]: a_.axis('off')
plt.tight_layout(); plt.savefig(FIG + 'fig_qualitative_attention_gradcam.png', dpi=200); plt.show()
""")
md("## E5b · Faithfulness of the Grad-CAM slice ranking")
code("""
t = 2; curves = []
for k in range(5):
    te = np.where((folds == k) & (Yn[:, t] > 0))[0]
    for rn, s in [('attention', ATT[0][:, t]), ('Grad-CAM slice energy', energy[:, t])]:
        for ins in (False, True):
            curves.append({'fold': k, 'ranking': rn, 'mode': 'insertion' if ins else 'deletion', 'auc': np.trapezoid(deletion_curve(models[k], X, M, te, s, t, insertion=ins), dx=.1)})
E5b = pd.DataFrame(curves).groupby(['mode', 'ranking']).auc.agg(['mean', 'std']).round(3); E5b.to_csv(RES + 'E5b_gradcam_faithfulness.csv'); E5b
""")
md("## E8 · Generalisation: MRNet → fastMRI+ (coronal) and MRNet → KneeMRI (sagittal, ACL)")
code("""
rows = []
m = KneeMIL(512, ['coronal'], 'gated', 3).cuda(); m.load_state_dict(torch.load(R2 + 'A5_coronal_only_seed0_fold0.pt'))
p, a = predict(m, X, M, torch.arange(len(Yn)), return_attn=True)
for t, task in enumerate(FM_TASKS):
    auc, lo, hi = bootstrap_auc(Yn[:, t], p[:, t]); rows.append({'train': 'MRNet coronal', 'test': 'fastMRI+', 'task': task, 'n': len(Yn), 'pos': int(Yn[:, t].sum()), 'AUC': auc, 'CI95': f'{lo:.3f}-{hi:.3f}'})
lm = loc_metrics(a['coronal'].numpy()[:, 2], G, M, Yn, 2)
print('zero-shot meniscus localisation of the MRNet model on fastMRI+:', lm[['hit@1', 'hit@3', 'slice_auc']].mean().round(3).to_dict())
km = pd.read_csv(D1 + 'tables/kneemri_table.csv'); kf = torch.load(D1 + 'feats/kneemri_r18.pt')
Xk, Mk = pad_stack(kf, km.volumeFilename.tolist()); Xk, Mk = {'sagittal': Xk.cuda()}, {'sagittal': Mk.cuda()}
m = KneeMIL(512, ['sagittal'], 'gated', 3).cuda(); m.load_state_dict(torch.load(R2 + 'A6_sagittal_only_seed0_fold0.pt'))
pk = predict(m, Xk, Mk, torch.arange(len(km)))[:, 1]
for name, sel, y in [('ACL any tear (1,2 vs 0)', np.ones(len(km), bool), (km.aclDiagnosis > 0).values),
                     ('ACL complete rupture (2 vs 0)', (km.aclDiagnosis != 1).values, (km.aclDiagnosis == 2).values)]:
    auc, lo, hi = bootstrap_auc(y[sel].astype(int), pk[sel]); rows.append({'train': 'MRNet sagittal', 'test': 'KneeMRI', 'task': name, 'n': int(sel.sum()), 'pos': int(y[sel].sum()), 'AUC': auc, 'CI95': f'{lo:.3f}-{hi:.3f}'})
E8 = pd.DataFrame(rows).round(3); E8.to_csv(RES + 'E8_generalisation.csv', index=False); E8
""")
md("## E9 · Efficiency (full pipeline, one exam = 3 planes × 32 slices, Tesla T4, fp16)")
code("""
from torch.utils.flop_counter import FlopCounterMode
import torchvision
enc = torchvision.models.resnet18(weights=None); enc.fc = nn.Identity(); enc = enc.cuda().eval()
rows = []
for name, kind, T in [('B1_mean', 'mean', 1), ('B3_bigru', 'gru', 1), ('B4_transformer', 'transformer', 1), ('B6_gated_shared', 'gated', 1), ('P_gated_taskwise', 'gated', 3)]:
    mil_m = KneeMIL(512, PLANES, kind, T).cuda().eval(); x = torch.randn(96, 3, 224, 224, device='cuda')
    def full():
        f = enc(x).view(3, 32, 512); return mil_m({p: f[i:i + 1] for i, p in enumerate(PLANES)}, {p: torch.ones(1, 32, dtype=torch.bool, device='cuda') for p in PLANES})
    with FlopCounterMode(display=False) as fc, torch.no_grad(): full()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for _ in range(5): full()
        torch.cuda.synchronize(); ts = []
        for _ in range(30):
            t0 = time.time(); full(); torch.cuda.synchronize(); ts.append((time.time() - t0) * 1000)
    rows.append({'model': name, 'params_total_M': round((sum(p.numel() for p in enc.parameters()) + sum(p.numel() for p in mil_m.parameters())) / 1e6, 2),
                 'params_head_M': round(sum(p.numel() for p in mil_m.parameters()) / 1e6, 3), 'GFLOPs_per_exam': round(fc.get_total_flops() / 2e9, 1),
                 'latency_ms_T4': round(float(np.median(ts)), 1)})
E9 = pd.DataFrame(rows); E9.to_csv(RES + 'E9_efficiency.csv', index=False); E9
""")
md("## MRNet test set: seed-ensemble AUC, bootstrap CI, DeLong vs proposed, Youden operating point")
code("""
lab = pd.read_csv(D1 + 'tables/mrnet_test.csv', dtype={'id': str}); ytest = lab[TASKS].values; ytr = pd.read_csv(D1 + 'tables/mrnet_train_folds.csv', dtype={'id': str})[TASKS].values
runs = pd.read_csv(R2 + 'E1_E2_E3_runs.csv'); names = list(dict.fromkeys(runs.model))
P = {n: np.mean([np.load(f'{R2}{n}_seed{s}_test.npy') for s in range(3)], 0) for n in names}
O = {n: np.mean([np.load(f'{R2}{n}_seed{s}_oof.npy') for s in range(3)], 0) for n in names}
rows = []
for n in names:
    for t, task in enumerate(TASKS):
        auc, lo, hi = bootstrap_auc(ytest[:, t], P[n][:, t]); op = operating_point(ytest[:, t], P[n][:, t], youden(ytr[:, t], O[n][:, t]))
        _, _, pv = delong(ytest[:, t], P['P_gated_taskwise'][:, t], P[n][:, t]) if n != 'P_gated_taskwise' else (0, 0, np.nan)
        rows.append({'model': n, 'task': task, 'AUC': auc, 'CI95': f'{lo:.3f}-{hi:.3f}', **op, 'p_DeLong_vs_P': pv})
ST = pd.DataFrame(rows)
for task in TASKS:
    sel = (ST.task == task) & ST.p_DeLong_vs_P.notna(); ST.loc[sel, 'p_Holm'] = holm(ST.loc[sel, 'p_DeLong_vs_P'].values)
ST = ST.round(3); ST.to_csv(RES + 'MRNet_test_statistics.csv', index=False)
ST.pivot(index='model', columns='task', values='AUC').loc[names]
""")
code("ST")
code("""
from sklearn.metrics import roc_curve
show = ['B1_mean', 'B2_max', 'B4_transformer', 'B6_gated_shared', 'P_gated_taskwise']
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for t, task in enumerate(TASKS):
    for n in show:
        fpr, tpr, _ = roc_curve(ytest[:, t], P[n][:, t]); a = ST[(ST.model == n) & (ST.task == task)].AUC.item()
        ax[t].plot(fpr, tpr, lw=2.2 if n.startswith('P') else 1.2, label=f'{n} ({a:.3f})')
    ax[t].plot([0, 1], [0, 1], 'k--', lw=.8); ax[t].set_title(f'MRNet test: {task}'); ax[t].set_xlabel('1 - specificity'); ax[t].set_ylabel('sensitivity'); ax[t].legend(fontsize=8, loc='lower right')
plt.tight_layout(); plt.savefig(FIG + 'fig_roc_mrnet.png', dpi=200); plt.show()
""")
nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}
json.dump(nb, open('04_gradcam_generalisation_stats.ipynb','w'), indent=1)
