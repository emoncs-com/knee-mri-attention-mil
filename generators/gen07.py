import json
st = open('stats.py').read()
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()})

md("""
# Attention-Guided Multi-Slice Aggregation with Radiologist-Validated Slice Localisation for Explainable ACL and Meniscal Tear Detection in Knee MRI
**Final thesis notebook**

This notebook is the single entry point of the thesis. It **does not train anything**: it loads the saved outputs of the nine experiment notebooks
(attached as inputs) and rebuilds every table and figure used in the report and paper, on CPU, in a few minutes.

| # | Notebook | What it produced |
|---|---|---|
| 01 | Data audit, preprocessing and feature cache | dataset tables, fixed patient-level splits, preprocessing / augmentation figures, frozen ResNet-18 & DINOv2 features |
| 02 | MRNet models (E1–E3) | frozen-feature aggregator comparison, 5-fold CV × 3 seeds |
| 03 | fastMRI+ localisation (E4–E7) | slice localisation vs radiologist boxes, few-label attention guidance, deletion/insertion faithfulness, triage |
| 04 | Grad-CAM, generalisation, efficiency | Grad-CAM pointing game, attention vs Grad-CAM, external tests, params / FLOPs / latency |
| 05 | End-to-end fine-tuning (E10) | ResNet-18 fine-tuned, P vs 3 baselines × 3 seeds, TTA |
| 06 | ConvNeXt backbone (E11) | ConvNeXt-Tiny P and B6 × 3 seeds, backbone ensemble |
| 08 | Improved Grad-CAM (E4e) | Grad-CAM++, LayerCAM, HiResCAM, fused multi-layer CAMs, pointing vs radiologist boxes |
| 09 | fastMRI+ transfer and box localiser (E12, E13) | zero-shot / AdaBN / few-shot transfer to fastMRI+, box-supervised in-plane localiser |
| 10 | Meniscus-focused round (E14) | ConvNeXt-Tiny at 256 px with meniscus-weighted loss, P and B6 × 3 seeds, new ensembles |

**Test-set rule.** The official MRNet validation set (120 exams) is the untouched test set. It was never used for training, early stopping, threshold choice or model selection.
All model choices were made on internal validation folds of the 1,130 training exams.
""")

code("%%writefile stats.py\n" + st)
code("""
import os, glob, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown
from sklearn.metrics import roc_curve
from stats import bootstrap_auc, delong, holm, youden, operating_point
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
def find(name):
    hits = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True))
    return hits[0] if hits else None
def show_csv(name, n=60, **kw):
    f = find(name)
    if f is None: print('missing:', name); return None
    d = pd.read_csv(f, **kw); display(d.head(n).round(3)); return d
def show_fig(name, width=1000):
    f = find(name)
    if f is None: print('missing:', name); return
    display(Image(filename=f, width=width))
os.makedirs('/kaggle/working/figures', exist_ok=True); os.makedirs('/kaggle/working/tables', exist_ok=True)
TASKS = ['abnormal', 'acl', 'meniscus']
print('inputs:', sorted(set(p.split('/')[4] for p in glob.glob('/kaggle/input/*/*/*'))))
""")

md("""
## 1 · Datasets
* **Stanford MRNet v1.0** – 1,370 knee MRI exams (sagittal, coronal, axial), exam labels *abnormal / ACL tear / meniscal tear*. 1,130 train, 120 official validation (= our test set).
* **fastMRI+ knee** – NYU fastMRI knee volumes with **radiologist bounding boxes on individual slices** (meniscus tear, ACL tear, …). Used to check *where* the model looks.
* **KneeMRI (Štajduhar et al.)** – 736 sagittal volumes graded for ACL injury, used as an external test.
""")
code("""
for t in ['mrnet_summary.csv', 'fastmri_plus_exams.csv', 'kneemri_table.csv']:
    display(Markdown(f'**{t}**')); show_csv(t, n=12)
show_fig('fig_datasets.png')
""")

md("""
## 2 · Preprocessing and augmentation
Per volume: 99.5-percentile intensity clip → min–max to [0,1] → resize 256→224 → ImageNet normalisation. Training-time augmentation is applied to the **whole volume at once**
(the same random rotation ±10°, scale 0.9–1.1, translation, horizontal flip and brightness/contrast jitter for every slice), so slices stay aligned.
Patient-level 5-fold splits are fixed once (seeded) and shared by every experiment; no exam of the test set is ever seen in training.
""")
code("show_fig('fig_preprocessing.png'); show_fig('fig_augmentation.png')")

md("""
## 3 · Method
Each slice of each plane goes through a shared ImageNet CNN (ResNet-18 or ConvNeXt-Tiny). Slice features of one plane are pooled by an aggregator, the three plane embeddings are concatenated and an MLP gives three sigmoid outputs.

| Model | Aggregator per plane |
|---|---|
| **P (proposed)** | **task-wise gated attention** (Ilse et al. 2018): one attention head per diagnosis, so each task picks its own slices; attention weights are the slice ranking used for explanation |
| B1 | mean pooling |
| B2 | max pooling (MRNet baseline) |
| B6 | gated attention shared by all tasks |

Training: weighted BCE, AdamW, cosine schedule, gradient accumulation 8, early stopping on an internal validation fold, 3 seeds, horizontal-flip test-time augmentation.
End-to-end runs fine-tune ResNet-18 layer3–4 (NB05) or ConvNeXt-Tiny stages 2–4 (NB06).
""")
code("d = show_csv('E9_efficiency.csv')")

md("## 4 · Frozen-feature baselines (E1–E3, 5-fold CV × 3 seeds)")
code("d = show_csv('E1_E2_E3_summary.csv')")

md("""
## 5 · Main result: exam-level diagnosis on the MRNet test set (E10, E11)
3-seed ensembles with TTA. 95% CIs from 1,000 bootstrap resamples. The backbone ensemble *P R18+ConvNeXt* was declared as the final system **before** the ConvNeXt test results were seen.
""")
code("""
TAB = os.path.dirname(find('mrnet_test.csv')) + '/'
yte = pd.read_csv(TAB + 'mrnet_test.csv', dtype={'id': str})[TASKS].values
folds = pd.read_csv(TAB + 'mrnet_train_folds.csv', dtype={'id': str})
R5 = os.path.dirname(find('e2e/P_s0_test_tta.npy')) + '/'
R6 = os.path.dirname(find('e2e_cnxt/P_s0_test_tta.npy')) + '/'
def runs(d, m): return sorted(glob.glob(f'{d}{m}_s*_test_tta.npy'))
E, THR = {}, {}
def add(name, d, m):
    fs = runs(d, m); E[name] = np.mean([np.load(f) for f in fs], 0)
    th = []                                   # per-seed Youden threshold on that seed's internal validation fold
    for f in fs:
        s = int(f.split('_s')[-1].split('_')[0]); pv = np.load(f.replace('_test_tta', '_val_tta'))
        yv = folds[folds[f'fold_s{s}'] == 0][TASKS].values
        th.append([youden(yv[:, t], pv[:, t]) for t in range(3)])
    THR[name] = np.median(th, 0)
for m in ['B1', 'B2', 'B6', 'P']: add(f'{m} ResNet-18', R5, m)
for m in ['B6', 'P']: add(f'{m} ConvNeXt-T', R6, m)
for m in ['B6', 'P']:
    E[f'{m} R18+ConvNeXt'] = (E[f'{m} ResNet-18'] + E[f'{m} ConvNeXt-T']) / 2; THR[f'{m} R18+ConvNeXt'] = (THR[f'{m} ResNet-18'] + THR[f'{m} ConvNeXt-T']) / 2
rows = []
for n, p in E.items():
    for t, task in enumerate(TASKS):
        a, lo, hi = bootstrap_auc(yte[:, t], p[:, t]); op = operating_point(yte[:, t], p[:, t], THR[n][t])
        rows.append({'model': n, 'task': task, 'AUC': a, 'lo': lo, 'hi': hi, **op})
R = pd.DataFrame(rows); R.round(4).to_csv('/kaggle/working/tables/main_results_mrnet_test.csv', index=False)
T = R.pivot(index='model', columns='task', values='AUC')[TASKS]; T['mean'] = T.mean(1)
T = T.sort_values('mean', ascending=False); T.round(3).to_csv('/kaggle/working/tables/main_auc_table.csv'); display(T.round(3))
""")
code("""
display(Markdown('**Sensitivity / specificity / accuracy** at the Youden threshold chosen on internal validation folds (no test-set tuning):'))
display(R.pivot(index='model', columns='task', values=['sensitivity', 'specificity', 'accuracy']).round(3))
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
order = list(T.index[::-1])
for t, task in enumerate(TASKS):
    r = R[R.task == task].set_index('model').loc[order]
    c = ['#c0392b' if m.startswith('P ') else '#7f8c8d' for m in order]
    ax[t].barh(order, r.AUC, xerr=[r.AUC - r.lo, r.hi - r.AUC], color=c, capsize=3)
    ax[t].set_xlim(.6, 1.0); ax[t].set_title(f'MRNet test · {task}'); ax[t].set_xlabel('AUC (95% bootstrap CI)')
    if t: ax[t].set_yticklabels([])
plt.tight_layout(); plt.savefig('/kaggle/working/figures/fig_main_auc.png', dpi=200); plt.show()
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for t, task in enumerate(TASKS):
    for n, ls in [('P R18+ConvNeXt', '-'), ('B6 ConvNeXt-T', '--'), ('P ResNet-18', ':'), ('B2 ResNet-18', '-.')]:
        f, tp, _ = roc_curve(yte[:, t], E[n][:, t]); ax[t].plot(f, tp, ls, label=f'{n} ({R[(R.model == n) & (R.task == task)].AUC.iloc[0]:.3f})')
    ax[t].plot([0, 1], [0, 1], 'k--', lw=.7); ax[t].set_title(f'ROC · {task}'); ax[t].set_xlabel('1 - specificity'); ax[t].set_ylabel('sensitivity'); ax[t].legend(fontsize=8, loc='lower right')
plt.tight_layout(); plt.savefig('/kaggle/working/figures/fig_roc_final.png', dpi=200); plt.show()
""")
md("**Statistical tests.** Two-sided DeLong test of the final system against every other model, Holm-corrected within each task.")
code("""
ref = 'P R18+ConvNeXt'; tests = []
for n in E:
    if n == ref: continue
    for t, task in enumerate(TASKS):
        a1, a2, p = delong(yte[:, t], E[ref][:, t], E[n][:, t]); tests.append({'vs': n, 'task': task, 'AUC_final': a1, 'AUC_other': a2, 'dAUC': a1 - a2, 'p': p})
tests = pd.DataFrame(tests)
for task in TASKS:
    s = tests.task == task; tests.loc[s, 'p_holm'] = holm(tests.loc[s, 'p'].values)
tests.round(4).to_csv('/kaggle/working/tables/delong_final_vs_all.csv', index=False); display(tests.round(3))
print('significant after Holm:', int((tests.p_holm < .05).sum()), 'of', len(tests))
""")
code("""
display(Markdown('**Backbone effect** (same aggregator, ResNet-18 → ConvNeXt-Tiny):'))
bt = []
for m in ['P', 'B6']:
    for t, task in enumerate(TASKS):
        a1, a2, p = delong(yte[:, t], E[f'{m} ConvNeXt-T'][:, t], E[f'{m} ResNet-18'][:, t]); bt.append({'model': m, 'task': task, 'AUC_ConvNeXt': a1, 'AUC_R18': a2, 'gain': a1 - a2, 'p': p})
bt = pd.DataFrame(bt); bt['p_holm'] = holm(bt.p.values); bt.round(4).to_csv('/kaggle/working/tables/backbone_effect.csv', index=False); display(bt.round(3))
""")

md("""
## 6 · Where does the model look? Slice localisation against radiologist boxes (fastMRI+, E4–E7)
For every fastMRI+ exam we rank slices by attention and check the rank of the slices a radiologist boxed.
*hit@1* = top-ranked slice is a boxed slice; *slice AUC* = how well attention separates boxed from unboxed slices.
""")
code("d = show_csv('E4_localisation_summary.csv')")
md("""
**Few-label guidance (E6).** Adding a slice-level loss on the attention of only a fraction of exams (25% of exams with radiologist slice labels) teaches the attention to point at the lesion,
without hurting exam-level AUC.
""")
code("d = show_csv('E6_guidance_summary.csv'); show_fig('fig_E6_guidance.png')")
md("**Faithfulness (E5).** Deleting the slices ranked highest by attention lowers the prediction faster than deleting random slices; inserting them raises it faster.")
code("d = show_csv('E5_faithfulness.csv'); show_fig('fig_E5_deletion_insertion.png')")
md("**Triage (E7).** If a radiologist reads slices in attention order, how many slices until the first lesion slice?")
code("d = show_csv('E7_triage.csv')")

md("""
## 7 · Grad-CAM: in-plane explanation (E4b–E4d)
Grad-CAM heat maps were scored with the pointing game (is the hottest pixel inside the radiologist box?) and energy-in-box.
* With a **frozen ImageNet** encoder, Grad-CAM is at chance level.
* After **end-to-end fine-tuning**, ACL pointing rises to 0.151 (0.301 with 15-px tolerance; chance 0.028) – Grad-CAM becomes useful for ACL.
* Meniscus boxes are tiny relative to the 7×7 CAM grid, so in-plane meniscus Grad-CAM stays near chance; the **slice attention** is the reliable localiser there.
""")
code("""
for t in ['E4b_gradcam_summary.csv', 'E4c_attention_vs_gradcam_ranking.csv', 'E4d_gradcam_summary.csv', 'E5b_gradcam_faithfulness.csv']:
    display(Markdown(f'**{t}**')); show_csv(t)
show_fig('fig_qualitative_attention_gradcam.png', width=1100)
""")

md("## 8 · Generalisation to other hospitals / scanners (E8) and efficiency (E9)")
code("d = show_csv('E8_generalisation.csv'); d = show_csv('E9_efficiency.csv')")

md("""
## 9 · Better in-plane explanations: improved CAM methods (E4e, notebook 08)
Plain Grad-CAM on the last layer (7×7) is too coarse for knee lesions. We compared Grad-CAM, Grad-CAM++, LayerCAM and HiResCAM on layers 2–4 and a fused multi-layer LayerCAM,
scored against the radiologist boxes of fastMRI+ (pointing hit, hit within 15 px, energy in box). **Chance** within 15 px is about 0.03.
* **ACL:** fused LayerCAM (layers 2+3+4) raises 15-px pointing from 0.25 (Grad-CAM L4) to **0.79**. But a trivial centre-of-image prior reaches 0.93, because the ACL sits near the image centre, so this number must be read with care.
* **Meniscus:** the best CAM (HiResCAM L3) reaches 0.106 within 15 px, about 3.5× chance, but still low in absolute terms.
""")
code("""
for t in ['E4e_cam_summary.csv', 'E4e_best_per_encoder.csv', 'E4e_cam_top3_attention.csv', 'E4e_cam_3d_summary.csv']:
    display(Markdown(f'**{t}**')); show_csv(t)
show_fig('fig_cam_improvement.png', width=1100)
""")

md("""
## 10 · Transfer to another hospital and a box-supervised localiser (E12, E13, notebook 09)
**E12 – transfer to fastMRI+.** The MRNet model is tested on 721 fastMRI+ coronal volumes (458 patients, 5-fold out-of-fold): zero-shot, AdaBN (no labels), and fine-tuning with 10/25/100% of patients,
compared with ImageNet initialisation. MRNet initialisation beats ImageNet initialisation at every label budget (100%: mean AUC 0.645 vs 0.617), but all numbers stay well below the MRNet test results.

**E13 – box-supervised localiser.** Because post-hoc CAMs cannot find small meniscal tears, we trained a small FPN head on the fine-tuned ResNet-18 with radiologist boxes.
With boxes for only **25% of training patients** it finds the meniscal tear region on **73%** of lesion slices within 15 px (100% boxes: 83%), against 11% for the best CAM and 3% chance.
This is supervised localisation, not post-hoc explanation, and is reported as such.
""")
code("""
for t in ['E12_fastmri_transfer.csv', 'E12_attention_hit1.csv', 'E13_box_localiser_summary.csv', 'E13_box_localiser_3d.csv']:
    display(Markdown(f'**{t}**')); show_csv(t)
show_fig('fig_e12_e13.png', width=1100)
""")

md("""
## 11 · Meniscus-focused training (E14, notebook 10)
Meniscus was the weakest task. ConvNeXt-Tiny was retrained at 256 px with the meniscus loss weighted ×2 relative to the other tasks (0.75 / 0.75 / 1.5) and checkpoints chosen on **internal-validation** meniscus AUC
(never on the test set), for P and B6 × 3 seeds.
""")
code("""
R10 = os.path.dirname(find('e2e_men/P_s0_test_tta.npy')) + '/'
for m in ['P', 'B6']: E[f'{m} ConvNeXt-256 men'] = np.mean([np.load(f) for f in runs(R10, m)], 0)
E['P men ensemble'] = (E['P ResNet-18'] + E['P ConvNeXt-T'] + E['P ConvNeXt-256 men']) / 3
rows14 = []
for n in ['P R18+ConvNeXt', 'B6 ConvNeXt-T', 'P ConvNeXt-256 men', 'B6 ConvNeXt-256 men', 'P men ensemble']:
    for t, task in enumerate(TASKS):
        a, lo, hi = bootstrap_auc(yte[:, t], E[n][:, t]); rows14.append({'model': n, 'task': task, 'AUC': a, 'lo': lo, 'hi': hi})
R14 = pd.DataFrame(rows14); R14.round(4).to_csv('/kaggle/working/tables/E14_meniscus_round_auc.csv', index=False)
T14 = R14.pivot(index='model', columns='task', values='AUC')[TASKS]; T14['mean'] = T14.mean(1); display(T14.round(3))
display(Markdown('**Saved results of notebook 10** (includes the 8-model ensemble and DeLong tests):'))
show_csv('E14_table.csv'); show_csv('E14_delong.csv')
""")
code("""
fig, ax = plt.subplots(figsize=(6, 5))
for n, ls in [('B6 ConvNeXt-256 men', '-'), ('P men ensemble', '--'), ('B6 ConvNeXt-T', '-.'), ('P R18+ConvNeXt', ':')]:
    f, tp, _ = roc_curve(yte[:, 2], E[n][:, 2]); a = R14[(R14.model == n) & (R14.task == 'meniscus')].AUC.iloc[0]
    ax.plot(f, tp, ls, label=f'{n} ({a:.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=.7); ax.set_title('ROC · meniscus (MRNet test)'); ax.set_xlabel('1 - specificity'); ax.set_ylabel('sensitivity'); ax.legend(fontsize=8, loc='lower right')
plt.tight_layout(); plt.savefig('/kaggle/working/figures/fig_roc_meniscus_e14.png', dpi=200); plt.show()
""")
md("""
Meniscus AUC rises from 0.826 (old final) to **0.858** with B6 ConvNeXt-256 (the best meniscus result of the thesis) and to 0.842 for the P ensemble, while abnormal and ACL stay the same.
The direction is consistent across models and seeds, but on 120 test exams **no difference survives Holm correction** (smallest raw p = 0.027, Holm 0.21), so we report it as a trend, not a proven gain.
""")

md("""
## 12 · Conclusions
1. **Accuracy.** On the untouched MRNet test set the final system (P, ResNet-18 + ConvNeXt-Tiny ensemble) reaches the AUCs in the table of section 5; the strongest single configuration is the shared-attention baseline B6 on ConvNeXt-Tiny.
   A stronger backbone helps every aggregator. After Holm correction **no aggregator is significantly better than another** – the proposed task-wise attention keeps state-of-the-art-level accuracy rather than beating it.
2. **Explainability is where the proposed model adds value, once it is guided.** Without slice labels, the task-wise attention finds the ACL lesion slice well above chance (hit@1 0.64 vs 0.25 random) but for meniscus it is only slightly above random (0.24 vs 0.19) and below a simple centre-of-volume prior (0.38).
   With radiologist slice labels for only **5–25% of exams**, meniscus hit@1 rises to **0.71–0.76** and slice AUC to **0.94–0.95** (ACL hit@1 0.87–0.93), with no loss of exam-level AUC (section 6). Read in attention order, 90% of meniscal lesions are found within 3 slices (random order: 51%).
3. **Grad-CAM** complements the slice attention for ACL after fine-tuning; fused multi-layer LayerCAM lifts ACL pointing to 0.79 within 15 px (section 9), although a centre prior is also strong for ACL.
   Post-hoc CAMs stay weak for small meniscal tears (0.11), while a localiser trained with radiologist boxes for 25% of patients finds 73% of them (section 10). We report this honestly instead of showing hand-picked heat maps.
4. **Meniscus-focused training** raises meniscus AUC to 0.858 (from 0.826) without hurting the other tasks, but the gain is not significant after Holm correction on 120 test exams (section 11).
5. **Generalisation** drops on external data (fastMRI+, KneeMRI), as expected for a model trained on one hospital; fine-tuning from MRNet helps more than from ImageNet (section 10), but this remains the main limitation and future work.
6. The model is small (~12 M parameters with ResNet-18) and runs in tens of milliseconds per exam on a T4 GPU.
""")
code("print(sorted(os.listdir('/kaggle/working/tables')), sorted(os.listdir('/kaggle/working/figures')))")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open('07_thesis_final.ipynb', 'w'), indent=1)
