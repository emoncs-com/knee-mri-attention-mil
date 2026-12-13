import json
lib = open('kneelib.py').read()
cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip()})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip()})

md("""
# 01 · Data audit and frozen feature cache
**Thesis:** Attention-Guided Multi-Slice Aggregation with Radiologist-Validated Slice Localisation for Explainable ACL and Meniscal Tear Detection in Knee MRI

This notebook:
1. writes the shared helper module `kneelib.py` (used by every later notebook),
2. audits the three datasets: **MRNet** (exam labels), **fastMRI+** (radiologist slice-level boxes on fastMRI knee), **KneeMRI** (external ACL test set),
3. draws the dataset figure and checks fastMRI+ box orientation,
4. caches frozen slice features from two encoders (ImageNet **ResNet-18**, self-supervised **DINOv2 ViT-S/14**) for all volumes.

Data are used under their research agreements (Stanford AIMI MRNet, NYU fastMRI, fastMRI+ CC BY 4.0, KneeMRI). Keep this notebook private.
""")
code("%%writefile kneelib.py\n" + lib)
code("""
import sys, time, platform
sys.path.insert(0, '/kaggle/working')
from kneelib import *
import matplotlib.pyplot as plt, matplotlib.patches as patches
seed_all(42)
for d in ['figures', 'tables', 'feats']: os.makedirs(OUT + d, exist_ok=True)
print('python', platform.python_version(), '| torch', torch.__version__, '| GPU', torch.cuda.get_device_name(0))
""")
md("## 1. MRNet audit (Stanford, 1,130 train + 120 validation exams; validation is our held-out test set)")
code("""
mr = {s: mrnet_labels(s) for s in ['train', 'valid']}
rows = []
for s, df in mr.items():
    n = {p: [np.load(f'{MR}{s}/{p}/{i}.npy', mmap_mode='r').shape[0] for i in df.id] for p in PLANES}
    for p in PLANES: df[f'S_{p}'] = n[p]
    rows.append({'split': s, 'exams': len(df),
                 **{t: f"{df[t].sum()} ({df[t].mean():.1%})" for t in TASKS},
                 **{f'slices_{p}': f"{np.mean(n[p]):.1f} [{min(n[p])}-{max(n[p])}]" for p in PLANES}})
mr_summary = pd.DataFrame(rows)
mr_summary.to_csv(OUT + 'tables/mrnet_summary.csv', index=False)
mr_summary
""")
md("## 2. fastMRI+ audit (radiologist bounding boxes per slice on fastMRI single-coil knee, coronal PD / PD-FS)")
code("""
import h5py
fm_exams, fm_boxes = fastmri_plus_tables()
fm_exams['n_slices'] = [h5py.File(p, 'r')['reconstruction_esc'].shape[0] for p in fm_exams.path]
fm_exams['acq'] = [h5py.File(p, 'r').attrs['acquisition'] for p in fm_exams.path]
print(len(fm_exams), 'fastMRI knee volumes reviewed by fastMRI+ radiologists and available here;', len(fm_boxes), 'slice-level boxes')
print(fm_exams[['abnormal', 'meniscus', 'acl', 'acl_any']].sum().to_string())
print(fm_exams.acq.value_counts().to_string())
print('slices per volume:', fm_exams.n_slices.describe()[['mean', 'min', 'max']].round(1).to_dict())
men = fm_boxes[fm_boxes.label.isin(MENISCUS_LABELS)].groupby('file')['slice'].nunique()
print('meniscus-positive volumes: mean', round(men.mean(), 1), 'annotated slices per volume')
fm_exams.drop(columns='path').to_csv(OUT + 'tables/fastmri_plus_exams.csv', index=False)
fm_boxes.to_csv(OUT + 'tables/fastmri_plus_boxes.csv', index=False)
""")
md("## 3. KneeMRI audit (Clinical Hospital Centre Rijeka; sagittal PD-FS; ACL: 0 healthy, 1 partial, 2 complete rupture)")
code("""
km = kneemri_table()
print(len(km), 'KneeMRI volumes')
print(km.aclDiagnosis.value_counts().sort_index().rename({0: 'healthy', 1: 'partial tear', 2: 'complete rupture'}).to_string())
v = load_kneemri(km.path[0]); print('example volume', v.shape, v.dtype)
km.to_csv(OUT + 'tables/kneemri_table.csv', index=False)
""")
md("## 4. Dataset figure and fastMRI+ box orientation check\nThe two fastMRI+ panels show the same slice raw and vertically flipped; the boxes must sit on the meniscus in exactly one of them.")
code("""
ex = mr['train'].query('acl == 1 and meniscus == 1').id.iloc[0]
b0 = fm_boxes[fm_boxes.label == 'Meniscus Tear'].iloc[0]
vol, _ = load_fastmri(fm_exams.set_index('file').path[b0.file])
fig, ax = plt.subplots(1, 6, figsize=(24, 4.6))
for j, p in enumerate(PLANES):
    v = load_mrnet('train', p, ex); ax[j].imshow(v[len(v) // 2], cmap='gray'); ax[j].set_title(f'MRNet {p} (exam {ex})')
img = vol[b0.slice]
for j, (im, t) in enumerate([(img, 'raw'), (np.flipud(img), 'flipped')]):
    a = ax[3 + j]; a.imshow(im, cmap='gray', vmax=np.percentile(im, 99.5)); a.set_title(f'fastMRI+ {t}: {b0.file} s{b0.slice}')
    for _, b in fm_boxes[(fm_boxes.file == b0.file) & (fm_boxes.slice == b0.slice)].iterrows():
        a.add_patch(patches.Rectangle((b.x, b.y), b.width, b.height, fill=False, ec='yellow' if 'Menis' in b.label else 'cyan', lw=1.5))
r = km[km.aclDiagnosis == 2].iloc[0]; kv = load_kneemri(r.path); z = int(r.roiZ + r.roiDepth // 2)
ax[5].imshow(kv[z], cmap='gray'); ax[5].add_patch(patches.Rectangle((r.roiX, r.roiY), r.roiWidth, r.roiHeight, fill=False, ec='red', lw=1.5))
ax[5].set_title(f'KneeMRI ACL rupture {r.volumeFilename}')
for a in ax: a.axis('off')
plt.tight_layout(); plt.savefig(OUT + 'figures/fig_datasets.png', dpi=200); plt.show()
""")
md("""## 5. Preprocessing (documented for the report)
| Step | MRNet | fastMRI+ | KneeMRI |
|---|---|---|---|
| Source image | `.npy` uint8, 256×256 | h5 `reconstruction_esc`, 320×320 float | `.pck` uint16, 320×320 |
| Intensity | clip at 99.5th percentile of the volume, min-max to [0,1] | same | same |
| Size | bilinear resize to 224×224, grey → 3 channels, ImageNet mean/std | same | same |
| Variable slice count | all slices kept; padding + mask inside the MIL model (no cropping, no resampling in z) | same | same |
| Labels | exam CSVs | radiologist boxes → slice masks + exam labels | aclDiagnosis 0/1/2 |
| Split | 5-fold stratified CV on train (seeds 0,1,2); official validation = test | 5-fold **patient-grouped** stratified CV | external test only |
| Augmentation | frozen-feature stage: 10% random slice drop; fine-tuning stage: volume-consistent flip, ±10° rotation, ±5% shift, 0.9–1.1 scale, contrast/brightness jitter |||
""")
code("""
fig, ax = plt.subplots(3, 3, figsize=(15, 13))
def show_prep(row, vol, z, name):
    raw = np.asarray(vol[z], np.float32); x = prep01(vol)[z, 0].numpy()
    ax[row, 0].imshow(raw, cmap='gray'); ax[row, 0].set_title(f'{name}: raw slice {z} {raw.shape}')
    ax[row, 1].imshow(x, cmap='gray', vmin=0, vmax=1); ax[row, 1].set_title(f'{name}: preprocessed 224x224')
    ax[row, 2].hist(raw.ravel() / raw.max(), 100, alpha=.6, label='raw (/max)'); ax[row, 2].hist(x.ravel(), 100, alpha=.6, label='clip 99.5% + min-max')
    ax[row, 2].set_yscale('log'); ax[row, 2].legend(); ax[row, 2].set_title(f'{name}: intensity histogram')
    ax[row, 0].axis('off'); ax[row, 1].axis('off')
v = load_mrnet('train', 'sagittal', ex); show_prep(0, v, len(v) // 2, 'MRNet sagittal')
show_prep(1, vol, b0.slice, 'fastMRI coronal')
show_prep(2, kv, z, 'KneeMRI sagittal')
plt.tight_layout(); plt.savefig(OUT + 'figures/fig_preprocessing.png', dpi=200); plt.show()
""")
code("""
# Fine-tuning augmentation preview (same random transform for the whole volume)
x01 = prep01(load_mrnet('train', 'sagittal', ex)); zc = len(x01) // 2
fig, ax = plt.subplots(1, 6, figsize=(24, 4.4))
ax[0].imshow(x01[zc, 0], cmap='gray', vmin=0, vmax=1); ax[0].set_title('original')
for j in range(1, 6):
    torch.manual_seed(j); ax[j].imshow(augment(x01)[zc, 0], cmap='gray', vmin=0, vmax=1); ax[j].set_title(f'augmented #{j}')
for a in ax: a.axis('off')
plt.tight_layout(); plt.savefig(OUT + 'figures/fig_augmentation.png', dpi=200); plt.show()
""")
md("## 6. Leakage checks and fixed splits (saved to `tables/`)")
code("""
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
assert not set(mr['train'].id) & set(mr['valid'].id), 'MRNet train/test overlap'
strat = (mr['train'][TASKS].values * [4, 2, 1]).sum(1)
for s in [0, 1, 2]:
    f = np.zeros(len(strat), int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(strat, strat)): f[te] = k
    mr['train'][f'fold_s{s}'] = f
mr['train'].to_csv(OUT + 'tables/mrnet_train_folds.csv', index=False); mr['valid'].to_csv(OUT + 'tables/mrnet_test.csv', index=False)
print('MRNet: no exam id shared between train (1,130) and test (120); 3 fixed 5-fold CV splits saved')

fm_exams['patient'] = [h5py.File(p, 'r').attrs['patient_id'] for p in fm_exams.path]
fm_exams['fold'] = -1
for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(fm_exams, fm_exams.meniscus, fm_exams.patient)):
    fm_exams.loc[fm_exams.index[te], 'fold'] = k
assert fm_exams.groupby('patient').fold.nunique().max() == 1, 'patient in two folds'
print(f'fastMRI+: {len(fm_exams)} volumes from {fm_exams.patient.nunique()} patients; every patient sits in exactly one fold')
print(pd.crosstab(fm_exams.fold, fm_exams.meniscus, margins=True))
fm_exams.drop(columns='path').to_csv(OUT + 'tables/fastmri_plus_exams.csv', index=False)

dup = km.examId.duplicated(keep=False).sum()
print(f'KneeMRI: {len(km)} volumes, {km.examId.nunique()} exams ({dup} volumes share an exam id); used only as an external test set')
""")
md("## 7. Frozen slice-feature cache\nEvery slice → 224×224, 3-channel, ImageNet-normalised → frozen encoder → one vector per slice (ResNet-18: 512-d, DINOv2-S: 384-d). Saved as fp16 dictionaries in `/kaggle/working/feats/`.")
code("""
t0 = time.time()
for enc in ['r18', 'dinov2s']:
    for s in ['train', 'valid']:
        ids = mr[s].id.tolist()
        for p in PLANES:
            cache(enc, ids, lambda i, s=s, p=p: load_mrnet(s, p, i), f'mrnet_{s}_{p}')
print(f'MRNet done in {(time.time() - t0) / 60:.1f} min')
""")
code("""
t0 = time.time(); fp = fm_exams.set_index('file').path
for enc in ['r18', 'dinov2s']:
    cache(enc, fm_exams.file.tolist(), lambda f: load_fastmri(fp[f])[0], 'fastmri', workers=4)
kp = km.set_index('volumeFilename').path
for enc in ['r18', 'dinov2s']:
    cache(enc, km.volumeFilename.tolist(), lambda k: load_kneemri(kp[k]), 'kneemri')
print(f'fastMRI + KneeMRI done in {(time.time() - t0) / 60:.1f} min')
""")
code("""
manifest = {'created': time.strftime('%Y-%m-%d %H:%M'), 'seed': 42, 'torch': torch.__version__,
            'files': {f: round(os.path.getsize(OUT + 'feats/' + f) / 1e6, 1) for f in sorted(os.listdir(OUT + 'feats'))}}
json.dump(manifest, open(OUT + 'feats/manifest.json', 'w'), indent=1)
pd.Series(manifest['files'], name='MB')
""")
nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}
json.dump(nb, open('01_data_and_feature_cache.ipynb','w'), indent=1)
