# kneelib.py - shared code for the knee MRI thesis (MRNet + fastMRI+ + KneeMRI)
import os, glob, itertools, json, random, pickle, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm

R = '/kaggle/input/datasets/'
MR = R + 'cjinny/mrnet-v1/MRNet-v1.0/'
FM_DIRS = [R + 'arafatshovon/fastmri-knee-val/', R + 'arafatshovon/fastmri-train-knee-2/']
FMA = R + 'bharath111l/fastmri-plus-official-knee-annotations/'
KM = R + 'sohaibanwaar1203/kneemridataset/'
PLANES = ['axial', 'coronal', 'sagittal']
TASKS = ['abnormal', 'acl', 'meniscus']
OUT = '/kaggle/working/'
MENISCUS_LABELS = ['Meniscus Tear', 'Displaced Meniscal Tissue']
ACL_TEAR_LABELS = ['Ligament - ACL High Grade Sprain']
ACL_ANY_LABELS = ['Ligament - ACL High Grade Sprain', 'Ligament - ACL Low Grade sprain']


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True


# ---------------- MRNet ----------------
def mrnet_labels(split):
    df = None
    for t in TASKS:
        d = pd.read_csv(f'{MR}{split}-{t}.csv', header=None, names=['id', t], dtype={'id': str})
        df = d if df is None else df.merge(d, on='id')
    return df


def load_mrnet(split, plane, i):
    return np.load(f'{MR}{split}/{plane}/{i}.npy')


# ---------------- fastMRI / fastMRI+ ----------------
def fastmri_index():
    """file id -> h5 path for every fastMRI knee volume attached to the notebook."""
    return {os.path.basename(p)[:-3]: p for d in FM_DIRS for p in glob.glob(d + '*.h5')}


def load_fastmri(path):
    import h5py
    with h5py.File(path, 'r') as f:
        return f['reconstruction_esc'][()], dict(f.attrs)


def fastmri_plus_tables():
    """Exam-level and slice-level labels from the fastMRI+ radiologist annotations."""
    ann = pd.read_csv(FMA + 'knee.csv')
    flist = pd.read_csv(FMA + 'knee_file_list.csv')
    idx = fastmri_index()
    reviewed = set(flist.iloc[:, 0].astype(str).str.replace('.h5', '', regex=False))
    files = sorted(set(idx) & (reviewed | set(ann.file)))
    rows = []
    for f in files:
        a = ann[ann.file == f]
        rows.append({'file': f, 'path': idx[f],
                     'abnormal': int(len(a) > 0),
                     'meniscus': int(a.label.isin(MENISCUS_LABELS).any()),
                     'acl': int(a.label.isin(ACL_TEAR_LABELS).any()),
                     'acl_any': int(a.label.isin(ACL_ANY_LABELS).any()),
                     'n_boxes': int((a.study_level == 'No').sum())})
    exams = pd.DataFrame(rows)
    boxes = ann[(ann.study_level == 'No') & ann.file.isin(files)].copy()
    boxes['slice'] = boxes['slice'].astype(int)
    return exams, boxes


def slice_mask(boxes, f, n_slices, labels):
    m = np.zeros(n_slices, np.float32)
    s = boxes[(boxes.file == f) & boxes.label.isin(labels)]['slice'].values
    m[s[s < n_slices]] = 1
    return m


# ---------------- KneeMRI (Stajduhar et al.) ----------------
def kneemri_table():
    md = pd.read_csv(KM + 'metadata.csv')
    paths = {os.path.basename(p): p for p in glob.glob(KM + '**/*.pck', recursive=True)}
    md['path'] = md.volumeFilename.map(paths)
    return md.dropna(subset=['path']).reset_index(drop=True)


def load_kneemri(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


# ---------------- preprocessing + frozen encoders ----------------
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep01(vol, size=224):
    """(S,H,W) volume -> (S,1,size,size) float in [0,1]: clip at the 99.5th percentile, min-max per volume, bilinear resize."""
    v = np.asarray(vol, dtype=np.float32)
    hi = np.percentile(v, 99.5); lo = v.min()
    v = np.clip((v - lo) / (hi - lo + 1e-8), 0, 1)
    x = torch.from_numpy(v).unsqueeze(1)
    if x.shape[-2:] != (size, size):
        x = F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False)
    return x


def to_net(x01):
    """[0,1] (S,1,H,W) -> 3-channel ImageNet-normalised network input."""
    return (x01.repeat(1, 3, 1, 1) - MEAN) / STD


def prep(vol, size=224):
    return to_net(prep01(vol, size))


def augment(x01):
    """Volume-consistent augmentation (same random parameters for every slice of a volume), used when fine-tuning."""
    import torchvision.transforms.v2 as T
    t = T.Compose([T.RandomHorizontalFlip(), T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1))])
    x = t(x01)
    g = 1 + (torch.rand(1) - .5) * .4; b = (torch.rand(1) - .5) * .2          # contrast, brightness jitter
    return ((x - .5) * g + .5 + b).clamp(0, 1)


def get_encoder(name):
    import torchvision
    if name == 'r18':
        m = torchvision.models.resnet18(weights='IMAGENET1K_V1'); m.fc = nn.Identity()
    elif name == 'dinov2s':
        m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    else:
        raise ValueError(name)
    return m.eval().cuda()


@torch.no_grad()
def encode(m, x, bs=96):
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast('cuda', dtype=torch.float16):
            out.append(m(x[i:i + bs].cuda(non_blocking=True)).float().cpu())
    return torch.cat(out).half()


def cache(name, keys, loader, tag, workers=6, window=16):
    """Encode every volume returned by loader(key) with frozen encoder `name`; save {key: (S,D) fp16}.
    Bounded prefetch (at most `window` volumes in RAM) so the whole dataset never sits in memory;
    skips work already saved, so a restarted kernel resumes where it stopped."""
    from collections import deque
    import gc
    path = f'{OUT}feats/{tag}_{name}.pt'
    if os.path.exists(path):
        print('cached', path); return torch.load(path)
    m = get_encoder(name); os.makedirs(OUT + 'feats', exist_ok=True); res = {}
    keys = list(keys); it = iter(keys); q = deque()
    with ThreadPoolExecutor(workers) as ex:
        for k in itertools.islice(it, window):
            q.append((k, ex.submit(lambda k=k: prep01(loader(k)))))
        for _ in tqdm(range(len(keys)), desc=f'{tag} {name}'):
            k, fut = q.popleft(); x01 = fut.result(); del fut
            nxt = next(it, None)
            if nxt is not None:
                q.append((nxt, ex.submit(lambda k=nxt: prep01(loader(k)))))
            res[k] = encode(m, to_net(x01)); del x01
    torch.save(res, path)
    del m; gc.collect(); torch.cuda.empty_cache()
    return res
