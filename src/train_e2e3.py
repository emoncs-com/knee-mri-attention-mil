# train_e2e3.py - meniscus-focused round (notebook 10): same splits/augmentation/TTA as train_e2e2.py (ConvNeXt-Tiny), but
# native 256x256 resolution (no downscale to 224), meniscus loss weight 2, checkpoint chosen on internal-validation MENISCUS AUC,
# 12 epochs, patience 4. usage: python train_e2e3.py MODEL SEED [MAX_S]
import os, sys, glob, json, time, math, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, '/kaggle/working')
lib = sorted(glob.glob('/kaggle/working/kneelib.py') + glob.glob('/kaggle/input/**/kneelib.py', recursive=True)); sys.path.insert(1, os.path.dirname(lib[0]))
from kneelib import seed_all, PLANES, TASKS, OUT
from mil import KneeMIL, aucs
from torch.utils.data import Dataset, DataLoader

MODELS = {'P': ('gated', 3), 'B1': ('mean', 1), 'B2': ('max', 1), 'B6': ('gated', 1)}
name, seed = sys.argv[1], int(sys.argv[2]); kind, T = MODELS[name]
EPOCHS, ACCUM, LR_BB, LR_HEAD, WD, PATIENCE = 12, 8, 5e-5, 5e-4, 5e-2, 4
MAX_S = int(sys.argv[3]) if len(sys.argv) > 3 else 20; SIZE = 256
TW = torch.tensor([1., 1., 2.], device='cuda') / 4 * 3   # task loss weights (abnormal, ACL, meniscus), mean 1
MR = os.path.dirname(sorted(glob.glob('/kaggle/input/**/train/axial/0000.npy', recursive=True))[0])[:-len('train/axial')]
TAB = os.path.dirname(sorted(glob.glob('/kaggle/input/**/tables/mrnet_train_folds.csv', recursive=True))[0]) + '/'
RUN = OUT + 'e2e_men/'; os.makedirs(RUN, exist_ok=True); tag = f'{name}_s{seed}'
dev = 'cuda'; seed_all(seed); torch.backends.cudnn.benchmark = True; torch.backends.cudnn.deterministic = False

tr_all = pd.read_csv(TAB + 'mrnet_train_folds.csv', dtype={'id': str}); te = pd.read_csv(TAB + 'mrnet_test.csv', dtype={'id': str})
va = tr_all[tr_all[f'fold_s{seed}'] == 0].reset_index(drop=True); tr = tr_all[tr_all[f'fold_s{seed}'] != 0].reset_index(drop=True)


class Vols(Dataset):
    def __init__(s, df, split): s.df, s.split = df, split
    def __len__(s): return len(s.df)
    def __getitem__(s, i):
        r = s.df.iloc[i]
        return {p: torch.from_numpy(np.load(f'{MR}{s.split}/{p}/{r.id}.npy')) for p in PLANES}, torch.tensor(r[TASKS].values.astype(np.float32))


def loader(df, split, shuffle):
    return DataLoader(Vols(df, split), batch_size=None, shuffle=shuffle, num_workers=2, persistent_workers=True, prefetch_factor=4, pin_memory=True)


MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def gpu_prep(v, train, flip=False):
    """uint8 (S,256,256) -> (S,3,SIZE,SIZE): 99.5-percentile clip + min-max per volume (as notebook 01), resize,
    and in training one random affine / flip / intensity jitter shared by every slice of the volume."""
    x = v.to(dev, non_blocking=True).float()
    if train and x.shape[0] > MAX_S:                                     # random ordered subset of slices
        keep = torch.sort(torch.randperm(x.shape[0], device=dev)[:MAX_S]).values; x = x[keep]
    hi = torch.quantile(x.flatten()[::7], 0.995); lo = x.min(); x = ((x - lo) / (hi - lo + 1e-6)).clamp(0, 1).unsqueeze(1)
    if x.shape[-1] != SIZE: x = F.interpolate(x, size=(SIZE, SIZE), mode='bilinear', align_corners=False)
    if train:
        a = math.radians(np.random.uniform(-10, 10)); sc = np.random.uniform(0.9, 1.1); tx, ty = np.random.uniform(-.05, .05, 2)
        th = torch.tensor([[math.cos(a) / sc, -math.sin(a) / sc, tx], [math.sin(a) / sc, math.cos(a) / sc, ty]], device=dev, dtype=x.dtype)
        x = F.grid_sample(x, F.affine_grid(th.expand(x.shape[0], 2, 3), x.shape, align_corners=False), align_corners=False)
        if np.random.rand() < .5: x = x.flip(-1)
        g, b = np.random.uniform(.8, 1.2), np.random.uniform(-.1, .1); x = ((x - .5) * g + .5 + b).clamp(0, 1)
    if flip: x = x.flip(-1)
    return (x.repeat(1, 3, 1, 1) - MEAN) / STD


class E2E(nn.Module):
    """Shared ImageNet ConvNeXt-Tiny (stem + stage 1 frozen, stages 2-4 trained) -> per-plane aggregator -> 3-plane fusion -> 3 logits."""
    def __init__(s, kind, T):
        super().__init__()
        bb = torchvision.models.convnext_tiny(weights='IMAGENET1K_V1'); bb.classifier[2] = nn.Identity(); s.bb = bb
        s.frozen = nn.ModuleList([bb.features[0], bb.features[1]])
        for p in s.frozen.parameters(): p.requires_grad = False
        s.mil = KneeMIL(768, PLANES, kind, T)
    def train(s, mode=True):
        super().train(mode); s.frozen.eval(); return s
    def forward(s, vols):
        n = [vols[p].shape[0] for p in PLANES]
        f = s.bb(torch.cat([vols[p] for p in PLANES]).contiguous(memory_format=torch.channels_last)).float()
        X = {p: t.unsqueeze(0) for p, t in zip(PLANES, f.split(n))}
        M = {p: torch.ones(1, k, dtype=torch.bool, device=f.device) for p, k in zip(PLANES, n)}
        return s.mil(X, M)


@torch.no_grad()
def predict(model, dl, tta=False, keep_attn=False):
    model.eval(); P, A = [], []
    for vols, _ in dl:
        ps = []
        for fl in ([False, True] if tta else [False]):
            with torch.autocast('cuda', dtype=torch.float16):
                lo, att = model({p: gpu_prep(v, False, fl) for p, v in vols.items()})
            ps.append(torch.sigmoid(lo.float()))
            if keep_attn and not fl: A.append({p: (a[0].float().cpu().numpy() if a is not None else None) for p, a in att.items()})
        P.append(torch.stack(ps).mean(0)[0].cpu().numpy())
    return (np.stack(P), A) if keep_attn else np.stack(P)


model = E2E(kind, T).to(dev).to(memory_format=torch.channels_last)
head = list(model.mil.parameters()); bbp = [p for n_, p in model.bb.named_parameters() if p.requires_grad]
opt = torch.optim.AdamW([{'params': bbp, 'lr': LR_BB}, {'params': head, 'lr': LR_HEAD}], weight_decay=WD)
steps = EPOCHS * math.ceil(len(tr) / ACCUM)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR_BB, LR_HEAD], total_steps=steps + 5, pct_start=0.1)
scaler = torch.cuda.amp.GradScaler()
ytr = tr[TASKS].values; pw = torch.tensor(((1 - ytr.mean(0)) / ytr.mean(0)).clip(max=10), dtype=torch.float32, device=dev)
dl_tr, dl_va, dl_te = loader(tr, 'train', True), loader(va, 'train', False), loader(te, 'valid', False)
best, best_state, bad, log, t0 = -1, None, 0, [], time.time()
for ep in range(EPOCHS):
    model.train(); opt.zero_grad(set_to_none=True); tl = 0
    for i, (vols, y) in enumerate(dl_tr):
        with torch.autocast('cuda', dtype=torch.float16):
            lo, _ = model({p: gpu_prep(v, True) for p, v in vols.items()})
        loss = (F.binary_cross_entropy_with_logits(lo.float(), y.to(dev)[None], pos_weight=pw, reduction='none')[0] * TW).mean() / ACCUM
        scaler.scale(loss).backward(); tl += loss.item() * ACCUM
        if (i + 1) % ACCUM == 0 or i + 1 == len(tr):
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
    pv = predict(model, dl_va); av = aucs(va[TASKS].values, pv); score = float(av[2])   # meniscus AUC on the internal validation fold
    log.append({'epoch': ep + 1, 'train_loss': tl / len(tr), 'val_auc': av, 'val_mean': score, 'min': (time.time() - t0) / 60})
    print(tag, log[-1], flush=True)
    if score > best: best, bad, best_state = score, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE: break
model.load_state_dict(best_state); torch.save(best_state, f'{RUN}{tag}.pt')
pt, att = predict(model, dl_te, tta=False, keep_attn=True); ptt = predict(model, dl_te, tta=True); pv = predict(model, dl_va, tta=True)
np.save(f'{RUN}{tag}_test.npy', pt); np.save(f'{RUN}{tag}_test_tta.npy', ptt); np.save(f'{RUN}{tag}_val_tta.npy', pv)
if T == 3: np.save(f'{RUN}{tag}_test_attn.npy', np.array(att, dtype=object), allow_pickle=True)
res = {'model': name, 'max_s': MAX_S, 'size': SIZE, 'seed': seed, 'best_val_mean': best, 'epochs': len(log), 'minutes': (time.time() - t0) / 60,
       'test_auc': aucs(te[TASKS].values, pt), 'test_auc_tta': aucs(te[TASKS].values, ptt), 'log': log}
json.dump(res, open(f'{RUN}{tag}.json', 'w'), default=float); print('DONE', tag, res['test_auc_tta'], flush=True)
