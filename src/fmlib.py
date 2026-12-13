# fmlib.py - fastMRI+ cache, coronal MIL model with MRNet/ImageNet init, training and evaluation helpers (notebook 09)
import os, glob, math, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from sklearn.metrics import roc_auc_score
from mil import KneeMIL
PLANES = ['axial', 'coronal', 'sagittal']; TASKS = ['abnormal', 'acl', 'meniscus']
CACHE = '/kaggle/working/fmcache/'
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MEN = ['Meniscus Tear', 'Displaced Meniscal Tissue']; ACL = ['Ligament - ACL High Grade Sprain']


def find(pat): return sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))[0]


def load_vol(f):
    return torch.from_numpy(np.load(CACHE + f + '.npy'))            # uint8 (S,224,224)


def to_input(v, dev, train=False, max_s=24, flip=False):
    x = v.to(dev, non_blocking=True).float().div(255).unsqueeze(1)
    if train and x.shape[0] > max_s:
        keep = torch.sort(torch.randperm(x.shape[0], device=dev)[:max_s]).values; x = x[keep]
    if train:
        a = math.radians(np.random.uniform(-10, 10)); sc = np.random.uniform(0.9, 1.1); tx, ty = np.random.uniform(-.05, .05, 2)
        th = torch.tensor([[math.cos(a) / sc, -math.sin(a) / sc, tx], [math.sin(a) / sc, math.cos(a) / sc, ty]], device=dev, dtype=x.dtype)
        x = F.grid_sample(x, F.affine_grid(th.expand(x.shape[0], 2, 3), x.shape, align_corners=False), align_corners=False)
        if np.random.rand() < .5: x = x.flip(-1)
        g, b = np.random.uniform(.8, 1.2), np.random.uniform(-.1, .1); x = ((x - .5) * g + .5 + b).clamp(0, 1)
    if flip: x = x.flip(-1)
    return (x.repeat(1, 3, 1, 1) - MEAN.to(dev)) / STD.to(dev)


class CorMIL(nn.Module):
    """ResNet-18 + MRNet-style KneeMIL; uses only the coronal branch (other planes' embeddings = 0), so an MRNet
    checkpoint is the exact zero-shot model and fine-tuning starts from it."""
    def __init__(s, init='mrnet', ckpt=None):
        super().__init__()
        bb = torchvision.models.resnet18(weights='IMAGENET1K_V1' if init == 'imagenet' else None); bb.fc = nn.Identity(); s.bb = bb
        s.frozen = nn.ModuleList([bb.conv1, bb.bn1, bb.layer1, bb.layer2])
        s.mil = KneeMIL(512, PLANES, 'gated', 3)
        if init == 'mrnet': s.load_state_dict(torch.load(ckpt, map_location='cpu'))
        for p in s.frozen.parameters(): p.requires_grad = False
    def train(s, mode=True):
        super().train(mode); s.frozen.eval(); return s
    def forward(s, x):
        f = s.bb(x.contiguous(memory_format=torch.channels_last)).float(); S = f.shape[0]
        E, A = s.mil.agg['coronal'](f[None], torch.ones(1, S, dtype=torch.bool, device=f.device))
        z = torch.zeros_like(E[:, 0])
        lo = torch.cat([s.mil.heads[t](torch.cat([z, E[:, t], z], -1)) for t in range(3)], 1)
        return lo[0], A[0]


@torch.no_grad()
def predict(model, files, dev, tta=True):
    model.eval(); P, A = [], []
    for f in files:
        v = load_vol(f); ps = []
        for fl in ([False, True] if tta else [False]):
            with torch.autocast('cuda', dtype=torch.float16):
                lo, a = model(to_input(v, dev, flip=fl))
            ps.append(torch.sigmoid(lo.float()))
            if not fl: A.append(a.float().cpu().numpy())
        P.append(torch.stack(ps).mean(0).cpu().numpy())
    return np.stack(P), A


def aucs(Y, P):
    return [roc_auc_score(Y[:, t], P[:, t]) if 0 < Y[:, t].sum() < len(Y) else np.nan for t in range(Y.shape[1])]


def fit(model, tr_files, Ytr, va_files, Yva, dev, epochs=8, patience=3, accum=8, lr_bb=1e-4, lr_head=5e-4, log=print):
    head = list(model.mil.parameters()); bbp = [p for p in model.bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{'params': bbp, 'lr': lr_bb}, {'params': head, 'lr': lr_head}], weight_decay=1e-2)
    steps = epochs * math.ceil(len(tr_files) / accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_bb, lr_head], total_steps=steps + 5, pct_start=0.1)
    pos = Ytr.mean(0).clip(1e-3, 1 - 1e-3); pw = torch.tensor(((1 - pos) / pos).clip(1, 10), dtype=torch.float32, device=dev)
    scaler = torch.amp.GradScaler(); best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train(); order = np.random.permutation(len(tr_files)); opt.zero_grad()
        for i, j in enumerate(order):
            with torch.autocast('cuda', dtype=torch.float16):
                lo, _ = model(to_input(load_vol(tr_files[j]), dev, train=True))
            loss = F.binary_cross_entropy_with_logits(lo.float(), torch.tensor(Ytr[j], dtype=torch.float32, device=dev), pos_weight=pw) / accum
            scaler.scale(loss).backward()
            if (i + 1) % accum == 0 or i + 1 == len(order):
                scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
        pv, _ = predict(model, va_files, dev, tta=False); m = np.nanmean(aucs(Yva, pv))
        log(f'  ep {ep} val mean AUC {m:.3f}')
        if m > best: best, bad, best_state = m, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state); return best


def box_mask(bxs, size=320, flip=True, tol=0):
    m = np.zeros((size, size), bool)
    for _, b in bxs.iterrows():
        x0, y0, w, h = int(b.x), int(b.y), int(b.width), int(b.height)
        if flip: y0 = size - y0 - h
        m[max(y0 - tol, 0):y0 + h + tol, max(x0 - tol, 0):x0 + w + tol] = True
    return m


class BoxHead(nn.Module):
    """In-plane lesion localiser: ResNet-18 (MRNet fine-tuned) layer2/3/4 -> FPN-lite -> 28x28 logits for (ACL, meniscus)."""
    def __init__(s, ckpt):
        super().__init__()
        e = CorMIL('mrnet', ckpt); s.bb = e.bb; s.frozen = e.frozen
        s.l2 = nn.Conv2d(128, 64, 1); s.l3 = nn.Conv2d(256, 64, 1); s.l4 = nn.Conv2d(512, 64, 1)
        s.out = nn.Sequential(nn.Conv2d(192, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 2, 1))
    def train(s, mode=True):
        super().train(mode); s.frozen.eval(); return s
    def forward(s, x):
        b = s.bb; h = b.maxpool(b.relu(b.bn1(b.conv1(x)))); h = b.layer1(h); h2 = b.layer2(h); h3 = b.layer3(h2); h4 = b.layer4(h3)
        z = torch.cat([s.l2(h2), F.interpolate(s.l3(h3), size=h2.shape[-2:], mode='bilinear', align_corners=False),
                       F.interpolate(s.l4(h4), size=h2.shape[-2:], mode='bilinear', align_corners=False)], 1)
        return s.out(z)                                                  # (S,2,28,28)
