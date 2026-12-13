# run_e13.py - (a) zero-shot MRNet model and AdaBN on fastMRI+, (b) box-supervised in-plane localiser (5-fold, budgets 25%/100%)
import sys, os, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/kaggle/working')
from fmlib import *
dev = 'cuda'; torch.manual_seed(0); np.random.seed(0)
R5 = os.path.dirname(find('e2e/P_s0.pt')) + '/'; ex = pd.read_csv('/kaggle/working/fm_exams.csv'); boxes = pd.read_csv('/kaggle/working/fm_boxes.csv')
OUTD = '/kaggle/working/e13/'; os.makedirs(OUTD, exist_ok=True); logf = open(OUTD + 'e13.log', 'w')
def log(*a): print(*a, file=logf, flush=True)
Y = ex[TASKS].values.astype(np.float32); files = ex.file.tolist()
# ---------- (a) zero-shot and AdaBN (unlabelled target statistics) ----------
rows = []
for s in range(3):
    m = CorMIL('mrnet', f'{R5}P_s{s}.pt').to(dev); p, A0 = predict(m, files, dev); np.save(f'{OUTD}zeroshot_s{s}.npy', p)
    if s == 0: import pickle; pickle.dump(dict(zip(files, A0)), open(OUTD + 'zeroshot_attn.pkl', 'wb'))
    rows.append({'model': f'zero-shot s{s}', **dict(zip(TASKS, aucs(Y, p)))})
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d): mod.reset_running_stats(); mod.momentum = None
    m.train()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d): mod.train()
    with torch.no_grad():
        for f in files: m(to_input(load_vol(f), dev))
    p2, _ = predict(m, files, dev); np.save(f'{OUTD}adabn_s{s}.npy', p2)
    rows.append({'model': f'AdaBN s{s}', **dict(zip(TASKS, aucs(Y, p2)))}); log(rows[-2], rows[-1])
pd.DataFrame(rows).to_csv(OUTD + 'E12_zeroshot_adabn.csv', index=False)
# ---------- (b) box-supervised localiser ----------
S320 = 320
def slice_targets(f, S):
    """per-slice 28x28 targets for (ACL, meniscus); None if the task has no box in this volume."""
    out = {}
    for c, lab in enumerate([ACL, MEN]):
        b = boxes[(boxes.file == f) & boxes.label.isin(lab)]
        if len(b) == 0: continue
        for s in b['slice'].unique():
            if s < S: out.setdefault(int(s), {})[c] = box_mask(b[b['slice'] == s])
    return out
def to28(m):
    return F.adaptive_avg_pool2d(torch.tensor(m, dtype=torch.float32)[None, None], 28)[0, 0]
pos_by_task = {1: set(ex.file[ex.acl > 0]), 2: set(ex.file[ex.meniscus > 0])}
res = []
for budget in [0.25, 1.0]:
    for k in range(5):
        t0 = time.time(); te = ex[ex.fold == k]; tr = ex[(ex.fold != k) & ((ex.acl > 0) | (ex.meniscus > 0))]
        if budget < 1:
            rng = np.random.RandomState(k); pats = tr.patient.unique(); tr = tr[tr.patient.isin(rng.choice(pats, int(round(budget * len(pats))), replace=False))]
        # training samples: lesion slices (box target) + 2 random non-lesion slices per positive volume (empty target, only for that volume's positive tasks)
        samples = []
        for f in tr.file:
            S = load_vol(f).shape[0]; tg = slice_targets(f, S)
            for s, d in tg.items(): samples.append((f, s, d, [c for c in (0, 1) if f in pos_by_task[c + 1]]))
            les = set(tg); neg = [s for s in range(S) if s not in les]
            for s in np.random.choice(neg, min(2, len(neg)), replace=False): samples.append((f, int(s), {}, [c for c in (0, 1) if f in pos_by_task[c + 1]]))
        net = BoxHead(R5 + 'P_s0.pt').to(dev)
        params = [{'params': [p for p in net.bb.parameters() if p.requires_grad], 'lr': 5e-5}, {'params': list(net.l2.parameters()) + list(net.l3.parameters()) + list(net.l4.parameters()) + list(net.out.parameters()), 'lr': 1e-3}]
        opt = torch.optim.AdamW(params, weight_decay=1e-2); EP = 12; bs = 16; scaler = torch.amp.GradScaler()
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[5e-5, 1e-3], total_steps=EP * (len(samples) // bs + 1) + 5, pct_start=.1)
        cache = {}
        def get(f):
            if f not in cache: cache[f] = load_vol(f)
            return cache[f]
        for ep in range(EP):
            net.train(); order = np.random.permutation(len(samples))
            for i in range(0, len(order), bs):
                batch = [samples[j] for j in order[i:i + bs]]
                x = torch.stack([get(f)[s] for f, s, _, _ in batch]).to(dev).float().div(255).unsqueeze(1)
                fl = torch.rand(len(batch)) < .5
                tgt = torch.zeros(len(batch), 2, 28, 28); msk = torch.zeros(len(batch), 2, 1, 1)
                for bi, (f, s, d, valid) in enumerate(batch):
                    for c in valid: msk[bi, c] = 1
                    for c, m in d.items(): tgt[bi, c] = to28(m); msk[bi, c] = 1
                x = (x.repeat(1, 3, 1, 1) - MEAN.to(dev)) / STD.to(dev); tgt, msk = tgt.to(dev), msk.to(dev)
                x[fl] = x[fl].flip(-1); tgt[fl] = tgt[fl].flip(-1)
                with torch.autocast('cuda', dtype=torch.float16):
                    lo = net(x).float()
                bce = F.binary_cross_entropy_with_logits(lo, (tgt > 0.25).float(), pos_weight=torch.tensor(20., device=dev), reduction='none')
                pr = torch.sigmoid(lo); inter = (pr * tgt).sum((2, 3), keepdim=True); dice = 1 - (2 * inter + 1) / (pr.sum((2, 3), keepdim=True) + tgt.sum((2, 3), keepdim=True) + 1)
                has = (tgt.sum((2, 3), keepdim=True) > 0).float()
                loss = (bce * msk).sum() / (msk.sum() * 784 + 1) + (dice * msk * has).sum() / ((msk * has).sum() + 1)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        # evaluation on held-out fold: lesion slices of positive volumes
        net.eval()
        with torch.no_grad():
            for f in te.file:
                v = get(f); S = v.shape[0]; tg = slice_targets(f, S)
                if not tg: continue
                x = to_input(v, dev); hm = torch.sigmoid(net(x).float()); hm = (hm + torch.sigmoid(net(x.flip(-1)).float()).flip(-1)) / 2
                up = F.interpolate(hm, size=(S320, S320), mode='bilinear', align_corners=False).cpu().numpy()   # (S,2,320,320)
                smax = hm.flatten(2).max(-1).values.cpu().numpy()                                              # (S,2) slice score
                for c, task in [(0, 'acl'), (1, 'meniscus')]:
                    les = sorted(s for s, d in tg.items() if c in d)
                    if not les: continue
                    top1 = int(smax[:, c].argmax())
                    lab = ACL if c == 0 else MEN; b = boxes[(boxes.file == f) & boxes.label.isin(lab)]
                    for s in les:
                        m0 = box_mask(b[b['slice'] == s]); m15 = box_mask(b[b['slice'] == s], tol=15); mp = up[s, c]
                        y, xq = np.unravel_index(mp.argmax(), mp.shape)
                        res.append({'budget': budget, 'fold': k, 'task': task, 'file': f, 'slice': s, 'hit': bool(m0[y, xq]), 'hit_tol15': bool(m15[y, xq]),
                                    'energy_in_box': float(mp[m0].sum() / mp.sum()), 'chance': float(m0.mean()), 'chance_tol15': float(m15.mean()), 'centre_tol15': bool(m15[160, 160]),
                                    'is_top1_slice': s == top1, 'top1_is_lesion': top1 in les})
                    # 3-D: top-1 slice by heat-map maximum, then its peak
                    mp = up[top1, c]; y, xq = np.unravel_index(mp.argmax(), mp.shape)
                    ok = top1 in les and bool(box_mask(b[b['slice'] == top1], tol=15)[y, xq])
                    res.append({'budget': budget, 'fold': k, 'task': task + '_3d', 'file': f, 'slice': top1, 'hit': top1 in les, 'hit_tol15': ok})
        log(f'budget {budget} fold {k}: {len(samples)} training slices, {(time.time() - t0) / 60:.1f} min')
        pd.DataFrame(res).to_csv(OUTD + 'E13_box_localiser.csv', index=False)
log('DONE')
