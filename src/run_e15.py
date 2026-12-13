# run_e15.py NAME SEED - few-label attention guidance on the END-TO-END fine-tuned model (MRNet-init ResNet-18 + task-wise gated MIL)
# fastMRI+ coronal, patient-grouped 5-fold CV (test k, val k+1, train rest), out-of-fold predictions and attention
import sys, os, time, pickle, numpy as np, pandas as pd, torch, torch.nn.functional as F, math
sys.path.insert(0, '/kaggle/working')
from fmlib import *
name, seed = sys.argv[1], int(sys.argv[2]); budget = {'U': 0.0, 'G5': .05, 'G25': .25, 'G100': 1.0}[name]; LAM, EPS = 0.5, 0.05
dev = 'cuda'; torch.manual_seed(seed); np.random.seed(seed); torch.backends.cudnn.benchmark = True
R5 = os.path.dirname(find('e2e/P_s0.pt')) + '/'; ex = pd.read_csv('/kaggle/working/fm_exams.csv'); bx = pd.read_csv('/kaggle/working/fm_boxes.csv')
OUTD = '/kaggle/working/e15/'; os.makedirs(OUTD, exist_ok=True); logf = open(f'{OUTD}{name}_s{seed}.log', 'w')
def log(*a): print(*a, file=logf, flush=True)
LAB = [None, ACL, MEN]
SL = {}                                                   # file -> {task: set(lesion slices)}
for f, g in bx.groupby('file'):
    SL[f] = {t: set(int(s) for s in (g if LAB[t] is None else g[g.label.isin(LAB[t])])['slice']) for t in range(3)}
Y = ex[TASKS].values.astype(np.float32); P = np.zeros_like(Y); ATT = {}; rng = np.random.RandomState(seed)

def kl_guide(a, keep, lab):
    """a (3,S') attention over kept slices; lab {t: set}; KL(q||a), q = (1-eps) uniform on lesion slices + eps uniform."""
    ls = []
    for t, s in lab.items():
        g = torch.tensor([int(k) in s for k in keep], dtype=torch.float32, device=a.device)
        if g.sum() == 0: continue
        q = (1 - EPS) * g / g.sum() + EPS / len(g)
        ls.append((q * (torch.log(q + 1e-8) - torch.log(a[t].float() + 1e-8))).sum())
    return torch.stack(ls).mean() if ls else None

def fit_g(model, trf, Ytr, labelled, va_files, Yva, epochs=8, patience=3, accum=8, lr_bb=1e-4, lr_head=5e-4, max_s=24):
    head = list(model.mil.parameters()); bbp = [p for p in model.bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{'params': bbp, 'lr': lr_bb}, {'params': head, 'lr': lr_head}], weight_decay=1e-2)
    steps = epochs * math.ceil(len(trf) / accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_bb, lr_head], total_steps=steps + 5, pct_start=0.1)
    pos = Ytr.mean(0).clip(1e-3, 1 - 1e-3); pw = torch.tensor(((1 - pos) / pos).clip(1, 10), dtype=torch.float32, device=dev)
    scaler = torch.amp.GradScaler(); best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train(); order = np.random.permutation(len(trf)); opt.zero_grad(); kls = []
        for i, j in enumerate(order):
            v = load_vol(trf[j]); S = v.shape[0]
            keep = np.sort(np.random.choice(S, max_s, replace=False)) if S > max_s else np.arange(S)
            with torch.autocast('cuda', dtype=torch.float16):
                lo, a = model(to_input(v[keep], dev, train=True, max_s=10 ** 6))
            loss = F.binary_cross_entropy_with_logits(lo.float(), torch.tensor(Ytr[j], dtype=torch.float32, device=dev), pos_weight=pw)
            if trf[j] in labelled:
                kl = kl_guide(a, keep, labelled[trf[j]])
                if kl is not None: loss = loss + LAM * kl; kls.append(kl.item())
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0 or i + 1 == len(order):
                scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
        pv, _ = predict(model, va_files, dev, tta=False); m = np.nanmean(aucs(Yva, pv))
        log(f'  ep {ep} val mean AUC {m:.3f} KL {np.mean(kls) if kls else 0:.3f} (n {len(kls)})')
        if m > best: best, bad, best_state = m, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state); return best

for k in range(5):
    t0 = time.time(); te = ex.fold == k; va = ex.fold == (k + 1) % 5; tr = ~(te | va); trf = ex[tr]
    labelled = {}
    if budget > 0:                                        # same rule as frozen-feature runs: fraction of training positives WITH boxes, per task
        for t in range(3):
            pos = [f for f in trf.file[trf[TASKS[t]] > 0] if f in SL and SL[f][t]]
            pick = rng.choice(pos, int(round(budget * len(pos))), replace=False) if pos else []
            for f in pick: labelled.setdefault(f, {})[t] = SL[f][t]
    model = CorMIL('mrnet', R5 + f'P_s{seed}.pt').to(dev).to(memory_format=torch.channels_last)
    b = fit_g(model, trf.file.tolist(), trf[TASKS].values.astype(np.float32), labelled, ex[va].file.tolist(), Y[va.values])
    p, a = predict(model, ex[te].file.tolist(), dev); P[te.values] = p
    for f, aa in zip(ex[te].file, a): ATT[f] = aa
    log(f'fold {k}: train {len(trf)} vols, labelled {len(labelled)}, best val {b:.3f}, test AUC {np.round(aucs(Y[te.values], p), 3).tolist()}, {(time.time() - t0) / 60:.1f} min')
np.save(f'{OUTD}{name}_s{seed}_oof.npy', P); pickle.dump(ATT, open(f'{OUTD}{name}_s{seed}_attn.pkl', 'wb'))
log('DONE', name, seed, np.round(aucs(Y, P), 3).tolist())
