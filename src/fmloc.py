# fmloc.py - fastMRI+ slice localisation, attention guidance, faithfulness and triage
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from mil import KneeMIL, fit, predict, pad_stack, aucs
from kneelib import seed_all, MENISCUS_LABELS, ACL_TEAR_LABELS

FM_TASKS = ['abnormal', 'acl', 'meniscus']
TASK_LABELS = {'abnormal': None, 'acl': ACL_TEAR_LABELS, 'meniscus': MENISCUS_LABELS}


def build_fm(feats, exams, boxes, dev='cuda'):
    """Padded coronal features, exam labels Y (N,3), radiologist slice masks G (N,3,S), folds."""
    files = exams.file.tolist()
    X, M = pad_stack(feats, files)
    S = X.shape[1]; G = np.zeros((len(files), 3, S), np.float32)
    for i, f in enumerate(files):
        b = boxes[boxes.file == f]
        for t, task in enumerate(FM_TASKS):
            lab = TASK_LABELS[task]
            s = (b if lab is None else b[b.label.isin(lab)])['slice'].values
            G[i, t, s[s < S]] = 1
    Y = torch.tensor(exams[FM_TASKS].values, dtype=torch.float32, device=dev)
    return {'coronal': X.to(dev)}, {'coronal': M.to(dev)}, Y, torch.tensor(G, device=dev), exams.fold.values


def make_guide(G, labelled, lam, eps=0.05):
    """L_guide = KL(q || a) on the attention of every task whose slice labels are available for that exam.
    q = (1-eps) * mask/|mask| + eps/S over the real slices; labelled: bool (N,3)."""
    def guide(att, b):
        a = att['coronal']                                 # (B,3,S) softmax attention
        if a is None: return 0.
        g = G[b][..., :a.shape[-1]]; use = labelled[b] & (g.sum(-1) > 0)
        if not use.any(): return a.sum() * 0
        valid = (a > 0).float(); n = valid.sum(-1, keepdim=True)
        q = (1 - eps) * g / g.sum(-1, keepdim=True).clamp(min=1) + eps * valid / n
        kl = (q * (torch.log(q + 1e-8) - torch.log(a + 1e-8)) * valid).sum(-1)
        return lam * kl[use].mean()
    return guide


def run_fm(name, X, M, Y, G, folds, budget=0.0, lam=0.0, kind='gated', T=3, seeds=(0, 1, 2), out=None, **kw):
    """Patient-grouped 5-fold CV. Test fold k, early-stopping fold k+1, train on the rest.
    budget = fraction of training exams (positives per task) whose radiologist slice labels are given to the guidance loss."""
    N, d = Y.shape[0], X['coronal'].shape[-1]; rows, OOF, ATT = [], [], []
    for seed in seeds:
        seed_all(seed); oof = np.zeros((N, 3)); att = np.zeros((N, 3, X['coronal'].shape[1]), np.float32)
        rng = np.random.RandomState(seed)
        for k in range(5):
            te = np.where(folds == k)[0]; va = np.where(folds == (k + 1) % 5)[0]; tr = np.where((folds != k) & (folds != (k + 1) % 5))[0]
            labelled = torch.zeros(N, 3, dtype=torch.bool, device=Y.device)
            if budget > 0 and lam > 0:
                for t in range(3):
                    pos = tr[(G[tr, t].sum(-1) > 0).cpu().numpy()]
                    pick = rng.choice(pos, int(round(budget * len(pos))), replace=False) if len(pos) else []
                    labelled[pick, t] = True
            guide = make_guide(G, labelled, lam) if (budget > 0 and lam > 0) else None
            model = KneeMIL(d, ['coronal'], kind, T).to(Y.device)
            fit(model, X, M, Y, torch.tensor(tr), torch.tensor(va), guide=guide, **kw)
            p, a = predict(model, X, M, torch.tensor(te), return_attn=True)
            oof[te] = p
            if a: att[te] = a['coronal'].numpy()
            if out and seed == seeds[0]: torch.save(model.state_dict(), f'{out}{name}_seed{seed}_fold{k}.pt')
        au = aucs(Y.cpu().numpy(), oof)
        rows.append({'model': name, 'seed': seed, 'budget': budget, 'lambda': lam, **{f'auc_{t}': v for t, v in zip(FM_TASKS, au)}})
        OOF.append(oof); ATT.append(att)
        print(name, seed, ' '.join(f'{t}={v:.3f}' for t, v in zip(FM_TASKS, au)))
    return pd.DataFrame(rows), np.stack(OOF), np.stack(ATT)


def loc_metrics(score, G, M, Y, t, k=3, tol=0):
    """Slice-localisation metrics for task t over exams that are positive AND have slice boxes.
    score: (N,S) slice ranking scores. tol: count a slice within +-tol of an annotated slice as a hit."""
    G = G[:, t].cpu().numpy() if torch.is_tensor(G) else G[:, t]
    M = M['coronal'].cpu().numpy() if isinstance(M, dict) else M
    rows = []
    for i in np.where((Y[:, t] > 0) & (G.sum(-1) > 0))[0]:
        n = int(M[i].sum()); s = np.asarray(score[i][:n], float); g = G[i][:n] > 0
        if tol: g = np.convolve(g.astype(float), np.ones(2 * tol + 1), 'same') > 0
        order = np.argsort(-s); ng = int((G[i][:n] > 0).sum())
        first = int(np.argmax(g[order])) + 1                        # slices read until the first annotated one
        from sklearn.metrics import roc_auc_score
        rows.append({'idx': i, 'hit@1': g[order[0]], f'hit@{k}': g[order[:k]].any(),
                     'recall@|G|': g[order[:ng]].mean(), 'slice_auc': roc_auc_score(g, s) if 0 < g.sum() < n else np.nan,
                     'slices_to_first': first, 'n_slices': n, 'n_annot': ng})
    return pd.DataFrame(rows)


def reference_rankings(G, M, t, seed=0):
    """Non-learned rankings: uniform (centre-out, anatomical prior) and random."""
    S = G.shape[-1]; Mn = M['coronal'].cpu().numpy(); rng = np.random.RandomState(seed)
    centre = np.zeros((len(Mn), S)); rand = rng.rand(len(Mn), S)
    for i in range(len(Mn)):
        n = int(Mn[i].sum()); centre[i, :n] = -np.abs(np.arange(n) - (n - 1) / 2)
    return {'centre-out prior': centre, 'random': rand}


@torch.no_grad()
def deletion_curve(model, X, M, idx, score, t, steps=10, insertion=False):
    """Remove (or insert) slices in the order given by `score`; return mean predicted probability per step."""
    Xc, Mc = X['coronal'][idx], M['coronal'][idx].clone(); out = []
    order = torch.tensor(np.argsort(-score[idx], 1).copy(), device=Mc.device)
    n = Mc.sum(1)
    for j in range(steps + 1):
        frac = j / steps; keep = Mc.clone()
        for r in range(len(idx)):
            m = int(round(frac * n[r].item())); sel = order[r][:n[r]][:m] if True else None
            sel = order[r][order[r] < n[r]][:m]
            if insertion:
                keep[r] = False; keep[r, sel] = True
                if m == 0: keep[r, order[r][order[r] < n[r]][:1]] = True
            else:
                keep[r, sel] = False
                if keep[r].sum() == 0: keep[r, order[r][order[r] < n[r]][-1]] = True
        model.eval(); p = torch.sigmoid(model({'coronal': Xc.float()}, {'coronal': keep})[0][:, t])
        out.append(p.mean().item())
    return np.array(out)


def grad_x_feature(model, X, M, idx, t):
    """Gradient x input on the cached slice features: one relevance score per slice."""
    model.eval(); x = X['coronal'][idx].float().clone().requires_grad_(True)
    lo = model({'coronal': x}, {'coronal': M['coronal'][idx]})[0][:, t].sum(); lo.backward()
    return (x.grad * x).sum(-1).detach().masked_fill(~M['coronal'][idx], -1e4).cpu().numpy()
