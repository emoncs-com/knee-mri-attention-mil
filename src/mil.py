# mil.py - slice aggregators, multi-plane multi-task model, training loop (frozen-feature stage)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score


class PlaneAgg(nn.Module):
    """Aggregates the slice features of one plane into T task embeddings.
    kind: mean | max | gru | transformer | attn (Ilse) | gated (Ilse gated). T>1 = one attention branch per task."""
    def __init__(self, d, kind='gated', h=256, a=128, T=3, drop=0.25, max_len=80):
        super().__init__(); self.kind, self.T = kind, T
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(d, h), nn.GELU())
        if kind in ('attn', 'gated'):
            self.V = nn.Linear(h, a); self.U = nn.Linear(h, a) if kind == 'gated' else None; self.w = nn.Linear(a, T)
        elif kind == 'transformer':
            self.cls = nn.Parameter(torch.zeros(1, 1, h)); self.pos = nn.Parameter(torch.randn(1, max_len + 1, h) * .02)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, 0.1, batch_first=True, norm_first=True), 2)
        elif kind == 'gru':
            self.rnn = nn.GRU(h, h // 2, batch_first=True, bidirectional=True)

    def forward(self, x, m):                      # x (B,S,d), m (B,S) True = real slice
        z = self.proj(x); B = z.shape[0]; mf = m[..., None].float(); A = None
        if self.kind == 'mean':
            e = (z * mf).sum(1) / mf.sum(1)
        elif self.kind == 'max':
            e = z.masked_fill(~m[..., None], -1e4).max(1).values
        elif self.kind == 'gru':
            o, _ = self.rnn(z); e = (o * mf).sum(1) / mf.sum(1)
        elif self.kind == 'transformer':
            t = torch.cat([self.cls.expand(B, -1, -1), z], 1) + self.pos[:, :z.shape[1] + 1]
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=m.device), ~m], 1)
            e = self.enc(t, src_key_padding_mask=pad)[:, 0]
        else:
            g = torch.tanh(self.V(z))
            if self.U is not None: g = g * torch.sigmoid(self.U(z))
            logits = self.w(g).transpose(1, 2).masked_fill(~m[:, None], -1e4)   # (B,T,S)
            A = logits.softmax(-1)
            E = A @ z                                                          # (B,T,h)
            return (E if self.T > 1 else E.expand(-1, 3, -1)), (A if self.T > 1 else A.expand(-1, 3, -1))
        return e[:, None].expand(-1, 3, -1), A


class KneeMIL(nn.Module):
    """One aggregator per plane -> concat plane embeddings per task -> per-task MLP head -> 3 logits."""
    def __init__(self, d, planes, kind='gated', T=3, h=256, drop=0.25):
        super().__init__(); self.planes = planes
        self.agg = nn.ModuleDict({p: PlaneAgg(d, kind, h, T=T, drop=drop) for p in planes})
        self.heads = nn.ModuleList([nn.Sequential(nn.Dropout(0.3), nn.Linear(h * len(planes), 128), nn.GELU(), nn.Linear(128, 1)) for _ in range(3)])

    def forward(self, X, M):                       # X, M: dicts plane -> (B,S,d), (B,S)
        outs = [self.agg[p](X[p], M[p]) for p in self.planes]
        E = torch.cat([o[0] for o in outs], -1)   # (B,3,h*P)
        logits = torch.cat([self.heads[t](E[:, t]) for t in range(3)], 1)
        return logits, {p: o[1] for p, o in zip(self.planes, outs)}


def pad_stack(feats, ids, smax=None):
    """list of (S,d) fp16 tensors -> padded (N,Smax,d) fp16 tensor + bool mask."""
    L = [feats[i] for i in ids]; smax = smax or max(len(t) for t in L); d = L[0].shape[1]
    X = torch.zeros(len(L), smax, d, dtype=torch.float16); M = torch.zeros(len(L), smax, dtype=torch.bool)
    for k, t in enumerate(L):
        n = min(len(t), smax); X[k, :n] = t[:n]; M[k, :n] = True
    return X, M


def aucs(y, p):
    return [roc_auc_score(y[:, t], p[:, t]) if 0 < y[:, t].sum() < len(y) else np.nan for t in range(y.shape[1])]


@torch.no_grad()
def predict(model, X, M, idx, bs=128, return_attn=False):
    model.eval(); P, A = [], {p: [] for p in X}
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        lo, att = model({p: X[p][b].float() for p in X}, {p: M[p][b] for p in M})
        P.append(torch.sigmoid(lo).cpu())
        if return_attn:
            for p in att:
                if att[p] is not None: A[p].append(att[p].cpu())
    P = torch.cat(P).numpy()
    return (P, {p: torch.cat(v) for p, v in A.items() if v}) if return_attn else P


def fit(model, X, M, Y, tr, va, epochs=60, lr=1e-3, wd=1e-2, bs=32, patience=12, slice_drop=0.1, pos_weight=True, guide=None):
    """Train on indices tr, early-stop on mean val AUC over the 3 tasks. guide: optional callable(model, X, M, batch_idx) -> extra loss."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(20, epochs * int(np.ceil(len(tr) / bs))), pct_start=0.1)
    yt = Y[tr]; pw = ((1 - yt.mean(0)) / yt.mean(0)).clamp(max=10) if pos_weight else None
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train(); perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; Mb = {p: M[p][b] for p in M}
            if slice_drop:
                Mb = {p: m & ((torch.rand_like(m, dtype=torch.float) > slice_drop) | (m.cumsum(1) == 1)) for p, m in Mb.items()}
            lo, att = model({p: X[p][b].float() for p in X}, Mb)
            loss = F.binary_cross_entropy_with_logits(lo, Y[b], pos_weight=pw)
            if guide is not None: loss = loss + guide(att, b)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        score = np.nanmean(aucs(Y[va].cpu().numpy(), predict(model, X, M, va)))
        if score > best: best, bad, best_state = score, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    return best, ep + 1
