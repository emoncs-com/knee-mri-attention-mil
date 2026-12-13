# stats.py - AUC confidence intervals, DeLong test, Youden operating point, Holm correction
import numpy as np, scipy.stats as st
from sklearn.metrics import roc_auc_score, roc_curve


def bootstrap_auc(y, p, n=1000, seed=0):
    rng = np.random.RandomState(seed); a = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): a.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), np.percentile(a, 2.5), np.percentile(a, 97.5)


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    T2 = np.empty(N); T2[J] = T; return T2


def delong(y, p1, p2):
    """Two-sided DeLong test for two correlated AUCs on the same cases (Sun & Xu 2014 fast algorithm)."""
    y = np.asarray(y).astype(bool); P = np.vstack([p1, p2]); m, n = y.sum(), (~y).sum()
    pos, neg = P[:, y], P[:, ~y]
    tx = np.array([_midrank(r) for r in pos]); ty = np.array([_midrank(r) for r in neg]); tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    auc = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    z = (auc[0] - auc[1]) / np.sqrt(max(S[0, 0] + S[1, 1] - 2 * S[0, 1], 1e-12))
    return auc[0], auc[1], 2 * st.norm.sf(abs(z))


def youden(y, p):
    f, t, th = roc_curve(y, p); return th[np.argmax(t - f)]


def operating_point(y, p, thr):
    yh = p >= thr; tp = (yh & (y == 1)).sum(); tn = (~yh & (y == 0)).sum()
    return {'sensitivity': tp / max((y == 1).sum(), 1), 'specificity': tn / max((y == 0).sum(), 1), 'accuracy': (yh == y).mean()}


def holm(pvals):
    p = np.asarray(pvals); o = np.argsort(p); adj = np.empty_like(p, dtype=float); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return adj
