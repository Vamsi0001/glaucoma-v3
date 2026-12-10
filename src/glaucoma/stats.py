"""Statistical tests: DeLong (paired AUC), McNemar (paired decisions), Wilcoxon
(paired heat-map scores), Holm correction."""
import numpy as np
from scipy import stats as st


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t
    return out


def _fast_delong(preds_sorted, m):
    """Sun & Xu (2014) fast DeLong. preds_sorted: (k, n) with the m positives first."""
    n = preds_sorted.shape[1] - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01)); sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def delong_test(y, p1, p2):
    """Two-sided p-value for AUC(p1) != AUC(p2) on the same photos."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="mergesort")
    m = int(y.sum())
    if m == 0 or m == len(y):
        return float("nan"), float("nan")          # one class only: AUC undefined
    preds = np.vstack([np.asarray(p1)[order], np.asarray(p2)[order]])
    aucs, cov = _fast_delong(preds, m)
    l = np.array([1, -1])
    var = float(l @ cov @ l)
    if var <= 0:
        return float(aucs[0] - aucs[1]), 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0] - aucs[1]), float(2 * st.norm.sf(abs(z)))


def mcnemar_test(y, d1, d2):
    """Exact McNemar on correct / wrong decisions of two models."""
    y = np.asarray(y); c1 = np.asarray(d1) == y; c2 = np.asarray(d2) == y
    b = int((c1 & ~c2).sum()); c = int((~c1 & c2).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(st.binomtest(b, b + c, 0.5).pvalue)


def wilcoxon_test(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 5 or np.allclose(a[ok], b[ok]):
        return np.nan, 1.0
    r = st.wilcoxon(a[ok], b[ok])
    return float(r.statistic), float(r.pvalue)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float); n = len(p)
    order = np.argsort(p); adj = np.empty(n); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (n - rank) * p[i]); adj[i] = min(1.0, run)
    return adj
