"""Metrics. AUC with 95 % CI from an eye-group bootstrap is the primary metric.
Every metric below is recorded for every model and setting (nothing is dropped):
threshold-free: AUC-ROC, AUC-PR (average precision), log-loss, Brier, ECE, sensitivity at 90/95 % specificity,
specificity at 90/95 % sensitivity;
at the chosen threshold: accuracy, balanced accuracy, sensitivity (recall), specificity, precision (PPV), NPV,
FPR, FNR, F1 (glaucoma), F1 (normal), macro F1, weighted F1, F2, macro precision, macro recall, MCC, Cohen kappa,
Youden J, LR+, LR-, diagnostic odds ratio, TN/FP/FN/TP. Bootstrap 95 % CIs (eye groups) for the main ones."""
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve, confusion_matrix,
                             matthews_corrcoef, brier_score_loss, log_loss, cohen_kappa_score, f1_score,
                             precision_score, recall_score, fbeta_score)

CI_METRICS = ["auc", "auc_pr", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "npv",
              "f1", "macro_f1", "mcc", "kappa"]


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    k = int(np.argmax(j))
    return float(min(max(thr[k], 0.0), 1.0))


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a) & (p <= b)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def sens_at_spec(y, p, spec=0.95):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= (1 - spec)
    return float(tpr[ok].max()) if ok.any() else 0.0


def spec_at_sens(y, p, sens=0.95):
    fpr, tpr, _ = roc_curve(y, p)
    ok = tpr >= sens
    return float((1 - fpr[ok]).max()) if ok.any() else 0.0


def _div(a, b):
    return float(a / b) if b else np.nan


def threshold_metrics(y, pred):
    """All metrics that need hard decisions."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens, spec = _div(tp, tp + fn), _div(tn, tn + fp)
    prec, npv = _div(tp, tp + fp), _div(tn, tn + fn)
    two = len(np.unique(y)) == 2
    lrp = _div(sens, 1 - spec) if not np.isnan(sens) and not np.isnan(spec) else np.nan
    lrn = _div(1 - sens, spec) if not np.isnan(sens) and not np.isnan(spec) else np.nan
    z = dict(zero_division=0)
    return dict(
        accuracy=float((pred == y).mean()),
        balanced_accuracy=float(np.nanmean([sens, spec])),
        sensitivity=sens, specificity=spec, precision=prec, npv=npv,
        fpr=_div(fp, fp + tn), fnr=_div(fn, fn + tp),
        f1=float(f1_score(y, pred, pos_label=1, **z)),
        f1_normal=float(f1_score(y, pred, pos_label=0, **z)),
        macro_f1=float(f1_score(y, pred, average="macro", labels=[0, 1], **z)),
        weighted_f1=float(f1_score(y, pred, average="weighted", labels=[0, 1], **z)),
        f2=float(fbeta_score(y, pred, beta=2, pos_label=1, **z)),
        macro_precision=float(precision_score(y, pred, average="macro", labels=[0, 1], **z)),
        macro_recall=float(recall_score(y, pred, average="macro", labels=[0, 1], **z)),
        mcc=float(matthews_corrcoef(y, pred)) if two else np.nan,
        kappa=float(cohen_kappa_score(y, pred)) if two else np.nan,
        youden_j=float(sens + spec - 1) if not (np.isnan(sens) or np.isnan(spec)) else np.nan,
        lr_pos=lrp, lr_neg=lrn,
        dor=_div(tp * tn, fp * fn) if fp * fn else np.nan,
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def score_metrics(y, p):
    """All threshold-free metrics."""
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(float)
    two = len(np.unique(y)) == 2
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return dict(
        auc=float(roc_auc_score(y, p)) if two else np.nan,
        auc_pr=float(average_precision_score(y, p)) if two else np.nan,
        log_loss=float(log_loss(y, pc, labels=[0, 1])),
        brier=float(brier_score_loss(y, p)), ece=ece(y, p),
        sens_at_90spec=sens_at_spec(y, p, 0.90) if two else np.nan,
        sens_at_95spec=sens_at_spec(y, p, 0.95) if two else np.nan,
        spec_at_90sens=spec_at_sens(y, p, 0.90) if two else np.nan,
        spec_at_95sens=spec_at_sens(y, p, 0.95) if two else np.nan,
    )


def bootstrap_ci(y, p, pred, groups=None, n=1000, seed=42):
    """95 % CIs for CI_METRICS, resampling eye groups (so repeat photos stay together)."""
    y, p, pred = np.asarray(y).astype(int), np.asarray(p).astype(float), np.asarray(pred).astype(int)
    rng = np.random.default_rng(seed)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable"); counts = np.bincount(inv)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    vals = {k: [] for k in CI_METRICS}
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([order[starts[g]:starts[g] + counts[g]] for g in pick])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        tm = threshold_metrics(yy, pred[idx])
        tm["auc"] = roc_auc_score(yy, p[idx]); tm["auc_pr"] = average_precision_score(yy, p[idx])
        for k in CI_METRICS:
            vals[k].append(tm[k])
    out = {}
    for k in CI_METRICS:
        v = np.asarray(vals[k], float); v = v[~np.isnan(v)]
        out[k + "_ci_low"] = float(np.percentile(v, 2.5)) if len(v) else np.nan
        out[k + "_ci_high"] = float(np.percentile(v, 97.5)) if len(v) else np.nan
    return out


def bootstrap_auc_ci(y, p, groups=None, n=1000, seed=42):
    c = bootstrap_ci(y, p, (np.asarray(p) >= 0.5).astype(int), groups, n, seed)
    return c["auc_ci_low"], c["auc_ci_high"]


def all_metrics(y, p, thr, groups=None, ci=True, pred=None):
    """pred: optional decisions (e.g. per-fold thresholds); otherwise p >= thr."""
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(float)
    pred = (p >= thr).astype(int) if pred is None else np.asarray(pred).astype(int)
    m = dict(n=int(len(y)), n_pos=int(y.sum()), n_neg=int(len(y) - y.sum()), threshold=float(thr))
    m.update(score_metrics(y, p)); m.update(threshold_metrics(y, pred))
    if ci and len(np.unique(y)) == 2:
        m.update(bootstrap_ci(y, p, pred, groups))
    return m


def curve_points(y, p):
    """Raw points of ROC, PR and calibration curves plus a full threshold sweep, for saving as CSV."""
    from sklearn.metrics import precision_recall_curve
    from sklearn.calibration import calibration_curve
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(float)
    if len(np.unique(y)) < 2:
        return {}
    fpr, tpr, rt = roc_curve(y, p)
    pr, rc, pt = precision_recall_curve(y, p)
    fy, fx = calibration_curve(y, p, n_bins=10, strategy="quantile")
    sweep = []
    for t in np.round(np.linspace(0, 1, 101), 2):
        r = threshold_metrics(y, (p >= t).astype(int)); r["threshold"] = float(t); sweep.append(r)
    return dict(roc=dict(fpr=fpr, tpr=tpr, threshold=rt),
                pr=dict(recall=rc, precision=pr, threshold=np.append(pt, np.nan)),
                calibration=dict(mean_predicted=fx, fraction_glaucoma=fy),
                sweep=sweep)
