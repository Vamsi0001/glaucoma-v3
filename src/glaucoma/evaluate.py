"""Evaluation of finished runs -> tables T1 (Set 1), T2 (Set 2 + CLIP), T3 (gap),
figures, and statistical tests. Thresholds never use test photos:
  Set 1: Youden J on the inner validation split of each fold.
  Set 2: Youden J on the out-of-fold SOURCE predictions; test = 5-fold ensemble."""
import os, glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve

from .metrics import all_metrics, youden_threshold
from .stats import delong_test, mcnemar_test, holm
from .common import WD_SETS, XD_SETS, TEST_RULE
from .qc import md_table

METRIC_COLS = ["auc", "auc_pr", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "npv",
               "fpr", "fnr", "f1", "f1_normal", "macro_f1", "weighted_f1", "f2", "macro_precision", "macro_recall",
               "mcc", "kappa", "youden_j", "lr_pos", "lr_neg", "dor", "log_loss", "brier", "ece",
               "sens_at_90spec", "sens_at_95spec", "spec_at_90sens", "spec_at_95sens"]
MODEL_ORDER = ["custom_cnn", "resnet50", "densenet121", "efficientnet_b0", "deit_small", "swin_tiny", "clip_zeroshot"]


def load_runs(root):
    rows = []
    for d in glob.glob(os.path.join(root, "*", "done.json")):
        run = os.path.dirname(d)
        r = json.load(open(d)); c = json.load(open(os.path.join(run, "config.json")))
        p = pd.read_csv(os.path.join(run, "predictions.csv"))
        p["run_id"] = r["run_id"]; p["model"] = c["model"]; p["scheme"] = c["scheme"]; p["fold"] = c["fold"]
        p["tag"] = c.get("tag", "") or ""
        r["_dir"] = run
        rows.append((r, c, p))
    return rows


def epochs_report(runs):
    df = pd.DataFrame([dict(run_id=r["run_id"], model=r["model"], best_epoch=r["best_epoch"],
                            epochs_run=r["epochs_run"], max_epochs=r["max_epochs"], stopped_at_max=r["stopped_at_max"],
                            best_val_auc=r["best_val_auc"], minutes=r["minutes"]) for r, c, p in runs])
    return df


# ---------------------------------------------------------------- Set 1
def eval_within(runs, col="prob_tta"):
    preds = pd.concat([p for _, _, p in runs])
    out, keep = [], {}
    for (scheme, model, tag), g in preds.groupby(["scheme", "model", "tag"]):
        test_parts = []
        for fold, f in g.groupby("fold"):
            thr = youden_threshold(f[f.set == "val"].label, f[f.set == "val"][col])
            t = f[f.set == "test"].copy(); t["pred"] = (t[col] >= thr).astype(int); t["thr"] = thr
            test_parts.append(t)
        t = pd.concat(test_parts)
        m = all_metrics(t.label, t[col], float(t.thr.mean()), t.eye_group, pred=t.pred)
        m.update(scheme=scheme, dataset=WD_SETS[scheme], model=model + tag, n_folds=g.fold.nunique(),
                 auc_fold_sd=float(np.std([all_metrics(x.label, x[col], 0.5, ci=False)["auc"]
                                           for _, x in t.groupby("fold")])))
        out.append(m); keep[(scheme, model + tag)] = t
    return pd.DataFrame(out), keep


# ---------------------------------------------------------------- Set 2
def eval_cross(runs, col="prob_tta", clip=None):
    preds = pd.concat([p for _, _, p in runs]) if runs else pd.DataFrame()
    out, keep = [], {}
    for (scheme, model, tag), g in (preds.groupby(["scheme", "model", "tag"]) if len(preds) else []):
        oof = g[g.set == "val"]
        thr = youden_threshold(oof.label, oof[col])
        te = g[g.set == "test"].groupby("image_id").agg(label=("label", "first"), eye_group=("eye_group", "first"),
                                                         dataset=("dataset", "first"), p=(col, "mean"),
                                                         n_models=(col, "size")).reset_index()
        m = all_metrics(te.label, te.p, thr, te.eye_group)
        m.update(scheme=scheme, target=XD_SETS[scheme]["target"], model=model + tag, n_models=int(te.n_models.min()),
                 source_oof_auc=all_metrics(oof.label, oof[col], thr, ci=False)["auc"])
        out.append(m); keep[(scheme, model + tag)] = te.assign(thr=thr)
    if clip is not None:
        for scheme, cfg in XD_SETS.items():
            src = clip[clip.dataset.isin(cfg["sources"])]
            tgt = clip[clip.dataset == cfg["target"]]
            thr = youden_threshold(src.label, src.prob)
            m = all_metrics(tgt.label, tgt.prob, thr, tgt.eye_group)
            m.update(scheme=scheme, target=cfg["target"], model="clip_zeroshot", n_models=1,
                     source_oof_auc=all_metrics(src.label, src.prob, thr, ci=False)["auc"])
            out.append(m); keep[(scheme, "clip_zeroshot")] = tgt.rename(columns={"prob": "p"}).assign(thr=thr)
    return pd.DataFrame(out), keep


def mean_sd(t2):
    rows = []
    for model, g in t2.groupby("model"):
        r = dict(model=model, n_targets=len(g))
        for k in METRIC_COLS:
            if k in g:
                r[k + "_mean"] = float(g[k].mean()); r[k + "_sd"] = float(g[k].std(ddof=0))
        rows.append(r)
    return pd.DataFrame(rows)


def gap_table(t1, t2):
    rows = []
    for _, r in t2.iterrows():
        w = t1[(t1.dataset == r.target) & (t1.model == r.model)]
        if len(w):
            rows.append(dict(dataset=r.target, model=r.model, auc_within=float(w.auc.iloc[0]), auc_cross=float(r.auc),
                             gap=float(w.auc.iloc[0] - r.auc)))
    return pd.DataFrame(rows)


def delong_vs_best(t, keep, key, group_col):
    """For each group (dataset / target): DeLong of every model vs the best AUC model, Holm-corrected."""
    rows = []
    for gname, g in t.groupby(group_col):
        best = g.sort_values("auc", ascending=False).iloc[0]
        kb = keep[(best[key], best.model)]
        for _, r in g.iterrows():
            if r.model == best.model:
                continue
            k = keep[(r[key], r.model)]
            a = kb.set_index("image_id"); b = k.set_index("image_id")
            common = a.index.intersection(b.index)
            pa = a.loc[common, "p" if "p" in a else "prob_tta"]; pb = b.loc[common, "p" if "p" in b else "prob_tta"]
            d, pv = delong_test(a.loc[common, "label"].values, pa.values, pb.values)
            rows.append(dict(group=gname, best=best.model, model=r.model, auc_diff=d, p_delong=pv))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = np.concatenate([holm(g.p_delong.values) for _, g in df.groupby("group")])
        df = df.sort_values(["group", "p_holm"])
    return df


# ---------------------------------------------------------------- figures
def save_fig(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight"); fig.savefig(path + ".svg", bbox_inches="tight")
    plt.close(fig)


def roc_pr_cal(keep, groups, title, path, pcol="p"):
    for gname, items in groups.items():
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        for name, df in items:
            p = df[pcol] if pcol in df else df["prob_tta"]
            fpr, tpr, _ = roc_curve(df.label, p); ax[0].plot(fpr, tpr, label=name)
            pr, rc, _ = precision_recall_curve(df.label, p); ax[1].plot(rc, pr, label=name)
            fy, fx = calibration_curve(df.label, p, n_bins=10, strategy="quantile"); ax[2].plot(fx, fy, "o-", ms=3, label=name)
        ax[0].plot([0, 1], [0, 1], "k:", lw=0.8); ax[2].plot([0, 1], [0, 1], "k:", lw=0.8)
        for a, (xl, yl, tt) in zip(ax, [("1 - specificity", "sensitivity", "ROC"), ("recall", "precision", "PR"),
                                        ("mean predicted", "fraction glaucoma", "Calibration")]):
            a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(f"{title} {gname}: {tt}")
        ax[0].legend(fontsize=7, loc="lower right")
        save_fig(fig, f"{path}_{gname}")


def confusion_grid(t, path, group_col):
    groups = list(t[group_col].unique())
    models = [m for m in MODEL_ORDER if m in set(t.model)] + sorted(set(t.model) - set(MODEL_ORDER))
    fig, axes = plt.subplots(len(groups), len(models), figsize=(1.9 * len(models), 1.9 * len(groups)), squeeze=False)
    for i, g in enumerate(groups):
        for j, m in enumerate(models):
            ax = axes[i, j]; r = t[(t[group_col] == g) & (t.model == m)]
            ax.axis("off")
            if not len(r):
                continue
            r = r.iloc[0]; cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
            ax.imshow(cm, cmap="Blues")
            for (a, b), v in np.ndenumerate(cm):
                ax.text(b, a, str(v), ha="center", va="center", fontsize=8)
            ax.set_title(f"{g}\n{m}", fontsize=6)
    save_fig(fig, path)


# ---------------------------------------------------------------- record everything
def _pc(df, pcol):
    for c in (pcol, "p", "prob_tta", "prob"):
        if c in df:
            return df[c]
    raise KeyError(pcol)


def per_fold_table(keep, pcol):
    """Metrics of every fold (Set 1 / FT) with that fold's own validation threshold."""
    from .metrics import all_metrics
    rows = []
    for (scheme, model), df in keep.items():
        if "fold" not in df:
            continue
        for fold, f in df.groupby("fold"):
            thr = float(f.thr.iloc[0]) if "thr" in f else 0.5
            m = all_metrics(f.label, _pc(f, pcol), thr, f.eye_group, ci=False,
                            pred=f.pred if "pred" in f else None)
            m.update(scheme=scheme, model=model, fold=int(fold)); rows.append(m)
    return pd.DataFrame(rows)


def training_curves(runs, out, name):
    """All epoch histories in one CSV + loss / val-AUC curves per model (one line per run)."""
    hs = []
    for r, c, p in runs:
        f = os.path.join(r.get("_dir", ""), "history.csv")
        if os.path.exists(f):
            h = pd.read_csv(f); h["run_id"] = r["run_id"]; h["model"] = c["model"] + (c.get("tag", "") or "")
            h["scheme"] = c["scheme"]; h["fold"] = c["fold"]; hs.append(h)
    if not hs:
        return pd.DataFrame()
    H = pd.concat(hs, ignore_index=True)
    os.makedirs(os.path.join(out, "curves"), exist_ok=True)
    H.to_csv(os.path.join(out, "curves", f"{name}_training_history.csv"), index=False)
    cols = [k for k in ["train_loss", "val_loss", "val_auc", "loss", "align"] if k in H and H[k].notna().any()]
    if not cols:
        return H
    for scheme, g in H.groupby("scheme"):
        models = sorted(g.model.unique())
        fig, axes = plt.subplots(len(models), len(cols), figsize=(4.2 * len(cols), 2.6 * len(models)), squeeze=False)
        for i, m in enumerate(models):
            for j, k in enumerate(cols):
                ax = axes[i, j]
                for rid, x in g[g.model == m].groupby("run_id"):
                    ax.plot(x.epoch, x[k], lw=1, label=f"fold {x.fold.iloc[0]}")
                ax.set_title(f"{scheme} {m}: {k}", fontsize=8); ax.set_xlabel("epoch")
        axes[0, 0].legend(fontsize=6)
        save_fig(fig, os.path.join(out, "figures", f"{name}_training_{scheme}"))
    return H


def save_curves(keep, out, name, pcol):
    """Raw ROC / PR / calibration points and a 0..1 threshold sweep (all metrics) for every model and setting,
    plus a sweep figure (sensitivity, specificity, accuracy, macro F1, MCC vs threshold)."""
    from .metrics import curve_points
    d = os.path.join(out, "curves"); os.makedirs(d, exist_ok=True)
    tabs = {"roc": [], "pr": [], "calibration": [], "sweep": []}
    for (scheme, model), df in keep.items():
        p = _pc(df, pcol)
        cp = curve_points(df.label.values, p.values)
        if not cp:
            continue
        for k in ["roc", "pr", "calibration"]:
            tabs[k].append(pd.DataFrame(cp[k]).assign(scheme=scheme, model=model))
        tabs["sweep"].append(pd.DataFrame(cp["sweep"]).assign(scheme=scheme, model=model))
    for k, v in tabs.items():
        if v:
            pd.concat(v, ignore_index=True).to_csv(os.path.join(d, f"{name}_{k}_points.csv"), index=False)
    if tabs["sweep"]:
        S = pd.concat(tabs["sweep"], ignore_index=True)
        for scheme, g in S.groupby("scheme"):
            ks = ["sensitivity", "specificity", "accuracy", "macro_f1", "mcc"]
            fig, axes = plt.subplots(1, len(ks), figsize=(4 * len(ks), 3.4))
            for ax, k in zip(axes, ks):
                for m, x in g.groupby("model"):
                    ax.plot(x.threshold, x[k], lw=1, label=m)
                ax.set_title(f"{scheme}: {k} vs threshold", fontsize=8); ax.set_xlabel("threshold")
            axes[0].legend(fontsize=6)
            save_fig(fig, os.path.join(out, "figures", f"{name}_threshold_sweep_{scheme}"))


def record_everything(runs, keep, table, out, name, pcol):
    """Full metric table, per-fold table, curve points, training curves. Nothing is left out."""
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    table.to_csv(os.path.join(out, "tables", f"{name}_all_metrics.csv"), index=False)
    pf = per_fold_table(keep, pcol)
    if len(pf):
        pf.to_csv(os.path.join(out, "tables", f"{name}_per_fold_metrics.csv"), index=False)
    if keep:
        pd.concat([df.assign(scheme=s, model=m) for (s, m), df in keep.items()], ignore_index=True).to_csv(
            os.path.join(out, "tables", f"{name}_test_predictions.csv"), index=False)
    save_curves(keep, out, name, pcol)
    if runs:
        training_curves(runs, out, name)
