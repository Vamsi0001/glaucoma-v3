"""One function per Kaggle notebook (train = GPU runs, test = evaluation only)."""
import os, glob, json, shutil
import numpy as np, pandas as pd

from .common import Logger, save_json, TEST_RULE, XD_SETS, WD_SETS
from . import experiments as E
from .qc import md_table


# ---------------------------------------------------------------- inputs
def find_phase1():
    hits = sorted(glob.glob("/kaggle/input/**/phase1/manifest/manifest.csv", recursive=True), key=len)
    assert hits, "Add Input: the output of notebook 'glaucoma-v3 01 prepare data'"
    return os.path.dirname(os.path.dirname(hits[0]))


def find_exp(phase_dir):
    """Folders '<...>/experiments/<phase_dir>' in attached notebook outputs."""
    roots = set()
    for base in ["/kaggle/input/**", "/kaggle/working"]:
        roots |= {os.path.dirname(os.path.dirname(os.path.dirname(p))) for p in
                  glob.glob(f"{base}/experiments/{phase_dir}/*/done.json", recursive=True)}
        roots |= {os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(p)))) for p in
                  glob.glob(f"{base}/experiments/{phase_dir}/*/optuna/best_params.json", recursive=True)}
    return sorted(roots, key=lambda r: (r.startswith("/kaggle/working"), r))   # earlier phases (inputs) first


def collect(phase_dir):
    """All finished runs of a phase (inputs + this session), each run counted once."""
    from .evaluate import load_runs
    out, seen = [], set()
    for r in find_exp(phase_dir):
        for x in load_runs(os.path.join(r, phase_dir)):
            if x[0]["run_id"] not in seen:
                seen.add(x[0]["run_id"]); out.append(x)
    return out


def restore(phase_dir, exp_root, log, pattern="*"):
    """Continue an interrupted phase: copy finished runs from an earlier version of this
    notebook (attach its output as an input)."""
    n = 0
    for root in find_exp(phase_dir):
        if os.path.abspath(root).startswith("/kaggle/working"):
            continue
        for run in glob.glob(os.path.join(root, phase_dir, pattern)):
            dst = os.path.join(exp_root, phase_dir, os.path.basename(run))
            done = os.path.exists(os.path.join(run, "done.json")) or os.path.exists(os.path.join(run, "optuna", "done.json"))
            if done and not os.path.exists(dst):
                shutil.copytree(run, dst); n += 1
    log(f"restored {n} finished runs of {phase_dir} from earlier versions")


def status_table(exp_root, phase_dir):
    rows = []
    for d in sorted(glob.glob(os.path.join(exp_root, phase_dir, "*"))):
        f = os.path.join(d, "done.json") if os.path.exists(os.path.join(d, "done.json")) else os.path.join(d, "optuna", "done.json")
        if os.path.exists(f):
            r = json.load(open(f)); r.pop("_pred", None); r.pop("params", None); r.pop("best_params", None)
            rows.append(r)
    return pd.DataFrame(rows)


def write_runs_log(exp_root, phase, version_note=""):
    """logs/runs.csv: run id, phase, date, Kaggle version, GPU minutes, status."""
    import datetime
    st = status_table(exp_root, phase)
    if not len(st):
        return st
    key = "run_id" if "run_id" in st else "study"
    df = pd.DataFrame(dict(run_id=st[key], phase=phase, date=datetime.date.today().isoformat(),
                           kaggle_version=version_note, gpu_minutes=st.get("minutes"), status="done"))
    os.makedirs(os.path.join(exp_root, "..", "logs"), exist_ok=True)
    df.to_csv(os.path.join(exp_root, "..", "logs", f"runs_{phase}.csv"), index=False)
    return df


# ---------------------------------------------------------------- Phase 2
def p2_tune(out="/kaggle/working", smoke=False, hours=11.0, n_trials=20, models=None):
    exp = os.path.join(out, "experiments"); log = Logger(os.path.join(out, "logs", "phase2.log"))
    log(TEST_RULE); log("Optuna on the two SOURCE datasets of each cross-dataset setting only.")
    p1 = find_phase1(); restore("02_tune", exp, log)
    jobs = E.tune_jobs(models or E.TRAINABLE, n_trials=n_trials, smoke=smoke)
    if smoke:
        jobs = [j for j in jobs if j["scheme"] == "XD-L"]
    E.launch(jobs, p1, exp, hours=hours, log=log)
    st = status_table(exp, "02_tune"); log("\n" + md_table(st)); write_runs_log(exp, "02_tune")
    return st


# ---------------------------------------------------------------- Phase 3 (Set 1)
def p3_train(out="/kaggle/working", smoke=False, hours=11.0, models=None):
    exp = os.path.join(out, "experiments"); log = Logger(os.path.join(out, "logs", "phase3.log"))
    log(TEST_RULE); log("Set 1 within-dataset: fixed default settings (no Optuna).")
    p1 = find_phase1(); restore("03_within", exp, log)
    jobs = E.wd_jobs(models or E.TRAINABLE, folds=[0] if smoke else range(5), smoke=smoke)
    if smoke:
        jobs = [j for j in jobs if j["scheme"] == "WD-L"]
    E.launch(jobs, p1, exp, hours=hours, log=log)
    st = status_table(exp, "03_within"); write_runs_log(exp, "03_within")
    log(f"runs done: {len(st)}; stopped at max epochs: {int(st.stopped_at_max.sum()) if len(st) else 0}")
    return st


def p3_test(out="/kaggle/working/results"):
    from .evaluate import load_runs, eval_within, epochs_report, delong_vs_best, roc_pr_cal, confusion_grid
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    runs = collect("03_within")
    t1, keep = eval_within(runs, "prob_tta")
    t1_notta, _ = eval_within(runs, "prob")
    t1.to_csv(os.path.join(out, "tables", "T1_within.csv"), index=False)
    t1_notta.to_csv(os.path.join(out, "tables", "T1_within_noTTA.csv"), index=False)
    ep = epochs_report(runs); ep.to_csv(os.path.join(out, "tables", "epochs_within.csv"), index=False)
    dl = delong_vs_best(t1, keep, "scheme", "dataset"); dl.to_csv(os.path.join(out, "tables", "T1_delong.csv"), index=False)
    groups = {}
    for (scheme, model), df in keep.items():
        groups.setdefault(WD_SETS[scheme], []).append((model, df))
    roc_pr_cal(keep, groups, "Set 1", os.path.join(out, "figures", "set1"), pcol="prob_tta")
    confusion_grid(t1, os.path.join(out, "figures", "set1_confusion"), "dataset")
    from .evaluate import record_everything
    record_everything(runs, keep, t1, out, "set1", "prob_tta")
    record_everything([], {k: v for k, v in eval_within(runs, "prob")[1].items()}, t1_notta, out, "set1_noTTA", "prob")
    cols = ["dataset", "model", "auc", "auc_ci_low", "auc_ci_high", "auc_fold_sd", "auc_pr", "accuracy", "balanced_accuracy",
            "sensitivity", "specificity", "precision", "npv", "f1", "macro_f1", "weighted_f1", "mcc", "kappa",
            "log_loss", "brier", "ece", "sens_at_95spec"]
    with open(os.path.join(out, "tables", "T1_within.md"), "w") as f:
        f.write("# T1 Set 1 within-dataset (5-fold, eye-grouped CV; TTA)\n\n" + TEST_RULE + "\n\n" +
                md_table(t1.reindex(columns=cols).sort_values(["dataset", "auc"], ascending=[True, False])) +
                "\n## DeLong vs best model per dataset (Holm)\n\n" + (md_table(dl) if len(dl) else "n/a\n") +
                f"\n## Epochs\n\nRuns: {len(ep)}; best epoch at max: {int(ep.stopped_at_max.sum())}\n\n" +
                md_table(ep.groupby("model")[["best_epoch", "epochs_run", "minutes"]].mean().reset_index()))
    return t1


# ---------------------------------------------------------------- Phase 4 (Set 2 + CLIP)
def p4_train(out="/kaggle/working", smoke=False, hours=11.0, models=None, clip=True):
    exp = os.path.join(out, "experiments"); log = Logger(os.path.join(out, "logs", "phase4.log"))
    log(TEST_RULE); log("Set 2 cross-dataset: fixed default settings for all models, 5-fold CV ensemble, 100 % target test.")
    p1 = find_phase1(); restore("04_cross", exp, log, pattern="*_f[0-9]")
    jobs = E.xd_jobs(models or E.TRAINABLE, folds=[0] if smoke else range(5), best_from=None, smoke=smoke)
    if smoke:
        jobs = [j for j in jobs if j["scheme"] == "XD-L"]
    E.launch(jobs, p1, exp, hours=hours, log=log)
    if clip:
        import torch
        from .train import Phase1
        from .clipzs import run_clip
        os.makedirs(os.path.join(exp, "04_cross_clip"), exist_ok=True)
        f = os.path.join(exp, "04_cross_clip", "clip_predictions.csv")
        if not os.path.exists(f):
            run_clip(Phase1(p1), torch.device("cuda" if torch.cuda.is_available() else "cpu"), f, log)
    st = status_table(exp, "04_cross"); write_runs_log(exp, "04_cross")
    return st


def p4_test(out="/kaggle/working/results"):
    from .evaluate import (load_runs, eval_cross, eval_within, epochs_report, mean_sd, gap_table, delong_vs_best,
                           roc_pr_cal, confusion_grid)
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    runs = collect("04_cross")
    clipf = sorted(glob.glob("/kaggle/input/**/04_cross_clip/clip_predictions.csv", recursive=True))
    clip = pd.read_csv(clipf[0]) if clipf else None
    t2, keep = eval_cross(runs, "prob_tta", clip)
    t2n, _ = eval_cross(runs, "prob", clip)
    t2.to_csv(os.path.join(out, "tables", "T2_cross.csv"), index=False)
    t2n.to_csv(os.path.join(out, "tables", "T2_cross_noTTA.csv"), index=False)
    ms = mean_sd(t2); ms.to_csv(os.path.join(out, "tables", "T2_cross_mean_sd.csv"), index=False)
    wruns = collect("03_within")
    t3 = gap_table(eval_within(wruns)[0], t2) if wruns else pd.DataFrame()
    t3.to_csv(os.path.join(out, "tables", "T3_gap.csv"), index=False)
    dl = delong_vs_best(t2, keep, "scheme", "target"); dl.to_csv(os.path.join(out, "tables", "T2_delong.csv"), index=False)
    ep = epochs_report(runs); ep.to_csv(os.path.join(out, "tables", "epochs_cross.csv"), index=False)
    groups = {}
    for (scheme, model), df in keep.items():
        groups.setdefault(XD_SETS[scheme]["target"], []).append((model, df))
    roc_pr_cal(keep, groups, "Set 2", os.path.join(out, "figures", "set2"), pcol="p")
    confusion_grid(t2, os.path.join(out, "figures", "set2_confusion"), "target")
    from .evaluate import record_everything
    record_everything(runs, keep, t2, out, "set2", "p")
    record_everything([], eval_cross(runs, "prob", clip)[1], t2n, out, "set2_noTTA", "p")
    cols = ["target", "model", "auc", "auc_ci_low", "auc_ci_high", "auc_pr", "accuracy", "balanced_accuracy", "sensitivity",
            "specificity", "precision", "npv", "f1", "macro_f1", "weighted_f1", "mcc", "kappa", "log_loss", "brier", "ece",
            "sens_at_95spec", "threshold", "source_oof_auc"]
    with open(os.path.join(out, "tables", "T2_T3.md"), "w") as f:
        f.write("# T2 Set 2 cross-dataset (leave-one-dataset-out; 5-fold ensemble; TTA)\n\n" + TEST_RULE + "\n\n" +
                md_table(t2.reindex(columns=cols).sort_values(["target", "auc"], ascending=[True, False])) +
                "\n## Mean ± SD over the 3 held-out datasets\n\n" + md_table(ms.reindex(columns=["model", "auc_mean", "auc_sd", "accuracy_mean", "accuracy_sd", "balanced_accuracy_mean",
                                                                              "balanced_accuracy_sd", "macro_f1_mean", "macro_f1_sd", "mcc_mean", "mcc_sd"])) +
                "\n## DeLong vs best per target (Holm)\n\n" + (md_table(dl) if len(dl) else "n/a\n") +
                "\n# T3 Generalisation gap (AUC within - AUC cross)\n\n" + (md_table(t3) if len(t3) else "n/a\n"))
    return t2, t3


# ---------------------------------------------------------------- Phase 5 (domain adaptation)
def pick_models(cross_root):
    """Best CNN and best transformer by mean SOURCE out-of-fold AUC (no target data)."""
    from .evaluate import load_runs
    from .metrics import all_metrics
    from .models import FAMILY
    runs = load_runs(os.path.join(cross_root, "04_cross"))
    p = pd.concat([x for _, _, x in runs]); p = p[(p.set == "val") & (p.tag == "")]
    rows = []
    for (s, m), g in p.groupby(["scheme", "model"]):
        rows.append(dict(scheme=s, model=m, source_auc=all_metrics(g.label, g.prob_tta, 0.5, ci=False)["auc"]))
    t = pd.DataFrame(rows).groupby("model").source_auc.mean().reset_index()
    t["family"] = t.model.map(FAMILY)
    cnn = t[(t.family == "cnn") & (t.model != "custom_cnn")].sort_values("source_auc").model.iloc[-1]
    trf = t[t.family == "transformer"].sort_values("source_auc").model.iloc[-1]
    return cnn, trf, t


def p5_train(out="/kaggle/working", smoke=False, hours=11.0):
    exp = os.path.join(out, "experiments"); log = Logger(os.path.join(out, "logs", "phase5.log"))
    log(TEST_RULE); p1 = find_phase1(); restore("05_adapt", exp, log)
    cross = find_exp("04_cross")[0]
    cnn, trf, t = pick_models(cross)
    log(f"selected by source OOF AUC: CNN={cnn}, transformer={trf}\n" + md_table(t))
    save_json(dict(cnn=cnn, transformer=trf, table=t.to_dict("records")), os.path.join(exp, "05_adapt_selection.json"))
    jobs = E.da_jobs([cnn, trf], os.path.join(cross, "04_cross"), folds=[0] if smoke else range(5), smoke=smoke)
    if smoke:
        jobs = [j for j in jobs if j["scheme"] == "XD-L"]
    E.launch(jobs, p1, exp, hours=hours, log=log)
    return status_table(exp, "05_adapt")


def p5_test(out="/kaggle/working/results"):
    from .evaluate import load_runs, eval_cross, eval_within
    from .stats import delong_test, holm
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    da = collect("05_adapt")
    xd = collect("04_cross")
    wd = collect("03_within")
    for r, c, p in da:
        p["tag"] = "_" + c.get("method", c.get("tag", ""))
        if c.get("method", "").startswith("FT"):          # FT is tested on the target's Set 1 folds
            p["scheme"] = {"XD-L": "WD-L", "XD-D": "WD-D", "XD-A": "WD-A"}[c["scheme"]]
    uda = [x for x in da if not x[1].get("method", "").startswith("FT")]
    ft = [x for x in da if x[1].get("method", "").startswith("FT")]
    t_uda, k_uda = eval_cross(uda)
    t_xd, k_xd = eval_cross(xd)
    rows = []
    t_ft, k_ft = eval_within(ft) if ft else (pd.DataFrame(), {})
    t_wd, k_wd = eval_within(wd) if wd else (pd.DataFrame(), {})
    if len(t_ft):
        t_ft["target"] = t_ft.dataset
    allt = pd.concat([t_uda.assign(kind="UDA"), t_ft.assign(kind="FT")], ignore_index=True)
    for _, r in allt.iterrows():
        base_model = r.model.rsplit("_", 1)[0]
        tgt = r.target
        scheme = [s for s, c in XD_SETS.items() if c["target"] == tgt][0]
        kd = (k_uda if r.kind == "UDA" else k_ft)
        key = [k for k in kd if k[1] == r.model and (k[0] == scheme or WD_SETS.get(k[0]) == tgt)][0]
        a = kd[key].set_index("image_id")
        pa_col = "p" if "p" in a else "prob_tta"
        out_r = dict(target=tgt, model=r.model, kind=r.kind)
        out_r.update({k: r.get(k) for k in r.index if k not in ("scheme", "dataset", "target", "model", "kind")})
        for ref_name, kref, refkey in [("start", k_xd, (scheme, base_model)),
                                       ("set1", k_wd, ({"LAG": "WD-L", "DRISHTI": "WD-D", "ACRIMA": "WD-A"}[tgt], base_model))]:
            if refkey in kref:
                b = kref[refkey].set_index("image_id"); pb = "p" if "p" in b else "prob_tta"
                com = a.index.intersection(b.index)
                d, pv = delong_test(a.loc[com, "label"].values, a.loc[com, pa_col].values, b.loc[com, pb].values)
                out_r[f"auc_minus_{ref_name}"] = d; out_r[f"p_vs_{ref_name}"] = pv
        rows.append(out_r)
    t4 = pd.DataFrame(rows)
    for c in ["p_vs_start", "p_vs_set1"]:
        if c in t4:
            t4[c.replace("p_", "p_holm_")] = holm(t4[c].fillna(1).values)
    t4.to_csv(os.path.join(out, "tables", "T4_adaptation.csv"), index=False)
    from .evaluate import record_everything
    record_everything(uda, k_uda, t_uda, out, "da_uda", "p")
    if ft:
        record_everything(ft, k_ft, t_ft, out, "da_ft", "prob_tta")
    with open(os.path.join(out, "tables", "T4_adaptation.md"), "w") as f:
        f.write("# T4 Domain adaptation\n\n" + TEST_RULE + "\nFT rows: 5-fold cross-fitting on the target (each photo "
                "tested by a model that never saw its label).\n\n" + md_table(t4.reindex(columns=["target", "model", "kind", "auc", "auc_ci_low", "auc_ci_high", "accuracy", "balanced_accuracy",
                                              "sensitivity", "specificity", "macro_f1", "mcc", "auc_minus_start", "p_holm_vs_start",
                                              "auc_minus_set1", "p_holm_vs_set1"]).sort_values(["target", "model"])))
    return t4


# ---------------------------------------------------------------- Phase 5: best model -> Optuna -> retrain
def pick_best(require_complete=True):
    """Best trainable model by mean SOURCE out-of-fold AUC over the 3 cross-dataset settings
    (default settings). The held-out target dataset is never looked at."""
    from .metrics import all_metrics
    runs = collect("04_cross")
    p = pd.concat([x for _, _, x in runs]); p = p[(p.set == "val") & (p.tag == "")]
    rows = []
    for (s, m), g in p.groupby(["scheme", "model"]):
        rows.append(dict(scheme=s, model=m, n_folds=int(g.fold.nunique()),
                         source_oof_auc=all_metrics(g.label, g.prob_tta, 0.5, ci=False)["auc"]))
    t = pd.DataFrame(rows)
    full = t.groupby("model").n_folds.sum() == 5 * len(XD_SETS)
    m = t.groupby("model").source_oof_auc.mean().rename("mean_source_oof_auc").reset_index()
    m["complete"] = m.model.map(full)
    m = m.sort_values("mean_source_oof_auc", ascending=False)
    ok = m[m.complete] if require_complete else m
    assert len(ok), "no model has all 15 Set 2 runs; finish notebook 04 first"
    return ok.model.iloc[0], m, t


def p5_optuna_best(out="/kaggle/working", smoke=False, hours=11.0, n_trials=20, tune_hours=7.0):
    exp = os.path.join(out, "experiments"); log = Logger(os.path.join(out, "logs", "phase5.log"))
    log(TEST_RULE)
    log("Pick the best model by SOURCE out-of-fold AUC (default settings), Optuna on the two SOURCE datasets of "
        "each cross-dataset setting for that model only, then retrain it (tag _optuna).")
    p1 = find_phase1()
    best, table, per = pick_best(require_complete=not smoke)
    log(f"best model: {best}\n" + md_table(table) + "\n" + md_table(per))
    os.makedirs(exp, exist_ok=True)
    save_json(dict(best=best, table=table.to_dict("records"), per_setting=per.to_dict("records")),
              os.path.join(exp, "05_best_model_selection.json"))
    restore("02_tune", exp, log); restore("04_cross", exp, log, pattern="*_optuna_f[0-9]")
    jobs = E.tune_jobs([best], n_trials=n_trials, smoke=smoke)
    if smoke:
        jobs = [j for j in jobs if j["scheme"] == "XD-L"]
    E.launch(jobs, p1, exp, hours=min(tune_hours, hours), log=log)
    st = status_table(exp, "02_tune"); log("\n" + md_table(st))
    jobs = E.xd_jobs([best], folds=[0] if smoke else range(5), tag="_optuna", best_from=os.path.join(exp, "02_tune"),
                     smoke=smoke)
    if smoke:
        jobs = [j for j in jobs if j["scheme"] == "XD-L"]
    E.launch(jobs, p1, exp, hours=max(hours - min(tune_hours, hours), 0.5), log=log)
    write_runs_log(exp, "02_tune")
    return best, st


def p5_test_final(out="/kaggle/working/results"):
    """Final results: Set 1 (T1), Set 2 with the tuned best model as an extra row (T2), gap (T3),
    all metrics, curves, with and without TTA."""
    from .stats import delong_test
    t1 = p3_test(out)
    t2, t3 = p4_test(out)
    sel = sorted(glob.glob("/kaggle/input/**/05_best_model_selection.json", recursive=True)) + \
        sorted(glob.glob("/kaggle/working/**/05_best_model_selection.json", recursive=True))
    best = json.load(open(sel[0]))["best"] if sel else None
    rows = []
    if best is not None:
        for tgt, g in t2.groupby("target"):
            d = g[g.model == best]; o = g[g.model == best + "_optuna"]
            if len(d) and len(o):
                rows.append(dict(target=tgt, model=best, auc_default=float(d.auc.iloc[0]), auc_optuna=float(o.auc.iloc[0]),
                                 macro_f1_default=float(d.macro_f1.iloc[0]), macro_f1_optuna=float(o.macro_f1.iloc[0]),
                                 accuracy_default=float(d.accuracy.iloc[0]), accuracy_optuna=float(o.accuracy.iloc[0])))
    opt = pd.DataFrame(rows)
    opt.to_csv(os.path.join(out, "tables", "T4_best_default_vs_optuna.csv"), index=False)
    cols = ["model", "auc", "auc_ci_low", "auc_ci_high", "accuracy", "balanced_accuracy", "sensitivity", "specificity",
            "precision", "npv", "f1", "macro_f1", "mcc", "kappa"]
    with open(os.path.join(out, "FINAL_RESULTS.md"), "w") as f:
        f.write("# Final results\n\n" + TEST_RULE + "\n\n")
        f.write(f"Best model (chosen by mean SOURCE out-of-fold AUC, default settings): **{best}**\n\n")
        f.write("## T1 Set 1 within-dataset (TTA)\n\n")
        for ds, g in t1.groupby("dataset"):
            f.write(f"### {ds}\n\n" + md_table(g.reindex(columns=cols).sort_values("auc", ascending=False)) + "\n")
        f.write("## T2 Set 2 cross-dataset (TTA; target never used)\n\n")
        for tg, g in t2.groupby("target"):
            f.write(f"### target {tg}\n\n" + md_table(g.reindex(columns=cols).sort_values("auc", ascending=False)) + "\n")
        f.write("## T3 Generalisation gap\n\n" + (md_table(t3) if len(t3) else "n/a\n"))
        f.write("\n## T4 Best model: default vs Optuna settings\n\n" + (md_table(opt) if len(opt) else "n/a\n"))
        f.write("\nAll metrics: tables/*_all_metrics.csv; per fold: tables/*_per_fold_metrics.csv; "
                "curves: curves/*.csv and figures/; without TTA: *_noTTA*.\n")
    return t1, t2, t3, opt


# ---------------------------------------------------------------- Phase 6: explainability of the best model
def _overlay(img, cam):
    import matplotlib.cm as cm
    h = cm.jet(cam)[..., :3]
    return np.clip(0.55 * img / 255.0 + 0.45 * h, 0, 1)


def p6_xai_best(out="/kaggle/working/results", smoke=False, n_tp=4, n_tn=4, n_fp=2, n_fn=2, n_deletion=100):
    """Grad-CAM of the best model (tuned, 5-fold ensemble) on each held-out TARGET dataset of Set 2.
    Shows true/false positives/negatives with their test probabilities, compares the heat maps with the
    doctors' attention maps on LAG, and runs a deletion (faithfulness) test. Explains only; nothing is tuned."""
    import torch, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .train import Phase1, norm, center
    from .models import gradcam_layer, IMG
    from .evaluate import eval_cross, save_fig, record_everything
    from . import xai as X
    from .stats import wilcoxon_test
    log = Logger(os.path.join(out, "logs", "phase6_xai.log")); log(TEST_RULE)
    for d in ("tables", "figures"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = find_phase1(); p1 = Phase1(root)
    sel = sorted(glob.glob("/kaggle/input/**/05_best_model_selection.json", recursive=True)) + \
        sorted(glob.glob("/kaggle/working/**/05_best_model_selection.json", recursive=True))
    assert sel, "Add Input: the output of notebook 'glaucoma-v3 04 train optuna best XD'"
    best = json.load(open(sel[0]))["best"]
    runs = [r for r in collect("04_cross") if r[1]["model"] == best]
    tag = "_optuna" if any((r[1].get("tag") or "") == "_optuna" for r in runs) else ""
    runs = [r for r in runs if (r[1].get("tag") or "") == tag]
    log(f"best model: {best}{tag}; runs: {len(runs)}")
    t, keep = eval_cross(runs, "prob_tta")
    record_everything([], keep, t, out, "xai_best_test", "p")
    from .evaluate import roc_pr_cal, confusion_grid
    roc_pr_cal(keep, {XD_SETS[s]["target"]: [(m, df)] for (s, m), df in keep.items()}, f"{best}{tag}",
               os.path.join(out, "figures", "xai_best_roc_pr_cal"), pcol="p")
    confusion_grid(t, os.path.join(out, "figures", "xai_best_confusion"), "target")

    att = np.load(os.path.join(root, "processed", "LAG_attention.npy"))
    lag = p1.man[p1.man.dataset == "LAG"]
    att_of = {i: att[int(a)] for i, a, h in zip(lag.image_id, lag.array_index, lag.has_attention) if h}
    rng = np.random.default_rng(42)
    agree_rows, del_rows, md = [], [], []

    def batch(ids):
        return center(norm(torch.from_numpy(np.stack([p1.image(i) for i in ids])).permute(0, 3, 1, 2), dev))

    for scheme, cfg in XD_SETS.items():
        key = (scheme, best + tag)
        if key not in keep:
            continue
        te, tgt = keep[key].copy(), cfg["target"]
        thr = float(te.thr.iloc[0]); te["pred"] = (te.p >= thr).astype(int)
        dirs = sorted(r[0]["_dir"] for r in runs if r[1]["scheme"] == scheme)
        from .phases2 import _load_model
        models = [_load_model(d, best, dev) for d in dirs]
        cams = [X.GradCAM(m, gradcam_layer(m, best)) for m in models]

        def heat(ids):
            out_ = []
            for s in range(0, len(ids), 16):
                x = batch(ids[s:s + 16])
                H = np.mean([c(x) for c in cams], 0)
                H = (H - H.min((1, 2), keepdims=True)) / (H.max((1, 2), keepdims=True) - H.min((1, 2), keepdims=True) + 1e-8)
                out_.append(H)
            return np.concatenate(out_) if out_ else np.zeros((0, IMG, IMG))

        groups = [("TP", te[(te.label == 1) & (te.pred == 1)].sort_values("p", ascending=False).head(n_tp)),
                  ("TN", te[(te.label == 0) & (te.pred == 0)].sort_values("p").head(n_tn)),
                  ("FP", te[(te.label == 0) & (te.pred == 1)].sort_values("p", ascending=False).head(n_fp)),
                  ("FN", te[(te.label == 1) & (te.pred == 0)].sort_values("p").head(n_fn))]
        ex = pd.concat([g.assign(kind=k) for k, g in groups if len(g)], ignore_index=True)
        if len(ex):
            H = heat(list(ex.image_id))
            show_doc = tgt == "LAG"
            ncol = 3 if show_doc else 2
            fig, axes = plt.subplots(len(ex), ncol, figsize=(3.0 * ncol, 3.0 * len(ex)), squeeze=False)
            for i, r in ex.iterrows():
                img = center(torch.from_numpy(p1.image(r.image_id)).permute(2, 0, 1)).permute(1, 2, 0).numpy()
                axes[i, 0].imshow(img); axes[i, 1].imshow(_overlay(img.astype(float), H[i]))
                axes[i, 0].set_title(f"{r.kind}  {r.image_id}\ntrue={'glaucoma' if r.label else 'normal'}  p={r.p:.2f} (thr {thr:.2f})", fontsize=8)
                axes[i, 1].set_title("Grad-CAM (5-fold ensemble)", fontsize=8)
                if show_doc:
                    axes[i, 2].imshow(_overlay(img.astype(float), X.doctor_224(att_of[r.image_id])) if r.image_id in att_of else img)
                    axes[i, 2].set_title("doctors' attention map" if r.image_id in att_of else "no doctors' map", fontsize=8)
                for a in axes[i]:
                    a.axis("off")
            fig.suptitle(f"{best}{tag} - held-out target {tgt} (never used for training, tuning or threshold)", fontsize=10)
            save_fig(fig, os.path.join(out, "figures", f"xai_best_examples_{tgt}"))
            ex.drop(columns=[c for c in ex.columns if c not in ("image_id", "label", "p", "pred", "kind")]).assign(target=tgt).to_csv(
                os.path.join(out, "tables", f"xai_best_examples_{tgt}.csv"), index=False)
        if tgt == "LAG":                                              # agreement with the doctors' maps
            ids = [i for i in te.image_id if i in att_of]
            if smoke:
                ids = ids[:24]
            blob = X.centre_blob()
            Hs = heat(ids)
            for iid, h in zip(ids, Hs):
                d = X.doctor_224(att_of[iid]); lab = int(te.set_index("image_id").loc[iid, "label"])
                r1 = X.compare(h, d); r1.update(image_id=iid, label=lab, method=f"Grad-CAM {best}{tag}")
                r2 = X.compare(blob, d); r2.update(image_id=iid, label=lab, method="baseline: centre blob")
                agree_rows += [r1, r2]
        n = min(n_deletion if not smoke else 8, len(te))              # deletion test (fold-0 model)
        ids = list(te.sample(n, random_state=42).image_id)
        for s in range(0, len(ids), 16):
            b = ids[s:s + 16]; x = batch(b); h = cams[0](x)
            d = X.deletion_curve(models[0], x, h, rng=rng)
            for iid, a1, a2 in zip(b, d["heat"], d["random"]):
                del_rows.append(dict(target=tgt, image_id=iid, drop_heat=a1, drop_random=a2))
        for c in cams:
            c.close()
        del models; torch.cuda.empty_cache()
        log(f"done target {tgt}")

    ag = pd.DataFrame(agree_rows); dl = pd.DataFrame(del_rows)
    ag.to_csv(os.path.join(out, "tables", "xai_best_doctor_agreement_per_photo.csv"), index=False)
    dl.to_csv(os.path.join(out, "tables", "xai_best_deletion_per_photo.csv"), index=False)
    ags = ag.groupby("method")[["cc", "kl", "sector", "disc_share"]].agg(["mean", "std"]) if len(ag) else pd.DataFrame()
    if len(ags):
        ags.columns = [f"{a}_{b}" for a, b in ags.columns]; ags = ags.reset_index()
        a = ag[ag.method.str.startswith("Grad")].set_index("image_id"); b = ag[ag.method.str.startswith("baseline")].set_index("image_id")
        ags["p_wilcoxon_cc_vs_blob"] = wilcoxon_test(a.cc.values, b.loc[a.index, "cc"].values)[1]
    dls = dl.groupby("target").agg(drop_heat=("drop_heat", "mean"), drop_random=("drop_random", "mean"), n=("image_id", "size")).reset_index() if len(dl) else dl
    if len(dl):
        dls["p_wilcoxon"] = [wilcoxon_test(g.drop_heat, g.drop_random)[1] for _, g in dl.groupby("target")]
    ags.to_csv(os.path.join(out, "tables", "xai_best_doctor_agreement.csv"), index=False)
    dls.to_csv(os.path.join(out, "tables", "xai_best_deletion.csv"), index=False)
    cols = ["target", "auc", "auc_ci_low", "auc_ci_high", "accuracy", "balanced_accuracy", "sensitivity", "specificity",
            "precision", "npv", "f1", "macro_f1", "mcc", "kappa", "threshold", "tn", "fp", "fn", "tp"]
    with open(os.path.join(out, "XAI_RESULTS.md"), "w") as f:
        f.write(f"# Explainable AI: best model {best}{tag}\n\n{TEST_RULE}\n\n"
                "Each held-out target dataset is explained by the 5-fold ensemble trained on the other two datasets.\n\n"
                "## Test results (held-out target)\n\n" + md_table(t.reindex(columns=cols)) +
                "\n## Grad-CAM vs doctors' attention maps (LAG)\n\nCC: correlation (higher = closer to the doctors). "
                "KL: divergence (lower = closer). disc_share: share of heat inside the optic disc.\n\n" +
                (md_table(ags) if len(ags) else "n/a\n") +
                "\n## Deletion test (faithfulness)\n\nMean drop in P(glaucoma) when the most important pixels are removed, "
                "vs removing random pixels. A larger drop for the heat-map order means the map points at what the model uses.\n\n" +
                (md_table(dls) if len(dls) else "n/a\n") +
                "\n## Figures\n\nfigures/xai_best_examples_<target>.png (TP / TN / FP / FN with Grad-CAM; LAG also with the doctors' map), "
                "figures/xai_best_roc_pr_cal_<target>.png, figures/xai_best_confusion.png.\n")
    return t, ags, dls


# ---------------------------------------------------------------- 07 CLIP re-run (QuickGELU fix)
def p7_clip_rerun(out="/kaggle/working"):
    """Re-score all photos with CLIP using the correct QuickGELU activation, then evaluate it on the
    three unseen targets exactly as in Set 2 (threshold from the two SOURCE datasets only)."""
    import torch, warnings, open_clip
    from .train import Phase1
    from .clipzs import run_clip
    from .evaluate import eval_cross, METRIC_COLS
    exp = os.path.join(out, "experiments", "07_clip_quickgelu"); res = os.path.join(out, "results")
    os.makedirs(exp, exist_ok=True); os.makedirs(os.path.join(res, "tables"), exist_ok=True)
    log = Logger(os.path.join(out, "logs", "phase7.log"))
    log(TEST_RULE); log(f"open_clip {open_clip.__version__}: CLIP ViT-B/16 (OpenAI) with force_quick_gelu=True")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f = os.path.join(exp, "clip_predictions.csv")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        new = run_clip(Phase1(find_phase1()), dev, f, log, quick_gelu=True)
    gelu_w = [str(x.message) for x in w if "QuickGELU" in str(x.message)]
    log(f"QuickGELU warnings this run: {len(gelu_w)}")
    tn, _ = eval_cross([], "prob", new); tn["version"] = "fixed (QuickGELU)"
    old_f = sorted(glob.glob("/kaggle/input/**/04_cross_clip/clip_predictions.csv", recursive=True))
    tabs = [tn]
    if old_f:
        to, _ = eval_cross([], "prob", pd.read_csv(old_f[0])); to["version"] = "old (GELU mismatch)"; tabs.insert(0, to)
    t = pd.concat(tabs, ignore_index=True)
    t.to_csv(os.path.join(res, "tables", "T2_clip_quickgelu.csv"), index=False)
    cols = ["version", "target", "auc", "auc_ci_low", "auc_ci_high", "accuracy", "sensitivity", "specificity", "macro_f1",
            "kappa", "source_oof_auc"]
    md = ("# CLIP zero-shot re-run (QuickGELU fix)\n\n" + TEST_RULE + "\n\n" +
          "No training. Threshold chosen on the two source datasets of each setting (source_oof_auc = AUC there).\n\n" +
          md_table(t[[c for c in cols if c in t]].round(3)) + "\n")
    open(os.path.join(res, "CLIP_RERUN.md"), "w").write(md)
    log(md)
    return t


# ---------------------------------------------------------------- 08 Grad-CAM for the best model of each unseen hospital
BEST_PER_TARGET = {"XD-A": "custom_cnn", "XD-D": "deit_small", "XD-L": "swin_tiny"}   # highest TEST AUC per target (reported after testing)


def p8_xai_per_target(out="/kaggle/working/results", best_map=None, n_tp=4, n_tn=4, n_fp=2, n_fn=2, n_eval=100, smoke=False):
    """Grad-CAM for the model with the highest test AUC on each held-out target of Set 2 (default settings,
    5-fold ensemble). Explains only: no training, tuning or threshold change. Writes example grids
    (TP / TN / FP / FN), the share of heat inside the optic disc and a deletion test (drop in P(glaucoma)
    when the highest-heat pixels are removed vs random pixels)."""
    import torch, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .train import Phase1, norm, center
    from .models import gradcam_layer, IMG
    from .evaluate import eval_cross, save_fig
    from .phases2 import _load_model
    from . import xai as X
    from .stats import wilcoxon_test
    best_map = best_map or BEST_PER_TARGET
    log = Logger(os.path.join(out, "logs", "phase8_xai.log")); log(TEST_RULE)
    for d in ("tables", "figures"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p1 = Phase1(find_phase1()); rng = np.random.default_rng(42)
    allruns = collect("04_cross")
    yy, xx = np.mgrid[:IMG, :IMG]; disc = ((yy - IMG / 2) ** 2 + (xx - IMG / 2) ** 2) <= X.DISC_R ** 2

    def batch(ids):
        return center(norm(torch.from_numpy(np.stack([p1.image(i) for i in ids])).permute(0, 3, 1, 2), dev))

    tabs, shares, dels = [], [], []
    for scheme, model in best_map.items():
        tgt = XD_SETS[scheme]["target"]
        runs = [r for r in allruns if r[1]["model"] == model and r[1]["scheme"] == scheme and not (r[1].get("tag") or "")]
        assert runs, f"no runs for {scheme} {model}: attach the output of notebook 03"
        t, keep = eval_cross(runs, "prob_tta"); tabs.append(t)
        te = keep[(scheme, model)].copy(); thr = float(te.thr.iloc[0]); te["pred"] = (te.p >= thr).astype(int)
        models = [_load_model(r[0]["_dir"], model, dev) for r in sorted(runs, key=lambda r: r[0]["_dir"])]
        cams = [X.GradCAM(m, gradcam_layer(m, model)) for m in models]
        log(f"{tgt}: {model} ({len(models)} fold models), test AUC {float(t.auc.iloc[0]):.3f}, thr {thr:.3f}")

        def heat(ids):
            res = []
            for s in range(0, len(ids), 16):
                x = batch(ids[s:s + 16]); res.append(np.mean([c(x) for c in cams], 0))
            return np.concatenate(res) if res else np.zeros((0, IMG, IMG))

        groups = [("TP", te[(te.label == 1) & (te.pred == 1)].sort_values("p", ascending=False).head(n_tp)),
                  ("TN", te[(te.label == 0) & (te.pred == 0)].sort_values("p").head(n_tn)),
                  ("FP", te[(te.label == 0) & (te.pred == 1)].sort_values("p", ascending=False).head(n_fp)),
                  ("FN", te[(te.label == 1) & (te.pred == 0)].sort_values("p").head(n_fn))]
        ex = pd.concat([g.assign(kind=k) for k, g in groups if len(g)], ignore_index=True)
        H = heat(list(ex.image_id))
        fig, axes = plt.subplots(2, len(ex), figsize=(2.4 * len(ex), 5.0), squeeze=False)
        for i, r in ex.iterrows():
            img = center(torch.from_numpy(p1.image(r.image_id)).permute(2, 0, 1)).permute(1, 2, 0).numpy()
            axes[0, i].imshow(img); axes[1, i].imshow(_overlay(img.astype(float), H[i]))
            axes[0, i].set_title(f"{r.kind}  p={r.p:.2f}\ntrue: {'glaucoma' if r.label else 'normal'}", fontsize=9)
            for a in axes[:, i]:
                a.axis("off")
        fig.suptitle(f"{model} - unseen hospital {tgt} (top: photo, bottom: Grad-CAM)", fontsize=11)
        save_fig(fig, os.path.join(out, "figures", f"xai_target_{tgt}_{model}"))
        for i, r in ex.iterrows():                                    # single panels for slides / app
            img = center(torch.from_numpy(p1.image(r.image_id)).permute(2, 0, 1)).permute(1, 2, 0).numpy()
            plt.imsave(os.path.join(out, "figures", f"xai_panel_{tgt}_{i:02d}_{r.kind}_photo.png"), img.astype(np.uint8))
            plt.imsave(os.path.join(out, "figures", f"xai_panel_{tgt}_{i:02d}_{r.kind}_cam.png"), _overlay(img.astype(float), H[i]))
        ex[["image_id", "label", "p", "pred", "kind"]].assign(target=tgt, model=model, thr=thr).to_csv(
            os.path.join(out, "tables", f"xai_target_examples_{tgt}.csv"), index=False)
        ids = list(te.sample(min(n_eval if not smoke else 8, len(te)), random_state=42).image_id)
        Hs = heat(ids)
        for iid, h in zip(ids, Hs):
            shares.append(dict(target=tgt, model=model, image_id=iid, disc_share=float((h * disc).sum() / (h.sum() + 1e-8))))
        for s in range(0, len(ids), 16):
            b = ids[s:s + 16]; x = batch(b); h = cams[0](x)
            d = X.deletion_curve(models[0], x, h, rng=rng)
            for iid, a1, a2 in zip(b, d["heat"], d["random"]):
                dels.append(dict(target=tgt, model=model, image_id=iid, drop_heat=a1, drop_random=a2))
        for c in cams:
            c.close()
        del models; torch.cuda.empty_cache()

    t = pd.concat(tabs, ignore_index=True); sh = pd.DataFrame(shares); dl = pd.DataFrame(dels)
    sm = sh.groupby(["target", "model"]).disc_share.mean().rename("disc_share").reset_index()
    dm = dl.groupby(["target", "model"]).agg(drop_heat=("drop_heat", "mean"), drop_random=("drop_random", "mean"), n=("image_id", "size")).reset_index()
    dm["p_wilcoxon"] = [wilcoxon_test(g.drop_heat, g.drop_random)[1] for _, g in dl.groupby(["target", "model"])]
    summ = sm.merge(dm, on=["target", "model"])
    t.to_csv(os.path.join(out, "tables", "xai_target_test_metrics.csv"), index=False)
    summ.to_csv(os.path.join(out, "tables", "xai_target_summary.csv"), index=False)
    sh.to_csv(os.path.join(out, "tables", "xai_target_disc_share_per_photo.csv"), index=False)
    dl.to_csv(os.path.join(out, "tables", "xai_target_deletion_per_photo.csv"), index=False)
    cols = ["target", "model", "auc", "auc_ci_low", "auc_ci_high", "accuracy", "sensitivity", "specificity", "macro_f1", "threshold", "tn", "fp", "fn", "tp"]
    md = (f"# Grad-CAM: best model of each unseen hospital\n\n{TEST_RULE}\n\nBest model per target = highest test AUC "
          "(chosen after testing, for reporting). Default settings, 5-fold ensemble.\n\n## Test results\n\n" + md_table(t.reindex(columns=cols)) +
          "\n## Heat-map checks (100 random test photos per target)\n\ndisc_share = share of heat inside the optic disc. "
          "drop_heat / drop_random = mean drop in P(glaucoma) when the highest-heat / random pixels are removed.\n\n" + md_table(summ) + "\n")
    open(os.path.join(out, "XAI_PER_TARGET.md"), "w").write(md); log(md)
    return t, summ


# ---------------------------------------------------------------- 09 LIME for the best model of each unseen hospital
def p9_lime_per_target(out="/kaggle/working/results", best_map=None, num_samples=1000, n_segments=60, smoke=False):
    """LIME (Ribeiro et al. 2016) for the same models and the same example photos as notebook 08 (Grad-CAM).
    The photo is cut into superpixels; LIME switches superpixels off at random, asks the 5-fold ensemble
    for P(glaucoma) each time, and fits a simple linear model: each superpixel's weight says how much it
    pushes the decision towards glaucoma (+) or normal (-). Explains only; nothing is trained or tuned."""
    import torch, matplotlib, inspect
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lime import lime_image
    from skimage.segmentation import slic, mark_boundaries
    from .train import Phase1, norm, center
    from .models import IMG
    from .phases2 import _load_model
    from . import xai as X
    best_map = best_map or BEST_PER_TARGET
    log = Logger(os.path.join(out, "logs", "phase9_lime.log")); log(TEST_RULE)
    for d in ("tables", "figures"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p1 = Phase1(find_phase1()); allruns = collect("04_cross")
    yy, xx = np.mgrid[:IMG, :IMG]; disc = ((yy - IMG / 2) ** 2 + (xx - IMG / 2) ** 2) <= X.DISC_R ** 2
    rows = []
    for scheme, model in best_map.items():
        tgt = XD_SETS[scheme]["target"]
        exf = sorted(glob.glob(f"/kaggle/input/**/xai_target_examples_{tgt}.csv", recursive=True))
        assert exf, "Add Input: the output of notebook 'glaucoma-v3 08 test xai per target'"
        ex = pd.read_csv(exf[0])
        if smoke:
            ex = ex.head(2)
        runs = [r for r in allruns if r[1]["model"] == model and r[1]["scheme"] == scheme and not (r[1].get("tag") or "")]
        models = [_load_model(r[0]["_dir"], model, dev) for r in sorted(runs, key=lambda r: r[0]["_dir"])]

        @torch.no_grad()
        def predict(imgs):                                   # imgs: (N, 224, 224, 3) uint8 -> (N, 2) [normal, glaucoma]
            res = []
            for s in range(0, len(imgs), 64):
                x = norm(torch.from_numpy(np.ascontiguousarray(imgs[s:s + 64])).permute(0, 3, 1, 2), dev)
                with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                    p = torch.stack([torch.sigmoid(m(x).float().view(-1)) for m in models]).mean(0)
                res.append(p.float().cpu().numpy())
            p = np.concatenate(res); return np.stack([1 - p, p], 1)

        explainer = lime_image.LimeImageExplainer(random_state=42)
        seg = lambda im: slic(im, n_segments=n_segments, compactness=10, start_label=0)
        for i, r in ex.iterrows():
            img = center(torch.from_numpy(np.array(p1.image(r.image_id))).permute(2, 0, 1)).permute(1, 2, 0).numpy().astype(np.uint8)
            kw = dict(labels=(1,), top_labels=None, hide_color=0, num_samples=num_samples if not smoke else 50,
                      segmentation_fn=seg, random_seed=42, batch_size=100, progress_bar=False)
            ok = inspect.signature(explainer.explain_instance).parameters      # older lime versions lack some options
            e = explainer.explain_instance(img, predict, **{k: v for k, v in kw.items() if k in ok})
            w = dict(e.local_exp[1]); W = np.vectorize(lambda s: w.get(s, 0.0))(e.segments).astype(float)
            m = np.abs(W).max() + 1e-8; Wn = W / m                      # -1 .. +1
            heat = plt.cm.RdBu_r((Wn + 1) / 2)[..., :3]                  # red = towards glaucoma, blue = towards normal
            over = np.clip(0.55 * img / 255.0 + 0.45 * heat, 0, 1)
            over = mark_boundaries(over, e.segments, color=(1, 1, 1), mode="thin")
            kind = r.kind
            plt.imsave(os.path.join(out, "figures", f"lime_panel_{tgt}_{i:02d}_{kind}_lime.png"), over)
            pos = np.clip(W, 0, None)
            rows.append(dict(target=tgt, model=model, idx=i, kind=kind, image_id=r.image_id, p=float(r.p),
                             lime_disc_share=float((pos * disc).sum() / (pos.sum() + 1e-8)),
                             lime_r2=float(e.score), n_segments=int(e.segments.max() + 1)))
        log(f"{tgt}: {model} LIME done for {len(ex)} photos")
        del models; torch.cuda.empty_cache()
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "tables", "lime_per_photo.csv"), index=False)
    s = t.groupby(["target", "model"]).agg(lime_disc_share=("lime_disc_share", "mean"), lime_r2=("lime_r2", "mean"),
                                           n=("image_id", "size")).reset_index()
    s.to_csv(os.path.join(out, "tables", "lime_summary.csv"), index=False)
    md = (f"# LIME: best model of each unseen hospital\n\n{TEST_RULE}\n\nSame photos as the Grad-CAM notebook 08. "
          "lime_disc_share = share of the positive (towards-glaucoma) LIME weight inside the optic disc; "
          "lime_r2 = how well LIME's simple model fits the network locally.\n\n" + md_table(s) + "\n\n" + md_table(t) + "\n")
    open(os.path.join(out, "LIME_PER_TARGET.md"), "w").write(md); log(md)
    return t, s
