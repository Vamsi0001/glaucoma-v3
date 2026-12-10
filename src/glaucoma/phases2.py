"""Phase 6 (explainability), Phase 7 (ablations, final tables), Phase 8 (dashboard)."""
import os, glob, json, base64, io
import numpy as np, pandas as pd

from .common import Logger, save_json, TEST_RULE, XD_SETS, WD_SETS
from . import experiments as E
from .phases import find_phase1, find_exp, restore, status_table, pick_models, collect
from .qc import md_table


def _load_model(run_dir, name, dev):
    import torch
    from .models import build_model
    m = build_model(name, dropout=0.0, pretrained=False)
    sd = torch.load(os.path.join(run_dir, "weights", "best.pt"), map_location="cpu")
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return m.to(dev).eval()


# ---------------------------------------------------------------- Phase 6
def p6_xai(out="/kaggle/working/results", smoke=False, n_deletion=200, n_sanity=64):
    import torch
    from scipy.stats import spearmanr
    from .train import Phase1, norm, center
    from .models import gradcam_layer, IMG
    from . import xai as X
    from .stats import wilcoxon_test, holm
    from .qc import sheet
    log = Logger(os.path.join(out, "logs", "phase6.log")); log(TEST_RULE)
    os.makedirs(os.path.join(out, "tables"), exist_ok=True); os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = find_phase1(); p1 = Phase1(root)
    att = np.load(os.path.join(root, "processed", "LAG_attention.npy"))
    man = p1.man
    lag = man[(man.dataset == "LAG")].reset_index(drop=True)
    att_of = {iid: att[int(ai)] for iid, ai, h in zip(lag.image_id, lag.array_index, lag.has_attention) if h}
    sp = p1.scheme("WD-L")
    wroot = os.path.join(find_exp("03_within")[0], "03_within")
    rng = np.random.default_rng(42)
    ids_all = [i for i in sp.image_id if i in att_of]
    if smoke:
        ids_all = ids_all[:24]
    perm = dict(zip(ids_all, rng.permutation(ids_all)))
    mean_doc = np.mean([X.doctor_224(att_of[i]) for i in ids_all], 0)
    blob = X.centre_blob()
    rows, maps_for_fig = [], {}
    fig_ids = ids_all[:6]

    def add(iid, method, m):
        d = X.doctor_224(att_of[iid])
        r = X.compare(m, d); r.update(image_id=iid, method=method)
        r["cc_other"] = X.compare(m, X.doctor_224(att_of[perm[iid]]))["cc"]
        rows.append(r)
        if iid in fig_ids:
            maps_for_fig[(iid, method)] = m

    for iid in ids_all:                                               # baselines
        add(iid, "baseline: centre blob", blob)
        add(iid, "baseline: mean doctors' map", mean_doc)
        add(iid, "baseline: another photo's map", X.doctor_224(att_of[perm[iid]]))
    del_rows, san_rows = [], []
    for model_name in E.TRAINABLE:
        for fold in range(5):
            rd = os.path.join(wroot, f"WD-L_{model_name}_f{fold}")
            if not os.path.exists(os.path.join(rd, "done.json")):
                continue
            ids = [i for i in sp[sp.fold == fold].image_id if i in set(ids_all)]
            if not ids:
                continue
            model = _load_model(rd, model_name, dev)
            cam = X.GradCAM(model, gradcam_layer(model, model_name))
            for s in range(0, len(ids), 32):
                b = ids[s:s + 32]
                x = center(norm(torch.from_numpy(np.stack([p1.image(i) for i in b])).permute(0, 3, 1, 2), dev))
                H = cam(x)
                for iid, h in zip(b, H):
                    add(iid, f"Grad-CAM {model_name}", h)
                if model_name == "deit_small":
                    R = X.attention_rollout(model, x)
                    for iid, h in zip(b, R):
                        add(iid, "Attention rollout deit_small", h)
                if s == 0 and len(del_rows) < 10 ** 6:
                    k = min(len(b), max(2, n_deletion // 5 if not smoke else 4))
                    d = X.deletion_curve(model, x[:k], H[:k], rng=rng)
                    for iid, a1, a2 in zip(b[:k], d["heat"], d["random"]):
                        del_rows.append(dict(model=model_name, image_id=iid, drop_heat=a1, drop_random=a2))
                    if fold == 0:
                        cam.close()
                        rnd = X.randomize(_load_model(rd, model_name, dev))
                        rc = X.GradCAM(rnd, gradcam_layer(rnd, model_name))
                        Hr = rc(x[:min(len(b), n_sanity)]); rc.close(); del rnd
                        for h0, h1 in zip(H, Hr):
                            san_rows.append(dict(model=model_name, spearman=float(spearmanr(X.small(h0).ravel(), X.small(h1).ravel())[0])))
                        cam = X.GradCAM(model, gradcam_layer(model, model_name))
            cam.close(); del model; torch.cuda.empty_cache()
        log(f"heat maps done: {model_name}")
    try:                                                              # CLIP similarity maps
        from .clipzs import load_clip
        cm, T = load_clip(dev)
        for s in range(0, len(ids_all), 64):
            b = ids_all[s:s + 64]
            x01 = center(torch.from_numpy(np.stack([p1.image(i) for i in b])).permute(0, 3, 1, 2).to(dev).float() / 255)
            for iid, h in zip(b, X.clip_maps(cm, T, x01)):
                add(iid, "CLIP similarity", h)
    except Exception as e:
        log(f"CLIP maps skipped: {e}")
    df = pd.DataFrame(rows); df["specificity"] = df.cc - df.cc_other
    df.to_csv(os.path.join(out, "tables", "T5_xai_per_photo.csv"), index=False)
    t5 = df.groupby("method")[["cc", "kl", "sector", "disc_share", "specificity"]].agg(["mean", "std"])
    t5.columns = [f"{a}_{b}" for a, b in t5.columns]; t5 = t5.reset_index()
    best_base = t5[t5.method.str.startswith("baseline")].sort_values("cc_mean").method.iloc[-1]
    tests = []
    b = df[df.method == best_base].set_index("image_id")
    for m in t5.method:
        if m.startswith("baseline"):
            continue
        a = df[df.method == m].set_index("image_id"); com = a.index.intersection(b.index)
        _, p = wilcoxon_test(a.loc[com, "cc"].values, b.loc[com, "cc"].values)
        _, ps = wilcoxon_test(a.cc.values, a.cc_other.values)
        tests.append(dict(method=m, vs=best_base, p_cc=p, p_specificity=ps))
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_cc_holm"] = holm(tests.p_cc.values); tests["p_specificity_holm"] = holm(tests.p_specificity.values)
    dd = pd.DataFrame(del_rows); sd = pd.DataFrame(san_rows)
    dsum = dd.groupby("model").agg(drop_heat=("drop_heat", "mean"), drop_random=("drop_random", "mean"), n=("image_id", "size")).reset_index() if len(dd) else dd
    if len(dd):
        dsum["p_wilcoxon"] = [wilcoxon_test(g.drop_heat, g.drop_random)[1] for _, g in dd.groupby("model")]
    ssum = sd.groupby("model").spearman.mean().reset_index() if len(sd) else sd
    t5.to_csv(os.path.join(out, "tables", "T5_xai.csv"), index=False)
    tests.to_csv(os.path.join(out, "tables", "T5_xai_tests.csv"), index=False)
    dsum.to_csv(os.path.join(out, "tables", "T5_deletion.csv"), index=False)
    ssum.to_csv(os.path.join(out, "tables", "T5_sanity.csv"), index=False)
    with open(os.path.join(out, "tables", "T5_xai.md"), "w") as f:
        f.write("# T5 Explainability on LAG (vs doctors' attention maps)\n\n" + TEST_RULE +
                "\nEach photo is explained by the Set 1 fold model that never saw it.\n\n" + md_table(t5) +
                f"\n## Wilcoxon vs best baseline ({best_base}) and photo-specificity (Holm)\n\n" + (md_table(tests) if len(tests) else "n/a\n") +
                "\n## Deletion test (mean drop in P(glaucoma); heat-map order vs random order)\n\n" + (md_table(dsum) if len(dsum) else "n/a\n") +
                "\n## Random-weights sanity check (Spearman: trained vs randomised Grad-CAM; low = passes)\n\n" + (md_table(ssum) if len(ssum) else "n/a\n"))
    methods = ["doctors' map"] + sorted({m for (_, m) in maps_for_fig})
    ims, tt = [], []
    for iid in fig_ids:
        img = p1.image(iid)[16:240, 16:240]
        for m in methods:
            h = X.doctor_224(att_of[iid]) if m == "doctors' map" else maps_for_fig.get((iid, m))
            if h is None:
                ims.append(np.zeros_like(img)); tt.append(m[:22]); continue
            import cv2
            heat = cv2.applyColorMap((255 * h).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
            ims.append((0.55 * img + 0.45 * heat).astype(np.uint8)); tt.append(f"{iid}\n{m[:22]}")
    sheet(ims, tt, os.path.join(out, "figures", "gradcam_grid.png"), ncol=len(methods), size=1.8,
          suptitle="LAG: doctors' attention vs model heat maps")
    log("Phase 6 done"); return t5


# ---------------------------------------------------------------- Phase 7
def make_variant_noreinhard(root, dst="/kaggle/working/variants"):
    """Ablation input: illumination + CLAHE, but no Reinhard (from the saved raw crops)."""
    from .preprocessing import illumination_clahe
    os.makedirs(dst, exist_ok=True)
    for ds in ["ACRIMA", "DRISHTI", "LAG"]:
        f = os.path.join(dst, f"{ds}_noreinhard.npy")
        if os.path.exists(f):
            continue
        raw = np.load(os.path.join(root, "processed", f"{ds}_raw.npy"))
        mask = np.unpackbits(np.load(os.path.join(root, "processed", f"{ds}_mask.npy")), axis=-1)[..., :raw.shape[2]].astype(bool)
        np.save(f, np.stack([illumination_clahe(r, m) for r, m in zip(raw, mask)]))


def p7_train(out="/kaggle/working", smoke=False, hours=11.0):
    exp = os.path.join(out, "experiments"); log = Logger(os.path.join(out, "logs", "phase7.log"))
    log(TEST_RULE); p1 = find_phase1(); restore("07_ablation", exp, log)
    cross = find_exp("04_cross")[0]; tune = find_exp("02_tune")
    best_from = os.path.join(tune[0], "02_tune") if tune else None
    cnn, trf, _ = pick_models(cross)
    log(f"ablations on CNN={cnn}, transformer={trf}")
    make_variant_noreinhard(p1)
    folds = [0] if smoke else range(5)
    jobs = (E.xd_jobs([cnn, trf], folds, tag="_bce", best_from=best_from, gamma=0.0, smoke=smoke) +
            E.xd_jobs([cnn, trf], folds, tag="_noopt", best_from=None, smoke=smoke) +
            E.xd_jobs([cnn], folds, tag="_rawprep", best_from=best_from, variant="raw", smoke=smoke) +
            E.xd_jobs([cnn], folds, tag="_noreinhard", best_from=best_from, variant="noreinhard", smoke=smoke))
    if smoke:
        jobs = [j for j in jobs if j["scheme"] == "XD-L"]
    E.launch(jobs, p1, exp, hours=hours, log=log)
    return status_table(exp, "07_ablation")


def p7_test(out="/kaggle/working/results", published_csv=None):
    from .evaluate import load_runs, eval_cross, delong_vs_best
    from .stats import delong_test, holm
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    full = collect("04_cross")
    abl = collect("07_ablation")
    t_full, k_full = eval_cross(full); t_abl, k_abl = eval_cross(abl)
    t_full_nt, k_full_nt = eval_cross(full, "prob")
    rows = []
    for _, r in t_abl.iterrows():
        base, tag = r.model.split("_", 1)[0], ""
        for t in ["_bce", "_noopt", "_rawprep", "_noreinhard"]:
            if r.model.endswith(t):
                base, tag = r.model[: -len(t)], t
        ref = k_full.get((r.scheme, base)); a = k_abl[(r.scheme, r.model)]
        if ref is None:
            continue
        com = a.image_id[a.image_id.isin(ref.image_id)]
        A = a.set_index("image_id").loc[com]; B = ref.set_index("image_id").loc[com]
        d, p = delong_test(A.label.values, A.p.values, B.p.values)
        rows.append(dict(ablation={"_bce": "weighted BCE (gamma=0) vs focal", "_noopt": "without Optuna (defaults)",
                                   "_rawprep": "crop only (no illumination/CLAHE/Reinhard)",
                                   "_noreinhard": "no Reinhard"}[tag], model=base, target=r.target,
                         auc_ablation=r.auc, auc_full=float(t_full[(t_full.scheme == r.scheme) & (t_full.model == base)].auc.iloc[0]),
                         auc_diff=d, p_delong=p))
    for _, r in t_full.iterrows():                       # TTA ablation (free)
        nt = t_full_nt[(t_full_nt.scheme == r.scheme) & (t_full_nt.model == r.model)]
        if len(nt) and r.model != "clip_zeroshot":
            a = k_full[(r.scheme, r.model)]; b = k_full_nt[(r.scheme, r.model)]
            d, p = delong_test(a.label.values, a.p.values, b.set_index("image_id").loc[a.image_id].p.values)
            rows.append(dict(ablation="without TTA", model=r.model, target=r.target, auc_ablation=float(nt.auc.iloc[0]),
                             auc_full=r.auc, auc_diff=-d, p_delong=p))
    t6 = pd.DataFrame(rows)
    if len(t6):
        t6["p_holm"] = holm(t6.p_delong.values)
    t6.to_csv(os.path.join(out, "tables", "T6_ablations.csv"), index=False)
    from .evaluate import record_everything
    record_everything(abl, k_abl, t_abl, out, "ablation", "p")
    with open(os.path.join(out, "tables", "T6_ablations.md"), "w") as f:
        f.write("# T6 Ablations (Set 2; DeLong vs the full method; Holm over all rows)\n\n" + TEST_RULE + "\n\n" +
                (md_table(t6) if len(t6) else "n/a\n"))
    return t6


# ---------------------------------------------------------------- Phase 8
def p8_dashboard(out="/kaggle/working/dashboard", n_show=12, upload_dir=None):
    """Best CNN + best transformer (Set 2 ensembles, source-selected) on unseen target photos
    and on uploaded photos (any folder of fundus images), with Grad-CAM. Writes dashboard.html."""
    import torch, cv2
    from .train import Phase1, norm, center, predict
    from .models import gradcam_layer
    from . import xai as X
    from .metrics import youden_threshold
    from .preprocessing import read_rgb, fov_mask, process_photo, crop_box, acrima_disc
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out, exist_ok=True)
    p1 = Phase1(find_phase1()); cross = os.path.join(find_exp("04_cross")[0], "04_cross")
    cnn, trf, sel = pick_models(os.path.dirname(cross))
    cards = []
    for scheme, cfg in XD_SETS.items():
        tgt = p1.scheme(scheme); tgt = tgt[tgt.fold == -1].image_id.tolist()
        rng = np.random.default_rng(0); show = list(rng.choice(tgt, min(n_show, len(tgt)), replace=False))
        for mname in [cnn, trf]:
            probs, cams = [], []
            for k in range(5):
                rd = os.path.join(cross, f"{scheme}_{mname}_f{k}")
                if not os.path.exists(rd):
                    continue
                m = _load_model(rd, mname, dev)
                x = center(norm(torch.from_numpy(np.stack([p1.image(i) for i in show])).permute(0, 3, 1, 2), dev))
                with torch.no_grad():
                    probs.append(torch.sigmoid(m(x)).view(-1).float().cpu().numpy())
                g = X.GradCAM(m, gradcam_layer(m, mname)); cams.append(g(x)); g.close()
            if not probs:                                   # no finished runs for this setting
                continue
            oof = pd.concat([pd.read_csv(os.path.join(cross, f"{scheme}_{mname}_f{k}", "predictions.csv")) for k in range(5)
                             if os.path.exists(os.path.join(cross, f"{scheme}_{mname}_f{k}"))])
            thr = youden_threshold(oof[oof.set == "val"].label, oof[oof.set == "val"].prob)
            P = np.mean(probs, 0); C = np.mean(cams, 0)
            for iid, p, c in zip(show, P, C):
                img = p1.image(iid)[16:240, 16:240]
                heat = cv2.applyColorMap((255 * c).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
                ov = (0.55 * img + 0.45 * heat).astype(np.uint8)
                cards.append(dict(scheme=scheme, target=cfg["target"], model=mname, image_id=iid, label=int(p1.lab[iid]),
                                  prob=float(p), pred=int(p >= thr), thr=float(thr), img=_b64(img), cam=_b64(ov)))
    pd.DataFrame([{k: v for k, v in c.items() if k not in ("img", "cam")} for c in cards]).to_csv(
        os.path.join(out, "dashboard_predictions.csv"), index=False)
    html = _html(cards, sel)
    open(os.path.join(out, "dashboard.html"), "w").write(html)
    return os.path.join(out, "dashboard.html")


def _b64(img):
    import cv2
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(enc.tobytes()).decode()


def _html(cards, sel):
    items = "".join(
        f'<div class="card {"ok" if c["pred"] == c["label"] else "bad"}" data-t="{c["target"]}" data-m="{c["model"]}">'
        f'<img src="data:image/jpeg;base64,{c["img"]}"><img src="data:image/jpeg;base64,{c["cam"]}">'
        f'<p><b>{c["image_id"]}</b> truth: {"glaucoma" if c["label"] else "normal"}<br>'
        f'P(glaucoma) = {c["prob"]:.2f} (threshold {c["thr"]:.2f}) &rarr; {"glaucoma" if c["pred"] else "normal"}</p></div>'
        for c in cards)
    return ("<!doctype html><meta charset=utf-8><title>Glaucoma v3 dashboard</title><style>"
            "body{font-family:system-ui;margin:16px;background:#fafafa}.grid{display:flex;flex-wrap:wrap;gap:10px}"
            ".card{background:#fff;border:2px solid #ccc;border-radius:8px;padding:6px;width:300px}.card img{width:146px}"
            ".ok{border-color:#2a9d8f}.bad{border-color:#e76f51}p{font-size:12px;margin:4px 0}</style>"
            f"<h1>Glaucoma v3: unseen-dataset predictions with Grad-CAM</h1><p>{TEST_RULE}</p>"
            "<p>Models: Set 2 five-fold ensembles (trained on the two other datasets). Threshold: Youden J on source "
            "out-of-fold predictions. Green = correct, orange = wrong.</p><div class=grid>" + items + "</div>")
