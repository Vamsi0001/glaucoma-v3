"""Phase 1 runner: raw photos -> preprocessed 256 px disc crops, QC, splits, T0."""
import os, time, json
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd

from .common import Logger, seed_everything, save_json, TEST_RULE, DATASETS, gpu_info
from .data import build_manifest
from . import preprocessing as P
from .grouping import group_dataset
from .splits import make_splits
from .qc import sheet, shortcut_auc, md_table


# ------------------------------------------------------------------ workers
def _fov(rgb, dataset):
    """FOV mask for every photo; ACRIMA crops fall back to the full image if the
    mask looks wrong (crop is mostly retina)."""
    fm = P.fov_mask(rgb)
    if dataset == "ACRIMA" and fm.mean() < 0.5:
        fm = np.ones(rgb.shape[:2], bool)
    return fm


def _raw_feats(row):
    rgb = P.read_rgb(row["path"])
    fm = _fov(rgb, row["dataset"])
    q = P.quality_features(rgb, fm)
    f = dict(image_id=row["image_id"], orig_h=rgb.shape[0], orig_w=rgb.shape[1],
             file_kb=os.path.getsize(row["path"]) / 1024.0)
    f.update(q)
    x0, y0, x1, y1 = P.fov_bbox(fm); f["fov_diam"] = float(max(x1 - x0, y1 - y0))
    f.update({"raw_" + k: v for k, v in P.color_features(rgb, fm).items()})
    small = cv2.resize(rgb, (512, int(512 * rgb.shape[0] / rgb.shape[1])), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(fm.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    f.update({"raw_" + k: v for k, v in P.texture_features(small, sm).items()})
    return f


def _acrima_disc(row):
    d = P.acrima_disc(P.read_rgb(row["path"])); d["image_id"] = row["image_id"]; return d


def _lag_input(row):
    from .disc import to_square, warp
    rgb = P.read_rgb(row["path"]); fm = P.fov_mask(rgb)
    sx0, sy0, side = to_square(rgb, fm)
    x0, y0, x1, y1 = P.fov_bbox(fm)
    return row["image_id"], warp(rgb, sx0, sy0, side), dict(sx0=sx0, sy0=sy0, side=side), float(max(x1 - x0, y1 - y0))


def _process(args):
    row, box = args
    rgb = P.read_rgb(row["path"])
    fm = _fov(rgb, row["dataset"])
    raw_c, fin, m_c = P.process_photo(rgb, fm, box)
    att = None
    if row.get("attn_path"):
        a = P.read_gray(row["attn_path"])
        if a is not None:
            a = cv2.resize(a, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            att = P.crop_square(a, box, interp=cv2.INTER_LINEAR)
    f = {"image_id": row["image_id"]}
    f.update({"post_" + k: v for k, v in P.color_features(fin, m_c).items()})
    f.update({"post_" + k: v for k, v in P.texture_features(fin, m_c).items()})
    f["crop_fov_frac"] = float(m_c.mean())
    return raw_c, fin, m_c, att, f


# ------------------------------------------------------------------ main
def run(raw_root, out, smoke=False, workers=4, unet_epochs=60, log=None):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    for d in ["processed", "qc", "tables", "manifest", "samples"]:
        os.makedirs(os.path.join(out, d), exist_ok=True)
    log = log or Logger(os.path.join(out, "log.txt"))
    seed_everything()
    log("Phase 1 data preparation. SMOKE =", smoke, "| GPUs:", gpu_info())
    log(TEST_RULE)
    steps = []   # counts at every step

    # 1. manifest -------------------------------------------------------------
    man = build_manifest(raw_root, log=log, strict=True)
    if smoke:
        man = man.groupby(["dataset", "label"]).sample(n=12, random_state=42).reset_index(drop=True)
        log("SMOKE subset:", len(man), "photos")
    _count(steps, "1 raw photos", man)

    # 2. quality ----------------------------------------------------------------
    rows = man.to_dict("records")
    with Pool(workers) as pool:
        feats = pd.DataFrame(pool.map(_raw_feats, rows, chunksize=8))
    man = man.merge(feats, on="image_id")
    man = P.grade_quality(man)
    for ds, s in man.groupby("dataset"):
        log(f"quality {ds}: " + ", ".join(f"{k}={v}" for k, v in s.quality.value_counts().items()))
        rj = s[s.quality == "reject"]
        if len(rj):
            log(f"  rejected {ds}: " + ", ".join(f"{a} ({b})" for a, b in zip(rj.image_id, rj.reject_reason)))
    _count(steps, "2 quality good+usable", man[man.quality != "reject"])
    log(f"{time.time() - t0:.0f}s quality done")

    # 3. optic disc -------------------------------------------------------------
    disc_rows, dice_rows = [], []
    with Pool(workers) as pool:
        disc_rows += pool.map(_acrima_disc, [r for r in rows if r["dataset"] == "ACRIMA"], chunksize=8)
    import torch
    from .disc import load_drishti, train_unet, predict_prob, disc_from_prob, dice
    from sklearn.model_selection import KFold
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dr = man[man.dataset == "DRISHTI"].reset_index(drop=True)
    data = load_drishti(dr)
    log(f"DRISHTI expert disc mask area (fraction of 512x512 input): mean {np.mean([d[1].mean() for d in data]):.4f}, "
        f"min {np.min([d[1].mean() for d in data]):.4f}")
    fov_d = dict(zip(man.image_id, man.fov_diam))
    ep = 3 if smoke else unet_epochs
    nf = 2 if smoke else 5
    for k, (tr, va) in enumerate(KFold(nf, shuffle=True, random_state=42).split(data)):
        log(f"U-Net fold {k}: train {len(tr)} val {len(va)}")
        mdl = train_unet([data[i] for i in tr], ep, dev, log)
        for i in va:
            img, gt, meta = data[i]
            pr = predict_prob(mdl, img, dev)
            dice_rows.append(dict(image_id=meta["image_id"], fold=k, dice=dice(pr > 0.5, gt)))
            d = disc_from_prob(pr, meta, fov_d[meta["image_id"]], img); d["image_id"] = meta["image_id"]
            disc_rows.append(d)
        del mdl
    dice_df = pd.DataFrame(dice_rows)
    fold_dice = dice_df.groupby("fold").dice.mean()
    log(f"U-Net DRISHTI CV Dice: mean {dice_df.dice.mean():.3f} (fold means {fold_dice.mean():.3f} ± {fold_dice.std():.3f})")
    log("U-Net final model on all DRISHTI photos -> LAG")
    final = train_unet(data, ep, dev, log)
    torch.save(final.state_dict(), os.path.join(out, "processed", "disc_unet.pt"))
    del data
    lag_rows = [r for r in rows if r["dataset"] == "LAG"]
    with Pool(workers) as pool:
        for iid, img, meta, fd in pool.imap(_lag_input, lag_rows, chunksize=8):
            pr = predict_prob(final, img, dev)
            d = disc_from_prob(pr, meta, fd, img); d["image_id"] = iid
            disc_rows.append(d)
    disc = pd.DataFrame(disc_rows)
    man = man.merge(disc[["image_id", "cx", "cy", "diam", "conf", "method", "flag"]], on="image_id", how="left")
    man["flag"] = man.flag.fillna("")
    man["low_conf"] = (man.flag != "") | (man.method != "unet") & (man.dataset != "ACRIMA") | \
                      ((man.dataset == "ACRIMA") & (man.method != "acrima_bright"))
    for ds, s in man.groupby("dataset"):
        log(f"disc {ds}: methods {s.method.value_counts().to_dict()}, low-confidence {int(s.low_conf.sum())}")
    _count(steps, "3 disc located", man[man.quality != "reject"])
    log(f"{time.time() - t0:.0f}s disc done")

    # 4-6. crop + illumination + CLAHE + Reinhard; attention maps ---------------
    man = man.reset_index(drop=True)
    jobs = [(r, P.crop_box(r["cx"], r["cy"], r["diam"])) for r in man.to_dict("records")]
    raw_c = np.zeros((len(man), P.OUT, P.OUT, 3), np.uint8)
    fin_c = np.zeros_like(raw_c); masks = np.zeros((len(man), P.OUT, P.OUT), bool)
    att = {}; post = []
    with Pool(workers) as pool:
        for i, (rc, fc, mc, a, f) in enumerate(pool.imap(_process, jobs, chunksize=8)):
            raw_c[i], fin_c[i], masks[i] = rc, fc, mc; post.append(f)
            if a is not None:
                att[man.image_id[i]] = a
    man = man.merge(pd.DataFrame(post), on="image_id")
    _count(steps, "4-6 cropped + normalised", man[man.quality != "reject"])
    log(f"{time.time() - t0:.0f}s crops done")

    # 7. same-eye grouping (images only, no labels) ---------------------------
    man["eye_group"] = ""
    pair_tabs = []
    for ds in DATASETS:
        idx = np.where(man.dataset == ds)[0]
        g, pdf = group_dataset(man.image_id[idx].tolist(), raw_c[idx], masks[idx], ds[0], log)
        man.loc[idx, "eye_group"] = g
        pdf["dataset"] = ds; pair_tabs.append(pdf)
    pairs = pd.concat(pair_tabs)
    pairs.to_csv(os.path.join(out, "manifest", "eye_pairs.csv"), index=False)
    gl = man.groupby("eye_group").label.nunique()
    mixed = int((gl > 1).sum())
    log(f"eye groups with mixed labels: {mixed}" + ("  <-- CHECK" if mixed else ""))
    log(f"{time.time() - t0:.0f}s grouping done")

    # 8. attention maps -> npy (LAG order) -------------------------------------
    lag_idx = np.where(man.dataset == "LAG")[0]
    att_arr = np.zeros((len(lag_idx), P.OUT, P.OUT), np.uint8)
    has_att = np.zeros(len(lag_idx), bool)
    for k, i in enumerate(lag_idx):
        a = att.get(man.image_id[i])
        if a is not None:
            att_arr[k] = a; has_att[k] = True
    man["has_attention"] = False
    man.loc[lag_idx, "has_attention"] = has_att

    # 9. shortcut baselines ----------------------------------------------------
    sc = shortcut_table(man)
    sc.to_csv(os.path.join(out, "tables", "T0_shortcuts.csv"), index=False)
    log("shortcut baselines (AUC):\n" + md_table(sc))
    worse = sc[(sc.stage == "after") & (sc.auc_change > 0.03)]
    if len(worse):
        log("WARNING: preprocessing made a shortcut stronger:\n" + md_table(worse))

    # 10. splits (rejected photos excluded) -------------------------------------
    keep = man[man.quality != "reject"].reset_index(drop=True)
    splits = make_splits(keep)
    _count(steps, "7 in experiments (after splits)", keep)

    # save -----------------------------------------------------------------------
    man["array_index"] = man.groupby("dataset").cumcount()
    for ds in DATASETS:
        idx = np.where(man.dataset == ds)[0]
        np.save(os.path.join(out, "processed", f"{ds}_final.npy"), fin_c[idx])
        np.save(os.path.join(out, "processed", f"{ds}_raw.npy"), raw_c[idx])
        np.save(os.path.join(out, "processed", f"{ds}_mask.npy"), np.packbits(masks[idx], axis=-1))
        for i in idx[:6]:
            cv2.imwrite(os.path.join(out, "samples", f"{man.image_id[i]}.png"), cv2.cvtColor(fin_c[i], cv2.COLOR_RGB2BGR))
    np.save(os.path.join(out, "processed", "LAG_attention.npy"), att_arr)
    cols_q = ["image_id", "dataset", "label", "quality", "sharpness", "sharp_z", "brightness", "dark_frac",
              "bright_frac", "contrast", "fov_cover", "bright_z", "reject_reason"]
    man[cols_q].to_csv(os.path.join(out, "manifest", "quality.csv"), index=False)
    man.to_csv(os.path.join(out, "manifest", "manifest.csv"), index=False)
    splits.to_csv(os.path.join(out, "manifest", "splits.csv"), index=False)
    dice_df.to_csv(os.path.join(out, "tables", "disc_unet_dice.csv"), index=False)
    man[man.quality == "reject"][cols_q].to_csv(os.path.join(out, "tables", "rejected_photos.csv"), index=False)
    man[man.low_conf][["image_id", "dataset", "label", "method", "conf", "flag"]].to_csv(
        os.path.join(out, "tables", "disc_low_confidence.csv"), index=False)

    # QC sheets ---------------------------------------------------------------
    qc_sheets(man, raw_c, fin_c, att_arr, lag_idx, has_att, pairs, out)

    # T0 ------------------------------------------------------------------------
    t0tab = pd.DataFrame(steps)
    t0tab.to_csv(os.path.join(out, "tables", "T0_data_steps.csv"), index=False)
    t0main = t0_main(keep, man, splits)
    t0main.to_csv(os.path.join(out, "tables", "T0_data.csv"), index=False)
    with open(os.path.join(out, "tables", "T0_data.md"), "w") as f:
        f.write("# T0 Data\n\n" + TEST_RULE + "\n\n## Photos per dataset\n\n" + md_table(t0main) +
                "\n## Counts at every step\n\n" + md_table(t0tab) + "\n## Shortcut baselines (AUC)\n\n" + md_table(sc))
    summary = dict(smoke=smoke, seconds=round(time.time() - t0), gpus=gpu_info(),
                   n_photos=len(man), n_rejected=int((man.quality == "reject").sum()),
                   rejected_by_dataset=man[man.quality == "reject"].dataset.value_counts().to_dict(),
                   quality=man.groupby("dataset").quality.value_counts().unstack(fill_value=0).to_dict("index"),
                   unet_dice_mean=float(dice_df.dice.mean()), unet_dice_fold_sd=float(fold_dice.std()),
                   disc_methods=man.groupby("dataset").method.value_counts().unstack(fill_value=0).to_dict("index"),
                   disc_low_conf=man.groupby("dataset").low_conf.sum().to_dict(),
                   eye_groups=man.groupby("dataset").eye_group.nunique().to_dict(),
                   eye_groups_mixed_labels=mixed,
                   lag_attention=int(has_att.sum()),
                   shortcut=sc.to_dict("records"), test_rule=TEST_RULE)
    save_json(summary, os.path.join(out, "phase1_summary.json"))
    log(f"DONE in {time.time() - t0:.0f}s")
    return summary


def _count(steps, name, df):
    r = {"step": name}
    for ds in DATASETS:
        s = df[df.dataset == ds]
        r[f"{ds}_G"] = int((s.label == 1).sum()); r[f"{ds}_N"] = int((s.label == 0).sum())
    r["total"] = len(df)
    steps.append(r)


def shortcut_table(man):
    tex = ["lap_var", "grad_mean", "noise", "gray_std", "edge_change"]
    col = ["L_mean", "L_std", "a_mean", "a_std", "b_mean", "b_std", "R_mean", "G_mean", "B_mean"]
    size = ["orig_h", "orig_w", "file_kb", "fov_diam", "diam"]
    out = []
    for ds in DATASETS:
        s = man[(man.dataset == ds) & (man.quality != "reject")]
        y, g = s.label.values, s.eye_group.values
        for name, feats in [("quality/texture", tex), ("colour", col)]:
            b = shortcut_auc(s[["raw_" + f for f in feats]].values, y, g)
            a = shortcut_auc(s[["post_" + f for f in feats]].values, y, g)
            out.append(dict(dataset=ds, baseline=name, stage="before", auc=b, auc_change=np.nan))
            out.append(dict(dataset=ds, baseline=name, stage="after", auc=a, auc_change=a - b))
        out.append(dict(dataset=ds, baseline="image size", stage="before", auc=shortcut_auc(s[size].values, y, g), auc_change=np.nan))
    return pd.DataFrame(out)


def t0_main(keep, man, splits):
    rows = []
    for ds in DATASETS:
        s = keep[keep.dataset == ds]; a = man[man.dataset == ds]
        rows.append(dict(dataset=ds, raw=len(a), rejected=int((a.quality == "reject").sum()),
                         used=len(s), glaucoma=int((s.label == 1).sum()), normal=int((s.label == 0).sum()),
                         eye_groups=s.eye_group.nunique(), disc_low_conf=int(s.low_conf.sum()),
                         attention_maps=int(s.has_attention.sum()) if ds == "LAG" else 0))
    return pd.DataFrame(rows)


def qc_sheets(man, raw_c, fin_c, att_arr, lag_idx, has_att, pairs, out):
    rng = np.random.default_rng(0)
    for ds in DATASETS:
        idx = []
        for lab in (1, 0):
            c = np.where((man.dataset == ds) & (man.label == lab))[0]
            idx += list(rng.choice(c, min(8, len(c)), replace=False))
        ims, tt = [], []
        for i in idx:
            ims += [raw_c[i], fin_c[i]]; tt += [f"{man.image_id[i]} {'G' if man.label[i] else 'N'} before", "after"]
        sheet(ims, tt, os.path.join(out, "qc", f"before_after_{ds}.png"), ncol=8, suptitle=f"{ds}: crop before / after normalisation")
    lc = np.where(man.low_conf)[0][:48]
    sheet([raw_c[i] for i in lc], [f"{man.image_id[i]} {man.method[i]} {man.flag[i]}"[:40] for i in lc],
          os.path.join(out, "qc", "disc_low_confidence.png"), suptitle="Low-confidence disc detections (raw crop)")
    rj = np.where(man.quality == "reject")[0][:48]
    sheet([raw_c[i] for i in rj], [f"{man.image_id[i]} z={man.sharp_z[i]:.1f}" for i in rj],
          os.path.join(out, "qc", "quality_rejected.png"), suptitle="Rejected photos")
    pos = {iid: i for i, iid in enumerate(man.image_id)}
    same = pairs["same"].astype(bool) if len(pairs) else pd.Series([], dtype=bool)
    sp = pairs[same].sample(min(16, int(same.sum())), random_state=0) if same.any() else pairs.head(0)
    ims, tt = [], []
    for r in sp.itertuples():
        ims += [raw_c[pos[r.id_i]], raw_c[pos[r.id_j]]]; tt += [f"{r.id_i}", f"{r.id_j} inl={r.inliers}"]
    sheet(ims, tt, os.path.join(out, "qc", "eye_groups_matched_pairs.png"), suptitle="Same-eye matches (check they are the same eye)")
    ims, tt = [], []
    bd = pairs[~pairs["same"].astype(bool)].sort_values("inliers", ascending=False).head(8) if len(pairs) else pairs
    for r in bd.itertuples():
        ims += [raw_c[pos[r.id_i]], raw_c[pos[r.id_j]]]; tt += [f"{r.id_i}", f"{r.id_j} inl={r.inliers} (not matched)"]
    sheet(ims, tt, os.path.join(out, "qc", "eye_groups_near_misses.png"), suptitle="Closest pairs NOT grouped")
    k = np.where(has_att)[0][:16]
    ims, tt = [], []
    for j in k:
        i = lag_idx[j]
        ov = fin_c[i].copy().astype(np.float32)
        heat = cv2.applyColorMap(att_arr[j], cv2.COLORMAP_JET)[..., ::-1]
        ims += [fin_c[i], (0.55 * ov + 0.45 * heat).astype(np.uint8)]; tt += [man.image_id[i], "doctors' map"]
    sheet(ims, tt, os.path.join(out, "qc", "lag_attention_overlay.png"), suptitle="LAG attention maps after the same crop")
