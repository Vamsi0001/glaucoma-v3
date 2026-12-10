"""Domain adaptation (Phase 5).
Without target labels (start = Set 2 fold model; 10 epochs; last epoch kept):
  SRC   - same extra epochs on the source, no alignment (control)
  CORAL - Deep CORAL loss between source and (unlabelled) target features
  MMD   - multi-kernel Gaussian MMD between source and target features
With target labels (5-fold cross-fitting on the target, fold k is never seen):
  FT25 / FT100 - fine-tune on 25 % / 100 % of the target's training folds,
  early stopping on a target validation split; epoch 0 (no fine-tuning) allowed."""
import os, json, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

from .models import build_model
from .losses import FocalLoss, class_weights
from .train import make_loader, norm, predict
from .common import SEED, XD_SETS, save_json
from .experiments import xd_split, wd_split

DA_EPOCHS, DA_STEPS, FT_EPOCHS, FT_PATIENCE = 10, 60, 15, 5


def coral(fs, ft):
    d = fs.shape[1]
    cs = torch.cov(fs.T.float()); ct = torch.cov(ft.T.float())
    return ((cs - ct) ** 2).sum() / (4 * d * d)


def mk_mmd(fs, ft, mults=(0.25, 0.5, 1.0, 2.0, 4.0)):
    x = torch.cat([fs, ft]).float()
    d2 = torch.cdist(x, x) ** 2
    bw = d2.detach().median().clamp_min(1e-6)
    k = sum(torch.exp(-d2 / (bw * m)) for m in mults) / len(mults)
    n = fs.shape[0]
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def load_start(run_dir, model_name, dev):
    m = build_model(model_name, dropout=0.0, pretrained=False)
    sd = torch.load(os.path.join(run_dir, "weights", "best.pt"), map_location="cpu")
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return m.to(dev)


def _cycle(dl):
    while True:
        for b in dl:
            yield b


def uda_run(method, start_dir, model_name, p1, scheme, fold, params, out, dev, log, smoke=False):
    if os.path.exists(os.path.join(out, "done.json")):
        log(f"skip {out}"); return
    os.makedirs(out, exist_ok=True); t0 = time.time()
    torch.manual_seed(SEED + fold)
    tr, va, te = xd_split(p1, scheme, fold)
    if smoke:
        tr, va, te = tr[:64], va[:32], te[:32]
    model = load_start(start_dir, model_name, dev)
    wp, wn = class_weights([p1.lab[i] for i in tr])
    crit = FocalLoss(wp, wn, params.get("gamma", 2.0))
    dls = _cycle(make_loader(p1, tr, True, params.get("aug", 0.7), 32, 2, balanced=True, seed=SEED + fold))
    dlt = _cycle(make_loader(p1, te, True, params.get("aug", 0.7), 32, 2, seed=SEED + fold + 99))   # target, NO labels used
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"] * 0.1, weight_decay=params.get("weight_decay", 1e-4))
    steps = (2 if smoke else DA_STEPS)
    epochs = 1 if smoke else DA_EPOCHS
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps * epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    hist = []
    for ep in range(epochs):
        model.train(); tl = ta = 0.0
        for _ in range(steps):
            xs, ys = next(dls); xt, _ = next(dlt)
            xs, ys, xt = norm(xs, dev), ys.to(dev), norm(xt, dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                if method == "SRC":
                    loss = crit(model(xs), ys); al = torch.zeros((), device=dev)
                else:
                    f = model.forward_feat(torch.cat([xs, xt]))
                    head = model.fc if hasattr(model, "fc") else model.net.get_classifier()
                    logit = head(f[:len(xs)])
                    fs, ft = f[:len(xs)].float(), f[len(xs):].float()
                    al = coral(fs, ft) if method == "CORAL" else mk_mmd(fs, ft)
                    loss = crit(logit, ys) + 1.0 * al
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item(); ta += float(al)
        hist.append(dict(epoch=ep + 1, loss=tl / steps, align=ta / steps))
    preds = []
    for name, ids in [("val", va), ("test", te)]:
        p, pt = predict(model, p1, ids, dev)
        preds.append(pd.DataFrame(dict(image_id=ids, set=name, label=[p1.lab[i] for i in ids],
                                       dataset=[p1.dset[i] for i in ids], eye_group=[p1.grp[i] for i in ids], prob=p, prob_tta=pt)))
    pd.concat(preds).to_csv(os.path.join(out, "predictions.csv"), index=False)
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    cfg = dict(run_id=os.path.basename(out), model=model_name, scheme=scheme, fold=fold, method=method, tag=method,
               start=start_dir, epochs=epochs, steps_per_epoch=steps, lr=params["lr"] * 0.1)
    save_json(cfg, os.path.join(out, "config.json"))
    save_json(dict(run_id=cfg["run_id"], model=model_name, best_epoch=epochs, epochs_run=epochs, max_epochs=epochs,
                   stopped_at_max=True, best_val_auc=float("nan"), minutes=round((time.time() - t0) / 60, 2)),
              os.path.join(out, "done.json"))
    log(f"done {cfg['run_id']} ({(time.time() - t0) / 60:.1f} min)")


def ft_run(frac, start_dir, model_name, p1, scheme, fold, params, out, dev, log, smoke=False):
    """Fine-tune on the target. Test = target fold fold k of the Set 1 split (WD-<target>)."""
    if os.path.exists(os.path.join(out, "done.json")):
        log(f"skip {out}"); return
    os.makedirs(out, exist_ok=True); t0 = time.time()
    target = XD_SETS[scheme]["target"]
    wd = {"LAG": "WD-L", "DRISHTI": "WD-D", "ACRIMA": "WD-A"}[target]
    tr, va, te = wd_split(p1, wd, fold)
    if frac < 1.0:
        y = np.array([p1.lab[i] for i in tr]); g = np.array([p1.grp[i] for i in tr])
        _, keep = next(StratifiedGroupKFold(4, shuffle=True, random_state=SEED + fold).split(np.zeros(len(y)), y, g))
        tr = [tr[i] for i in keep]
    if smoke:
        tr, va, te = tr[:48], va[:24], te[:24]
    model = load_start(start_dir, model_name, dev)
    wp, wn = class_weights([p1.lab[i] for i in tr])
    crit = FocalLoss(wp, wn, params.get("gamma", 2.0))
    dl = make_loader(p1, tr, True, params.get("aug", 0.7), 32, 2, seed=SEED + fold)
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"] * 0.3, weight_decay=params.get("weight_decay", 1e-4))
    epochs = 1 if smoke else FT_EPOCHS
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, len(dl) * epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    yv = np.array([p1.lab[i] for i in va])

    def val_auc():
        p, _ = predict(model, p1, va, dev, tta=False)
        return roc_auc_score(yv, p) if len(np.unique(yv)) == 2 else 0.5
    best = val_auc(); best_ep, bad = 0, 0                       # epoch 0 = no fine-tuning
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    hist = [dict(epoch=0, val_auc=best)]
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in dl:
            x, y = norm(x, dev), y.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        a = val_auc(); hist.append(dict(epoch=ep, val_auc=a))
        if a > best + 1e-4:
            best, best_ep, bad = a, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= FT_PATIENCE:
                break
    model.load_state_dict(best_state)
    preds = []
    for name, ids in [("val", va), ("test", te)]:
        p, pt = predict(model, p1, ids, dev)
        preds.append(pd.DataFrame(dict(image_id=ids, set=name, label=[p1.lab[i] for i in ids],
                                       dataset=[p1.dset[i] for i in ids], eye_group=[p1.grp[i] for i in ids], prob=p, prob_tta=pt)))
    pd.concat(preds).to_csv(os.path.join(out, "predictions.csv"), index=False)
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    tag = f"FT{int(frac * 100)}"
    save_json(dict(run_id=os.path.basename(out), model=model_name, scheme=scheme, fold=fold, method=tag, tag=tag,
                   n_target_train=len(tr), start=start_dir), os.path.join(out, "config.json"))
    save_json(dict(run_id=os.path.basename(out), model=model_name, best_epoch=best_ep, epochs_run=len(hist) - 1,
                   max_epochs=epochs, stopped_at_max=best_ep >= epochs, best_val_auc=best,
                   minutes=round((time.time() - t0) / 60, 2)), os.path.join(out, "done.json"))
    log(f"done {os.path.basename(out)}: best epoch {best_ep} val AUC {best:.4f}")
