"""Data loading, augmentation, training loop (AMP, AdamW, warm-up + cosine, early
stopping on validation AUC, best epoch kept), TTA prediction."""
import os, time, json, math
import cv2, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms.functional as TF
from sklearn.metrics import roc_auc_score

from .models import build_model, IMG
from .losses import FocalLoss, class_weights
from .common import save_json

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------- data
class Phase1:
    """Arrays and tables written by notebook 01."""
    def __init__(self, root, variant="final"):
        self.root = root
        self.man = pd.read_csv(os.path.join(root, "manifest", "manifest.csv"))
        self.splits = pd.read_csv(os.path.join(root, "manifest", "splits.csv"))
        def path(ds):
            p = os.path.join(root, "processed", f"{ds}_{variant}.npy")
            return p if os.path.exists(p) else os.path.join("/kaggle/working/variants", f"{ds}_{variant}.npy")
        self.arr = {ds: np.load(path(ds), mmap_mode="r") for ds in ["ACRIMA", "DRISHTI", "LAG"]}
        self.idx = {r.image_id: (r.dataset, int(r.array_index)) for r in self.man.itertuples()}
        self.lab = dict(zip(self.man.image_id, self.man.label))
        self.grp = dict(zip(self.man.image_id, self.man.eye_group))
        self.dset = dict(zip(self.man.image_id, self.man.dataset))

    def image(self, iid):
        ds, i = self.idx[iid]
        return np.asarray(self.arr[ds][i])

    def scheme(self, name):
        return self.splits[self.splits.scheme == name]


def augment(img, s, rng):
    """img: 256x256x3 uint8. s = augmentation strength in [0, 1]."""
    h = img.shape[0]
    # random resized crop + rotation (one affine warp)
    scale = rng.uniform(1 - 0.25 * s, 1.0)
    side = scale * h * rng.uniform(0.86, 0.9)
    ang = rng.uniform(-20 * s, 20 * s)
    cx = h / 2 + rng.uniform(-0.06, 0.06) * s * h; cy = h / 2 + rng.uniform(-0.06, 0.06) * s * h
    M = cv2.getRotationMatrix2D((cx, cy), ang, IMG / side)
    M[0, 2] += IMG / 2 - cx; M[1, 2] += IMG / 2 - cy
    out = cv2.warpAffine(img, M, (IMG, IMG), flags=cv2.INTER_LINEAR, borderValue=0)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    out = out.astype(np.float32)
    mask = out.sum(2, keepdims=True) > 0
    # colour: brightness / contrast / saturation
    out = out * rng.uniform(1 - 0.25 * s, 1 + 0.25 * s) + rng.uniform(-20, 20) * s
    mean = out.mean()
    out = (out - mean) * rng.uniform(1 - 0.25 * s, 1 + 0.25 * s) + mean
    gray = out.mean(2, keepdims=True)
    out = gray + (out - gray) * rng.uniform(1 - 0.3 * s, 1 + 0.3 * s)
    out = np.clip(out, 0, 255) * mask
    out = out.astype(np.uint8)
    if rng.random() < 0.25 * s:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.2))
    if rng.random() < 0.25 * s:                      # rescale (down-up)
        f = rng.uniform(0.5, 0.9)
        out = cv2.resize(cv2.resize(out, (int(IMG * f), int(IMG * f)), interpolation=cv2.INTER_AREA), (IMG, IMG))
    if rng.random() < 0.25 * s:                      # JPEG
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(40, 90))])
        out = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return np.ascontiguousarray(out)


class ImgSet(Dataset):
    def __init__(self, p1, ids, train=False, aug=0.7, seed=42):
        self.p1, self.ids, self.train, self.aug, self.seed = p1, list(ids), train, aug, seed
        self.y = np.array([p1.lab[i] for i in self.ids], np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        img = self.p1.image(self.ids[k])
        if self.train:
            info = torch.utils.data.get_worker_info()       # info.seed: from the fixed torch seed, new each epoch
            base = info.seed if info else int(torch.initial_seed())
            rng = np.random.default_rng((base + k * 7919) % (2 ** 32))
            img = augment(img, self.aug, rng)
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1), torch.tensor(self.y[k])


def make_loader(p1, ids, train, aug, bs, workers, balanced=False, seed=42):
    ds = ImgSet(p1, ids, train=train, aug=aug, seed=seed)
    sampler = None
    if train and balanced:
        dsn = np.array([p1.dset[i] for i in ids])
        cnt = pd.Series(dsn).value_counts().to_dict()
        w = np.array([1.0 / cnt[d] for d in dsn])          # each source dataset = equal share
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(ids), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
    return DataLoader(ds, batch_size=bs, shuffle=(train and sampler is None), sampler=sampler,
                      num_workers=workers, pin_memory=True, drop_last=train and len(ids) > bs,
                      persistent_workers=workers > 0)


def norm(x, dev):
    x = x.to(dev, non_blocking=True).float() / 255.0
    return (x - MEAN.to(dev)) / STD.to(dev)


def center(x):
    return TF.center_crop(x, [IMG, IMG])


def tta_views(x):
    """x: (B,3,256,256) float on GPU -> list of (B,3,224,224) views."""
    v0 = center(x)
    return [v0, torch.flip(v0, [3]),
            center(TF.rotate(x, 8.0)), center(TF.rotate(x, -8.0)),
            F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False),
            F.interpolate(TF.center_crop(x, [200, 200]), size=(IMG, IMG), mode="bilinear", align_corners=False)]


@torch.no_grad()
def predict(model, p1, ids, dev, bs=64, workers=2, tta=True):
    model.eval()
    dl = make_loader(p1, ids, False, 0, bs, workers)
    plain, aug = [], []
    for x, _ in dl:
        x = norm(x, dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            if tta:
                ps = [torch.sigmoid(model(v)).float() for v in tta_views(x)]
                plain.append(ps[0].view(-1).cpu()); aug.append(torch.stack(ps).mean(0).view(-1).cpu())
            else:
                plain.append(torch.sigmoid(model(center(x))).float().view(-1).cpu())
    p = torch.cat(plain).numpy()
    return p, (torch.cat(aug).numpy() if tta else p)


# ---------------------------------------------------------------- training
def lr_lambda(step, warm, total):
    if step < warm:
        return (step + 1) / max(1, warm)
    t = (step - warm) / max(1, total - warm)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def train_run(cfg, p1, dev, log, report=None):
    """cfg keys: run_id, out_dir, model, params{lr,weight_decay,gamma,dropout,aug},
    epochs, patience, warmup, train_ids, val_ids, predict_sets{name: ids}, balanced,
    batch_size, workers, seed, save_weights, tta.
    report(epoch, val_auc) may raise optuna.TrialPruned."""
    out = cfg.get("out_dir")
    if out:
        os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, "done.json")):
            log(f"skip {cfg['run_id']} (finished run, never overwritten)")
            return json.load(open(os.path.join(out, "done.json")))
    t0 = time.time()
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    P = cfg["params"]
    model = build_model(cfg["model"], dropout=P["dropout"], pretrained=cfg["model"] != "custom_cnn").to(dev)
    ytr = [p1.lab[i] for i in cfg["train_ids"]]
    wp, wn = class_weights(ytr)
    crit = FocalLoss(wp, wn, P["gamma"])
    bs = cfg.get("batch_size", 32)
    dl = make_loader(p1, cfg["train_ids"], True, P["aug"], bs, cfg.get("workers", 2), cfg.get("balanced", False), cfg["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    steps = len(dl); total = steps * cfg["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, steps * cfg["warmup"], total))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    yv = np.array([p1.lab[i] for i in cfg["val_ids"]])
    best, best_ep, bad, hist, best_state = -1.0, -1, 0, [], None
    for ep in range(cfg["epochs"]):
        model.train(); tl, n = 0.0, 0; te = time.time()
        for x, y in dl:
            x = norm(x, dev); y = y.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); n += len(y)
        pv, _ = predict(model, p1, cfg["val_ids"], dev, workers=cfg.get("workers", 2), tta=False)
        auc = roc_auc_score(yv, pv) if len(np.unique(yv)) == 2 else float("nan")
        vloss = float(F.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6), torch.tensor(yv, dtype=torch.float32)))
        hist.append(dict(epoch=ep + 1, lr=opt.param_groups[0]["lr"], train_loss=tl / max(n, 1), val_loss=vloss,
                         val_auc=auc, sec=round(time.time() - te, 1)))
        improved = auc > best + 1e-4
        if improved:
            best, best_ep, bad = auc, ep + 1, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
        if report is not None:
            report(ep, auc)
        if ep % 5 == 0 or improved:
            log(f"  {cfg['run_id']} ep {ep + 1}: loss {tl / max(n, 1):.4f} val_auc {auc:.4f} best {best:.4f}@{best_ep}")
        if bad >= cfg["patience"]:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    res = dict(run_id=cfg["run_id"], model=cfg["model"], best_epoch=best_ep, epochs_run=len(hist),
               max_epochs=cfg["epochs"], stopped_at_max=best_ep >= cfg["epochs"] - 1,
               best_val_auc=best, minutes=round((time.time() - t0) / 60, 2), params=P,
               w_pos=wp, w_neg=wn, n_train=len(cfg["train_ids"]), n_val=len(cfg["val_ids"]))
    preds = []
    sets = dict(cfg.get("predict_sets", {})); sets.setdefault("val", cfg["val_ids"])
    for name, ids in sets.items():
        if not len(ids):
            continue
        p, pt = predict(model, p1, ids, dev, workers=cfg.get("workers", 2), tta=cfg.get("tta", True))
        preds.append(pd.DataFrame(dict(image_id=ids, set=name, label=[p1.lab[i] for i in ids],
                                       dataset=[p1.dset[i] for i in ids], eye_group=[p1.grp[i] for i in ids],
                                       prob=p, prob_tta=pt)))
    pred = pd.concat(preds) if preds else pd.DataFrame()
    if out:
        pred.to_csv(os.path.join(out, "predictions.csv"), index=False)
        pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
        save_json({k: v for k, v in cfg.items() if not k.endswith("_ids") and k != "predict_sets"}
                  | {"n_train": len(cfg["train_ids"]), "n_val": len(cfg["val_ids"])}, os.path.join(out, "config.json"))
        if cfg.get("save_weights", True):
            os.makedirs(os.path.join(out, "weights"), exist_ok=True)
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                       os.path.join(out, "weights", "best.pt"))
        save_json(res, os.path.join(out, "done.json"))
    res["_pred"] = pred
    log(f"done {cfg['run_id']}: best val AUC {best:.4f} at epoch {best_ep}/{cfg['epochs']} ({res['minutes']} min)")
    del model, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res
