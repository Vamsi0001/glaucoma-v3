"""Optic-disc localisation: a small U-Net (ImageNet ResNet-34 encoder, via timm)
trained on DRISHTI-GS expert disc masks. 5-fold CV gives Dice and out-of-fold
masks for DRISHTI itself; a model trained on all DRISHTI photos is applied to LAG."""
import time
import cv2, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import timm
from .preprocessing import read_rgb, read_gray, fov_mask, fov_bbox

SIZE = 512


def to_square(rgb, mask_fov):
    """Crop to the FOV bounding box, pad to a square, return image + transform."""
    x0, y0, x1, y1 = fov_bbox(mask_fov)
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx0, sy0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    return sx0, sy0, side


def warp(arr, sx0, sy0, side, size=SIZE, interp=cv2.INTER_AREA):
    h, w = arr.shape[:2]
    canvas = np.zeros((side, side) + arr.shape[2:], arr.dtype)
    a0, b0 = max(0, sx0), max(0, sy0); a1, b1 = min(w, sx0 + side), min(h, sy0 + side)
    canvas[b0 - sy0:b1 - sy0, a0 - sx0:a1 - sx0] = arr[b0:b1, a0:a1]
    return cv2.resize(canvas, (size, size), interpolation=interp)


class UNet(nn.Module):
    def __init__(self, encoder="resnet34", pretrained=True):
        super().__init__()
        self.enc = timm.create_model(encoder, features_only=True, pretrained=pretrained)
        ch = self.enc.feature_info.channels()          # e.g. [64, 64, 128, 256, 512]
        dec = [256, 128, 64, 32]
        self.ups = nn.ModuleList()
        c_in = ch[-1]
        for i, c_out in enumerate(dec):
            skip = ch[-2 - i] if (len(ch) - 2 - i) >= 0 else 0
            self.ups.append(nn.Sequential(
                nn.Conv2d(c_in + skip, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)))
            c_in = c_out
        self.head = nn.Conv2d(c_in, 1, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        feats = self.enc(x)
        y = feats[-1]
        for i, up in enumerate(self.ups):
            j = len(feats) - 2 - i
            if j >= 0:
                y = F.interpolate(y, size=feats[j].shape[-2:], mode="bilinear", align_corners=False)
                y = torch.cat([y, feats[j]], 1)
            else:
                y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
            y = up(y)
        return F.interpolate(self.head(y), size=(H, W), mode="bilinear", align_corners=False)


MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(img):
    return torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))


def augment(img, msk, rng):
    if rng.random() < 0.5:
        img, msk = img[:, ::-1], msk[:, ::-1]
    if rng.random() < 0.3:
        img, msk = img[::-1], msk[::-1]
    ang = rng.uniform(-15, 15); sc = rng.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), ang, sc)
    M[:, 2] += rng.uniform(-20, 20, 2)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    msk = cv2.warpAffine(np.ascontiguousarray(msk), M, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    img = img.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)
    gam = rng.uniform(0.8, 1.25)
    img = 255 * (np.clip(img, 0, 255) / 255) ** gam
    return np.clip(img, 0, 255).astype(np.uint8), msk


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float(2 * (a & b).sum() / (a.sum() + b.sum() + 1e-6))


def load_drishti(rows):
    """Return list of (img512, mask512, meta) for DRISHTI rows."""
    out = []
    for r in rows.itertuples():
        rgb = read_rgb(r.path); fm = fov_mask(rgb)
        sx0, sy0, side = to_square(rgb, fm)
        gt = read_gray(r.disc_mask_path)
        if gt.shape[:2] != rgb.shape[:2]:
            gt = cv2.resize(gt, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        out.append((warp(rgb, sx0, sy0, side), (warp(gt, sx0, sy0, side, interp=cv2.INTER_NEAREST) > 127).astype(np.uint8),
                    dict(image_id=r.image_id, sx0=sx0, sy0=sy0, side=side, shape=rgb.shape[:2])))
    return out


def train_unet(data, epochs, device, log, bs=8, lr=3e-4, seed=42):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * int(np.ceil(len(data) / bs))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for ep in range(epochs):
        model.train(); idx = rng.permutation(len(data)); tot = 0
        for b in range(0, len(idx), bs):
            batch = [augment(data[i][0], data[i][1], rng) for i in idx[b:b + bs]]
            x = torch.stack([to_tensor(im) for im, _ in batch]).to(device)
            y = torch.stack([torch.from_numpy(np.ascontiguousarray(m)).float()[None] for _, m in batch]).to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                lo = model(x)
            lo = lo.float()                          # loss in float32 (fp16 sums over ~2M pixels overflow)
            p = torch.sigmoid(lo)
            dice_l = 1 - ((2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()
            loss = F.binary_cross_entropy_with_logits(lo, y) + dice_l
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(batch)
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"  unet epoch {ep + 1}/{epochs} loss {tot / len(data):.4f}")
    return model


@torch.no_grad()
def predict_prob(model, img512, device):
    model.eval()
    x = to_tensor(img512)[None].to(device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        p = torch.sigmoid(model(x)) + torch.sigmoid(model(torch.flip(x, [3]))).flip(3)
    return (p[0, 0] / 2).float().cpu().numpy()


def disc_from_prob(prob, meta, fov_diam_px, img512=None):
    """Largest component above 0.5 -> centre, diameter (in original pixels), confidence."""
    m = (prob > 0.5).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    scale = meta["side"] / SIZE
    res = dict(method="unet", conf=0.0, flag="")
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = stats[k, cv2.CC_STAT_AREA]
        comp = lab == k
        conf = float(prob[comp].mean())
        d = 2 * np.sqrt(area / np.pi) * scale
        cx = meta["sx0"] + cent[k][0] * scale; cy = meta["sy0"] + cent[k][1] * scale
        ratio = d / max(fov_diam_px, 1)
        bw, bh = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
        fill = area / (np.pi / 4 * bw * bh + 1e-6)
        flags = []
        if conf < 0.75: flags.append("low_prob")
        if not (0.06 <= ratio <= 0.32): flags.append(f"size_{ratio:.2f}")
        if fill < 0.6: flags.append("irregular")
        if n > 2 and np.sort(stats[1:, cv2.CC_STAT_AREA])[-2] > 0.3 * area: flags.append("two_blobs")
        res.update(cx=float(cx), cy=float(cy), diam=float(d), conf=conf, ratio=float(ratio), flag=";".join(flags))
        if not any(f.startswith("size") for f in flags):
            return res
    # fallback: brightest blurred spot (image L channel if given), fixed disc ratio
    src = prob if img512 is None else cv2.cvtColor(img512, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) / 255 + prob
    p = cv2.GaussianBlur(src, (0, 0), 8)
    y, x = np.unravel_index(np.argmax(p), p.shape)
    res.update(cx=float(meta["sx0"] + x * scale), cy=float(meta["sy0"] + y * scale),
               diam=float(0.15 * fov_diam_px), method="fallback",
               flag=(res.get("flag", "") + ";fallback").strip(";"))
    return res
