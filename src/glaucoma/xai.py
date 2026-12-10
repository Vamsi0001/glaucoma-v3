"""Explainability on LAG (Phase 6). Heat maps: Grad-CAM (CNNs, Swin-T, DeiT-S),
attention rollout (DeiT-S), CLIP similarity maps. Compared with the doctors' attention
maps: CC, KL, sector score, share inside the disc. Baselines: centre blob, mean doctors'
map, another photo's map. Photo-specificity, deletion (faithfulness) test and a
random-weights sanity check (Adebayo et al. 2018). Each LAG photo is explained by the
Set 1 fold model that never saw it."""
import os, numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr

from .models import build_model, gradcam_layer, IMG
from .train import norm, center

S = 56                      # comparison resolution
DISC_R = 64                 # disc radius in the 224 crop (disc diameter = 128 px by construction)


# ---------------------------------------------------------------- heat maps
class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        self.h1 = layer.register_forward_hook(self._fwd)     # tensor hook for gradients (safe with in-place ops)

    def _fwd(self, m, i, o):
        self.acts = o
        if o.requires_grad:
            o.register_hook(lambda g: setattr(self, "grads", g))

    def close(self):
        self.h1.remove()

    @staticmethod
    def _to_nchw(t):
        if t.dim() == 3:                                     # tokens (B, N, C)
            n = t.shape[1]; h = int(round((n - 1) ** 0.5))
            if h * h == n - 1:
                t = t[:, 1:]
            else:
                h = int(round(n ** 0.5))
            return t.reshape(t.shape[0], h, h, t.shape[-1]).permute(0, 3, 1, 2)
        if t.dim() == 4 and t.shape[1] == t.shape[2] and t.shape[3] > t.shape[1]:   # NHWC (Swin)
            return t.permute(0, 3, 1, 2)
        return t

    def __call__(self, x):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            out = self.model(x).sum()
            out.backward()
        A = self._to_nchw(self.acts.detach().float()); G = self._to_nchw(self.grads.detach().float())
        cam = F.relu((G.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG, IMG), mode="bilinear", align_corners=False)[:, 0]
        return _norm01(cam).cpu().numpy()


def _norm01(t):
    t = t - t.flatten(1).min(1)[0].view(-1, 1, 1)
    return t / (t.flatten(1).max(1)[0].view(-1, 1, 1) + 1e-8)


def attention_rollout(model, x):
    """DeiT-S: average heads, add identity, multiply over layers; CLS row -> patches."""
    net = model.net; mats = []
    hooks = []
    for b in net.blocks:
        b.attn.fused_attn = False
        hooks.append(b.attn.attn_drop.register_forward_hook(lambda m, i, o: mats.append(i[0].detach().float())))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    R = None
    for A in mats:
        A = A.mean(1); A = A + torch.eye(A.shape[-1], device=A.device); A = A / A.sum(-1, keepdim=True)
        R = A if R is None else A @ R
    m = R[:, 0, 1:]; h = int(m.shape[-1] ** 0.5)
    m = m.reshape(-1, 1, h, h)
    m = F.interpolate(m, size=(IMG, IMG), mode="bilinear", align_corners=False)[:, 0]
    return _norm01(m).cpu().numpy()


def clip_maps(clip_model, T, x01):
    """CLIP patch-token similarity to (glaucoma - normal) text direction."""
    from .clipzs import CLIP_MEAN, CLIP_STD
    v = clip_model.visual
    old = getattr(v, "output_tokens", False); v.output_tokens = True
    x = (x01 - CLIP_MEAN.to(x01.device)) / CLIP_STD.to(x01.device)
    with torch.no_grad():
        out = v(x)
    v.output_tokens = old
    tokens = out[1].float()
    if v.proj is not None:
        tokens = tokens @ v.proj.float()
    tokens = tokens / tokens.norm(dim=-1, keepdim=True)
    d = (T[1] - T[0]).float()
    sim = tokens @ d
    h = int(sim.shape[1] ** 0.5)
    m = F.interpolate(sim.reshape(-1, 1, h, h), size=(IMG, IMG), mode="bilinear", align_corners=False)[:, 0]
    return _norm01(F.relu(m - m.flatten(1).mean(1).view(-1, 1, 1))).cpu().numpy()


# ---------------------------------------------------------------- comparison
YY, XX = np.mgrid[:S, :S]
R_ = np.sqrt((YY - S / 2 + 0.5) ** 2 + (XX - S / 2 + 0.5) ** 2)
DISC = R_ <= DISC_R * S / IMG
ANG = (np.degrees(np.arctan2(YY - S / 2 + 0.5, XX - S / 2 + 0.5)) + 360) % 360
SECT = (ANG // 45).astype(int)
FOVC = R_ <= S / 2


def small(m):
    t = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None, None]
    return F.interpolate(t, size=(S, S), mode="area")[0, 0].numpy()


def compare(model_map, doc_map):
    a, b = small(model_map).ravel(), small(doc_map).ravel()
    cc = float(pearsonr(a, b)[0]) if a.std() > 0 and b.std() > 0 else 0.0
    pa = a / (a.sum() + 1e-8) + 1e-8; pb = b / (b.sum() + 1e-8) + 1e-8
    kl = float((pb * np.log(pb / pa)).sum())
    sa = np.array([a[(SECT.ravel() == k) & FOVC.ravel()].sum() for k in range(8)]); sa /= sa.sum() + 1e-8
    sb = np.array([b[(SECT.ravel() == k) & FOVC.ravel()].sum() for k in range(8)]); sb /= sb.sum() + 1e-8
    sector = float(1 - 0.5 * np.abs(sa - sb).sum())
    disc_share = float(a[DISC.ravel()].sum() / (a.sum() + 1e-8))
    return dict(cc=cc, kl=kl, sector=sector, disc_share=disc_share)


def centre_blob(sigma=40):
    yy, xx = np.mgrid[:IMG, :IMG]
    return np.exp(-((yy - IMG / 2) ** 2 + (xx - IMG / 2) ** 2) / (2 * sigma ** 2)).astype(np.float32)


def doctor_224(att256):
    return att256[16:240, 16:240].astype(np.float32) / 255.0


# ---------------------------------------------------------------- faithfulness / sanity
@torch.no_grad()
def deletion_curve(model, x, heat, steps=(0, 0.1, 0.2, 0.3, 0.4, 0.5), rng=None):
    """Remove the top-k % most important pixels (set to black) and record P(glaucoma).
    Returns mean normalised drop (area) for the heat-map order and for a random order."""
    B = x.shape[0]; flat = heat.reshape(B, -1)
    order = np.argsort(-flat, axis=1)
    rnd = np.stack([rng.permutation(flat.shape[1]) for _ in range(B)])
    res = {}
    for name, ordr in [("heat", order), ("random", rnd)]:
        probs = []
        for f in steps:
            k = int(f * flat.shape[1]); m = np.ones_like(flat)
            if k:
                np.put_along_axis(m, ordr[:, :k], 0, axis=1)
            mt = torch.from_numpy(m.reshape(B, 1, IMG, IMG)).to(x.device, x.dtype)
            xb = x * mt + (-(torch.tensor([0.485, 0.456, 0.406], device=x.device) / torch.tensor([0.229, 0.224, 0.225], device=x.device))).view(1, 3, 1, 1) * (1 - mt)
            probs.append(torch.sigmoid(model(xb)).view(-1).float().cpu().numpy())
        P = np.stack(probs, 1)
        res[name] = (P[:, :1] - P).mean(1)          # average drop over steps
    return res


def randomize(model):
    for m in model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    return model
