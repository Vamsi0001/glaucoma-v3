"""Preprocessing: quality grading, field-of-view, disc-centred crop, illumination
correction + CLAHE, Reinhard LAB normalisation. Identical for every photo."""
import cv2
import numpy as np

OUT = 256            # output size (px)
CROP_DIAM = 2.0      # crop side = 2.0 x disc diameter -> disc diameter = 128 px
WORK = 512           # working size for quality / disc detection

# Reinhard target (OpenCV 8-bit LAB), fixed a priori (not computed from any dataset,
# so no test data is used to set it).
REINHARD_TARGET = dict(mean=(130.0, 150.0, 155.0), std=(42.0, 9.0, 12.0))


def read_rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def read_gray(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


# ---------------------------------------------------------------- field of view
def fov_mask(rgb):
    """Retina mask: threshold the (smoothed) red/max channel, keep the largest blob."""
    h, w = rgb.shape[:2]
    s = 512.0 / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ch = cv2.GaussianBlur(small.max(axis=2), (5, 5), 0)
    otsu, _ = cv2.threshold(ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(12.0, min(40.0, 0.35 * otsu))
    m = (ch > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == k).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        m = np.zeros_like(m); cv2.drawContours(m, cnts, -1, 1, -1)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def fov_bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        h, w = mask.shape; return 0, 0, w, h
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


# ---------------------------------------------------------------- quality
def quality_features(rgb, mask):
    """Sharpness, exposure and FOV coverage, measured at a fixed working scale."""
    x0, y0, x1, y1 = fov_bbox(mask)
    crop = rgb[y0:y1, x0:x1]; m = mask[y0:y1, x0:x1].astype(np.uint8)
    s = WORK / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    m_in = cv2.erode(m, np.ones((9, 9), np.uint8)).astype(bool)
    if m_in.sum() < 100:
        m_in = m.astype(bool) if m.sum() > 0 else np.ones_like(m, bool)
    g = crop[..., 1].astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    # grey luminance (not the max channel: the red channel often saturates at the disc)
    v = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return dict(
        sharpness=float(np.log1p(lap[m_in].var())),
        brightness=float(v[m_in].mean()),
        dark_frac=float((v[m_in] < 0.04).mean()),
        bright_frac=float((v[m_in] > 0.95).mean()),
        contrast=float(g[m_in].std() / 255.0),
        fov_cover=float(mask.mean()),
    )


def grade_quality(df):
    """good / usable / reject, using robust z-scores within each dataset.
    Thresholds are fixed rules (not tuned on labels)."""
    def rz(x):
        mad = 1.4826 * (x - x.median()).abs().median() + 1e-6
        return (x - x.median()) / mad
    out = []
    for ds, s in df.groupby("dataset"):
        z, bz = rz(s.sharpness), rz(s.brightness)
        g = np.full(len(s), "good", dtype=object)
        usable = (z < -2.0) | (bz.abs() > 2.5) | (s.dark_frac > 0.25) | (s.bright_frac > 0.05)
        reject = (z < -4.0) | (bz.abs() > 4.0) & ((s.brightness < 0.10) | (s.brightness > 0.97)) | \
                 (s.dark_frac > 0.5) | (s.bright_frac > 0.3)
        if ds != "ACRIMA":
            reject = reject | (s.fov_cover < 0.25)
        g[usable.values] = "usable"; g[reject.values] = "reject"
        why = np.array([";".join(n for n, c in [("blur", zz < -4.0), ("exposure", abs(bb) > 4.0),
                                                 ("dark", dk > 0.5), ("bright", br > 0.3)] if c)
                        for zz, bb, dk, br in zip(z, bz, s.dark_frac, s.bright_frac)], dtype=object)
        out.append(s.assign(sharp_z=z.values, bright_z=bz.values, quality=g, reject_reason=np.where(reject.values, why, "")))
    return __import__("pandas").concat(out).loc[df.index]


# ---------------------------------------------------------------- disc on ACRIMA crops
def acrima_disc(rgb):
    """ACRIMA is already a disc crop. Estimate the disc (bright region near the centre)
    so it can be resampled to the same disc scale as the other datasets."""
    h, w = rgb.shape[:2]
    s = 256.0 / max(h, w)
    sm = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    v = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)[..., 0], (0, 0), 3)
    hh, ww = v.shape
    yy, xx = np.mgrid[:hh, :ww]
    centre = ((yy - hh / 2) ** 2 + (xx - ww / 2) ** 2) < (0.45 * min(hh, ww)) ** 2
    thr = np.percentile(v[centre], 80)
    m = ((v >= thr) & centre).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    ok, conf = False, 0.0
    cx, cy, diam = w / 2, h / 2, 0.5 * min(h, w)
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = stats[k, cv2.CC_STAT_AREA]
        d = 2 * np.sqrt(area / np.pi) / s
        if 0.25 * min(h, w) <= d <= 0.9 * min(h, w):
            cx, cy = cent[k][0] / s, cent[k][1] / s
            diam = d; ok = True
            bw, bh = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
            conf = float(area / (np.pi / 4 * bw * bh + 1e-6))  # ellipse fill ratio
    return dict(cx=float(cx), cy=float(cy), diam=float(diam), conf=float(min(conf, 1.0)),
                method="acrima_bright" if ok else "acrima_default")


# ---------------------------------------------------------------- crop
def crop_box(cx, cy, diam):
    side = CROP_DIAM * diam
    return float(cx - side / 2), float(cy - side / 2), float(side)


def crop_square(arr, box, out=OUT, interp=cv2.INTER_AREA):
    """Crop [x0, y0, side] with zero padding, resize to out x out."""
    x0, y0, side = box
    side_i = max(2, int(round(side)))
    x0i, y0i = int(round(x0)), int(round(y0))
    h, w = arr.shape[:2]
    shape = (side_i, side_i) + arr.shape[2:]
    canvas = np.zeros(shape, dtype=arr.dtype)
    sx0, sy0 = max(0, x0i), max(0, y0i)
    sx1, sy1 = min(w, x0i + side_i), min(h, y0i + side_i)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0i:sy1 - y0i, sx0 - x0i:sx1 - x0i] = arr[sy0:sy1, sx0:sx1]
    if side_i < out and interp == cv2.INTER_AREA:
        interp = cv2.INTER_LINEAR
    return cv2.resize(canvas, (out, out), interpolation=interp)


# ---------------------------------------------------------------- colour / illumination
def illumination_clahe(rgb, mask, sigma_frac=0.12, clip=2.0):
    """Gaussian background subtraction (per channel, inside FOV) + CLAHE on LAB L."""
    m = mask.astype(np.float32)
    x = rgb.astype(np.float32)
    sig = sigma_frac * rgb.shape[0]
    out = np.zeros_like(x)
    den = cv2.GaussianBlur(m, (0, 0), sig) + 1e-3
    for c in range(3):
        bg = cv2.GaussianBlur(x[..., c] * m, (0, 0), sig) / den       # masked blur
        mean_c = (x[..., c] * m).sum() / (m.sum() + 1e-6)
        out[..., c] = x[..., c] - bg + mean_c
    out = np.clip(out, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    lab[..., 0] = cl.apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    out[~mask.astype(bool)] = 0
    return out


def reinhard(rgb, mask, target=REINHARD_TARGET):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    mb = mask.astype(bool)
    if mb.sum() < 50:
        return rgb
    for c in range(3):
        v = lab[..., c][mb]
        mu, sd = v.mean(), v.std() + 1e-6
        lab[..., c] = (lab[..., c] - mu) / sd * target["std"][c] + target["mean"][c]
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    out[~mb] = 0
    return out


def process_photo(rgb, mask, box):
    """Steps 4-6 for one photo: crop, illumination + CLAHE, Reinhard. Returns
    (raw_crop, final_crop, crop_mask)."""
    raw_c = crop_square(rgb, box)
    m_c = crop_square(mask.astype(np.uint8), box, interp=cv2.INTER_NEAREST).astype(bool)
    ill = illumination_clahe(raw_c, m_c)
    fin = reinhard(ill, m_c)
    raw_c = raw_c.copy(); raw_c[~m_c] = 0
    return raw_c, fin, m_c


# ---------------------------------------------------------------- shortcut features
def color_features(rgb, mask):
    mb = mask.astype(bool)
    if mb.sum() < 50:
        mb = np.ones(mask.shape, bool)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    f = {}
    for i, n in enumerate("Lab"):
        v = lab[..., i][mb]; f[f"{n}_mean"] = float(v.mean()); f[f"{n}_std"] = float(v.std())
    for i, n in enumerate("RGB"):
        f[f"{n}_mean"] = float(rgb[..., i][mb].mean())
    return f


def texture_features(rgb, mask):
    """Image-quality / texture baseline: sharpness, noise, GLCM-like statistics."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mb = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if mb.sum() < 50:
        mb = np.ones(g.shape, bool)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.0)
    q = (g / 32).astype(np.int32).clip(0, 7)
    dh = (q[:, 1:] != q[:, :-1])[mb[:, 1:]].mean()
    return dict(lap_var=float(np.log1p(lap[mb].var())), grad_mean=float(grad[mb].mean()),
                noise=float(hp[mb].std()), gray_std=float(g[mb].std()), edge_change=float(dh))
