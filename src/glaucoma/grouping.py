"""Same-eye grouping by vessel-pattern matching, so repeat photos of one eye never
cross train / validation / test. Two stages:
  1. candidates: near-duplicate hash OR high similarity of a coarse vessel descriptor;
  2. verification: ORB keypoints on the vessel map + RANSAC similarity transform.
Grouping uses only images, never labels."""
import cv2, numpy as np, pandas as pd

K_NN = 5
SIM_MIN = 0.55
INLIERS_MIN = 35
INLIER_RATIO_MIN = 0.35
HASH_MAX = 4


def vessel_map(raw_crop, mask):
    g = raw_crop[..., 1]
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    bh = bh.astype(np.float32) * cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
    bh = cv2.GaussianBlur(bh, (3, 3), 0)
    return cv2.normalize(bh, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def dhash(raw_crop):
    g = cv2.resize(cv2.cvtColor(raw_crop, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def descriptor(vmap):
    d = cv2.resize(cv2.GaussianBlur(vmap.astype(np.float32), (0, 0), 2), (32, 32), interpolation=cv2.INTER_AREA).flatten()
    d -= d.mean()
    return d / (np.linalg.norm(d) + 1e-6)


class UF:
    def __init__(self, n): self.p = list(range(n))
    def f(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def u(self, a, b): self.p[self.f(a)] = self.f(b)


def group_dataset(ids, raw_crops, masks, prefix, log=print):
    n = len(ids)
    vm = [vessel_map(c, m) for c, m in zip(raw_crops, masks)]
    D = np.stack([descriptor(v) for v in vm])
    H = np.stack([dhash(c) for c in raw_crops])
    orb = cv2.ORB_create(nfeatures=600)
    kp = [orb.detectAndCompute(v, (m.astype(np.uint8) * 255)) for v, m in zip(vm, masks)]
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    uf = UF(n); pairs = []; seen = set()
    for s in range(0, n, 512):
        S = D[s:s + 512] @ D.T
        for a in range(S.shape[0]):
            i = s + a
            S[a, i] = -1
            cand = np.argsort(-S[a])[:K_NN]
            ham = np.unpackbits(H[i][None] ^ H, axis=1).sum(1); ham[i] = 99
            cand = set(int(c) for c in cand if S[a, c] >= SIM_MIN) | set(int(c) for c in np.where(ham <= HASH_MAX)[0]) \
                | {int(cand[0])}                       # always verify the nearest neighbour
            for j in cand:
                key = (min(i, j), max(i, j))
                if key in seen:
                    continue
                seen.add(key)
                inl, ratio = 0, 0.0
                ki, di = kp[i]; kj, dj = kp[j]
                if di is not None and dj is not None and len(ki) >= 8 and len(kj) >= 8:
                    m = bf.match(di, dj)
                    if len(m) >= 8:
                        p1 = np.float32([ki[x.queryIdx].pt for x in m]); p2 = np.float32([kj[x.trainIdx].pt for x in m])
                        M, inm = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                        if inm is not None:
                            inl = int(inm.sum()); ratio = inl / len(m)
                same = inl >= INLIERS_MIN and ratio >= INLIER_RATIO_MIN    # hash only proposes candidates
                pairs.append((min(i, j), max(i, j), float(S[a, j]), int(ham[j]), inl, round(ratio, 3), bool(same)))
                if same:
                    uf.u(i, j)
    roots = [uf.f(i) for i in range(n)]
    rid = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    groups = [f"{prefix}_g{rid[r]:05d}" for r in roots]
    pdf = pd.DataFrame(pairs, columns=["i", "j", "sim", "hash_dist", "inliers", "inlier_ratio", "same"]).drop_duplicates(["i", "j"])
    pdf["id_i"] = [ids[i] for i in pdf.i]; pdf["id_j"] = [ids[j] for j in pdf.j]
    log(f"{prefix}: {n} photos -> {len(rid)} eye groups; {int(pdf.same.sum())} matched pairs of {len(pdf)} checked")
    return groups, pdf
