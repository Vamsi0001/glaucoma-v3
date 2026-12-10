"""Eye-grouped, stratified splits (seed 42).
Set 1 (WD-*): 5-fold CV inside each dataset.
Set 2 (XD-*): on the two SOURCE datasets only: one 70/30 tuning split (Optuna) and
5-fold CV (final training). The target dataset is 100 % test."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from .common import SEED, WD_SETS, XD_SETS


def _sgkf(y, groups, n, seed=SEED):
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def make_splits(man):
    """man: manifest with image_id, dataset, label, eye_group, quality (rejects excluded).
    Returns long table: image_id, scheme, fold (0-4 = CV validation fold, -1 = test),
    tune_role (train / val / test / '')."""
    rows = []
    for scheme, ds in WD_SETS.items():
        s = man[man.dataset == ds].reset_index(drop=True)
        for k, (_, va) in enumerate(_sgkf(s.label.values, s.eye_group.values, 5)):
            for i in va:
                rows.append((s.image_id[i], scheme, k, ""))
    for scheme, cfg in XD_SETS.items():
        s = man[man.dataset.isin(cfg["sources"])].reset_index(drop=True)
        strat = (s.dataset + "_" + s.label.astype(str)).values
        fold = np.full(len(s), -9)
        for k, (_, va) in enumerate(_sgkf(strat, s.eye_group.values, 5)):
            fold[va] = k
        tune = np.full(len(s), "train", dtype=object)
        ten = _sgkf(strat, s.eye_group.values, 10, seed=SEED + 1)
        for k in (0, 1, 2):                      # 3 of 10 folds -> ~30 % validation
            tune[ten[k][1]] = "val"
        for i in range(len(s)):
            rows.append((s.image_id[i], scheme, int(fold[i]), tune[i]))
        t = man[man.dataset == cfg["target"]]
        for iid in t.image_id:
            rows.append((iid, scheme, -1, "test"))
    sp = pd.DataFrame(rows, columns=["image_id", "scheme", "fold", "tune_role"])
    check_splits(sp, man)
    return sp


def check_splits(sp, man):
    g = man.set_index("image_id").eye_group
    sp = sp.assign(eye_group=sp.image_id.map(g))
    for scheme, s in sp.groupby("scheme"):
        cv = s[s.fold >= 0]
        assert cv.groupby("eye_group").fold.nunique().max() == 1, f"{scheme}: eye group crosses CV folds"
        if scheme.startswith("XD"):
            tr = s[s.tune_role.isin(["train", "val"])]
            assert tr.groupby("eye_group").tune_role.nunique().max() == 1, f"{scheme}: eye group crosses tune split"
            test_ds = set(man.set_index("image_id").loc[s[s.fold == -1].image_id].dataset)
            src_ds = set(man.set_index("image_id").loc[cv.image_id].dataset)
            assert not (test_ds & src_ds), f"{scheme}: target dataset leaks into sources"
    return True
