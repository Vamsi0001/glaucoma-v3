"""Quality-check sheets and shortcut baselines (logistic regression AUC)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score


def sheet(images, titles, path, ncol=8, size=1.6, suptitle=None, cmap=None):
    n = len(images)
    if n == 0:
        return
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * size, nrow * size * 1.12))
    axes = np.atleast_1d(axes).flatten()
    for ax in axes:
        ax.axis("off")
    for ax, im, t in zip(axes, images, titles):
        ax.imshow(im, cmap=cmap); ax.set_title(t, fontsize=6)
    if suptitle:
        fig.suptitle(suptitle, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)


def shortcut_auc(X, y, groups, seed=42):
    """5-fold eye-grouped CV AUC of a logistic regression on hand-made features."""
    X = np.nan_to_num(np.asarray(X, float))
    y = np.asarray(y)
    if len(np.unique(y)) < 2 or len(y) < 20:
        return np.nan
    n = min(5, int(np.bincount(y).min()))
    if n < 2:
        return np.nan
    oof = np.zeros(len(y))
    for tr, va in StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        m.fit(X[tr], y[tr]); oof[va] = m.predict_proba(X[va])[:, 1]
    return float(roc_auc_score(y, oof))


def md_table(df, floatfmt=3):
    cols = list(df.columns)
    out = "| " + " | ".join(map(str, cols)) + " |\n|" + "---|" * len(cols) + "\n"
    for r in df.itertuples(index=False):
        out += "| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |\n"
    return out
