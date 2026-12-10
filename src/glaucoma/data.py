"""Find the raw datasets and build manifest.csv (one row per photo)."""
import os, glob
import pandas as pd
from .common import find_dir

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
EXPECTED = {"ACRIMA": (396, 309), "DRISHTI": (70, 31), "LAG": (1711, 3143)}  # (glaucoma, normal)


def _imgs(d):
    if not os.path.isdir(d):
        return []
    return sorted(p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(IMG_EXT))


def acrima_rows(raw):
    db = find_dir(raw, "Database", must_contain=["glucoma", "Images"])
    assert db, "ACRIMA Database folder not found"
    rows = []
    for sub in ["glucoma", "Images"]:
        for p in _imgs(os.path.join(db, sub)):
            stem = os.path.splitext(os.path.basename(p))[0]
            lab = 1 if "_g_" in os.path.basename(p) else 0
            assert lab == (1 if sub == "glucoma" else 0), f"label/folder mismatch {p}"
            rows.append(dict(image_id=f"A_{stem}", dataset="ACRIMA", label=lab, src_split="none",
                             path=p, attn_path="", disc_mask_path="", cup_mask_path=""))
    return rows


def drishti_rows(raw):
    rows = []
    for split in ["Training", "Test"]:
        base = None
        for d, s, _ in os.walk(raw):
            if os.path.basename(d) == split and "Images" in s and "dristi" in d.lower():
                base = d; break
        assert base, f"DRISHTI {split} not found"
        img_dir = os.path.join(base, "Images")
        gt_dir = os.path.join(base, "GT" if split == "Training" else "Test_GT")
        for cls in sorted(os.listdir(img_dir)):
            lab = 1 if cls.lower().startswith("glaucoma") else 0
            for p in _imgs(os.path.join(img_dir, cls)):
                stem = os.path.splitext(os.path.basename(p))[0]
                sm = os.path.join(gt_dir, stem, "SoftMap")
                files = glob.glob(os.path.join(sm, "*.png"))
                od = [f for f in files if "od" in os.path.basename(f).lower()]
                cup = [f for f in files if "cup" in os.path.basename(f).lower()]
                rows.append(dict(image_id=f"D_{stem}", dataset="DRISHTI", label=lab, src_split=split,
                                 path=p, attn_path="", disc_mask_path=od[0] if od else "",
                                 cup_mask_path=cup[0] if cup else ""))
    return rows


def lag_rows(raw):
    root = None
    for d, s, _ in os.walk(raw):
        if "train" in s and "test" in s and "LAG_extra_maps" not in d and os.path.isdir(
                os.path.join(d, "train", "glaucoma", "image")):
            root = d; break
    assert root, "LAG train/test folder not found"
    extra = {}
    for d, s, f in os.walk(raw):
        if "LAG_extra_maps" in d and d.endswith("attention_map"):
            extra = {os.path.splitext(os.path.basename(p))[0]: p for p in _imgs(d)}
            break
    rows = []
    for split in ["train", "test"]:
        for cls in ["glaucoma", "non_glaucoma"]:
            lab = 1 if cls == "glaucoma" else 0
            for p in _imgs(os.path.join(root, split, cls, "image")):
                stem = os.path.splitext(os.path.basename(p))[0]
                am = os.path.join(root, split, cls, "attention_map", os.path.basename(p))
                if not os.path.exists(am):
                    am = extra.get(stem, "")
                rows.append(dict(image_id=f"L_{stem}", dataset="LAG", label=lab, src_split=split,
                                 path=p, attn_path=am, disc_mask_path="", cup_mask_path=""))
    return rows


def build_manifest(raw, log=print, strict=True):
    df = pd.DataFrame(acrima_rows(raw) + drishti_rows(raw) + lag_rows(raw))
    assert df.image_id.is_unique, "duplicate image ids"
    for ds, (g, n) in EXPECTED.items():
        s = df[df.dataset == ds]
        got = (int((s.label == 1).sum()), int((s.label == 0).sum()))
        log(f"{ds}: glaucoma={got[0]} normal={got[1]} total={len(s)} (expected {g}/{n})")
        if strict:
            assert got == (g, n), f"{ds} counts {got} != expected {(g, n)}"
    d = df[df.dataset == "DRISHTI"]
    log(f"DRISHTI disc masks: {(d.disc_mask_path != '').sum()}/{len(d)}")
    l = df[df.dataset == "LAG"]
    log(f"LAG attention maps: {(l.attn_path != '').sum()}/{len(l)}; missing: "
        f"{sorted(l[l.attn_path == ''].image_id.tolist())}")
    return df
