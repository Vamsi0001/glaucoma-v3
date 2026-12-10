"""CLIP zero-shot (OpenAI CLIP ViT-B/16 via open_clip). No training.
The prompt ensemble below is fixed before seeing any test result."""
import numpy as np, pandas as pd, torch

PROMPTS = {
    1: ["a fundus photograph of an eye with glaucoma",
        "a retinal photograph showing glaucomatous optic disc cupping",
        "a fundus image of a glaucomatous optic nerve head",
        "an optic disc with a large cup-to-disc ratio due to glaucoma"],
    0: ["a fundus photograph of a healthy eye",
        "a retinal photograph showing a normal optic disc",
        "a fundus image of a healthy optic nerve head",
        "an optic disc with a normal cup-to-disc ratio"],
}
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def load_clip(dev, quick_gelu=True):
    """OpenAI CLIP weights were trained with QuickGELU; quick_gelu=True matches them (v13 fix)."""
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai", force_quick_gelu=quick_gelu)
    tok = open_clip.get_tokenizer("ViT-B-16")
    model = model.to(dev).eval()
    with torch.no_grad():
        txt = []
        for c in (0, 1):
            e = model.encode_text(tok(PROMPTS[c]).to(dev)).float()
            e = e / e.norm(dim=-1, keepdim=True)
            m = e.mean(0); txt.append(m / m.norm())
        T = torch.stack(txt)                         # (2, d): normal, glaucoma
    return model, T


@torch.no_grad()
def clip_probs(model, T, p1, ids, dev, bs=128):
    import torch.nn.functional as F
    out = []
    for s in range(0, len(ids), bs):
        x = torch.from_numpy(np.stack([p1.image(i) for i in ids[s:s + bs]])).permute(0, 3, 1, 2).to(dev).float() / 255
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)   # whole disc crop
        x = (x - CLIP_MEAN.to(dev)) / CLIP_STD.to(dev)
        f = model.encode_image(x).float(); f = f / f.norm(dim=-1, keepdim=True)
        logits = 100.0 * f @ T.t()
        out.append(torch.softmax(logits, 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def run_clip(p1, dev, out_csv, log=print, quick_gelu=True):
    model, T = load_clip(dev, quick_gelu)
    ids = p1.man[p1.man.quality != "reject"].image_id.tolist()
    p = clip_probs(model, T, p1, ids, dev)
    df = pd.DataFrame(dict(image_id=ids, dataset=[p1.dset[i] for i in ids], label=[p1.lab[i] for i in ids],
                           eye_group=[p1.grp[i] for i in ids], prob=p, prob_tta=p))
    df.to_csv(out_csv, index=False)
    log(f"CLIP zero-shot: {len(df)} photos scored")
    return df
