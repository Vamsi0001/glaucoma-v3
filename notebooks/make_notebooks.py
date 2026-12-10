"""Generate self-contained Kaggle notebooks from src/glaucoma (run locally).
Each notebook: header (inputs to add) -> settings -> %%writefile cells for the
shared code -> the phase runner."""
import json, os, sys, glob

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src", "glaucoma")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)}


def src_cells(modules):
    cells = [code("import os\nos.makedirs('/kaggle/working/src/glaucoma', exist_ok=True)\n")]
    for m in modules:
        with open(os.path.join(SRC, m + ".py")) as f:
            cells.append(code(f"%%writefile /kaggle/working/src/glaucoma/{m}.py\n" + f.read()))
    return cells


SETUP = """import sys, os, glob, json, time
sys.path.insert(0, '/kaggle/working/src')
import importlib, glaucoma
def find_input(slug):
    hits = [d for d in glob.glob('/kaggle/input/**/' + slug, recursive=True) if os.path.isdir(d)]
    hits += [d for d in glob.glob('/kaggle/input/' + slug) if os.path.isdir(d)]
    assert hits, f'Input {slug} not attached. Add it in the right panel: Add Input.'
    return sorted(hits, key=len)[0]
print('inputs:', os.listdir('/kaggle/input'))
"""


def notebook(cells):
    return {"cells": cells, "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def write(name, cells):
    path = os.path.join(HERE, name)
    with open(path, "w") as f:
        json.dump(notebook(cells), f, indent=1)
    print("wrote", path, os.path.getsize(path) // 1024, "KB")
    return path


RULE = "**Rule:** the test dataset is never used for training, tuning, threshold choice or model selection."

ALL = ["__init__", "common", "data", "preprocessing", "disc", "grouping", "splits", "qc", "prepare"]


def nb01(smoke):
    head = md(f"""# Glaucoma v3 - 01 prepare data ({'SMOKE TEST' if smoke else 'FULL RUN'})

Phase 1: image-quality grading, field-of-view mask, optic-disc U-Net (DRISHTI masks),
disc-centred crop (2.0 x disc diameter, 256 px), illumination correction + CLAHE, Reinhard,
same-eye grouping, LAG attention-map crops, shortcut baselines, QC sheets, splits, T0.

{RULE}

**Inputs to add (right panel -> Add Input):**
1. Dataset `vamsidharreddy51/glaucoma-v3-raw`

**Settings:** Accelerator GPU T4 x2, Internet ON (timm downloads ImageNet weights).

**Output:** `/kaggle/working/phase1/` (processed arrays, manifest, splits, QC, tables).
""")
    cfg = code(f"""SMOKE = {smoke}   # True = small subset, quick check of the code
UNET_EPOCHS = 60
OUT = '/kaggle/working/phase1'
""")
    run = code("""from glaucoma import prepare
RAW = find_input('glaucoma-v3-raw')
print('RAW =', RAW)
summary = prepare.run(RAW, OUT, smoke=SMOKE, workers=os.cpu_count() or 4, unet_epochs=UNET_EPOCHS)
print(json.dumps({k: v for k, v in summary.items() if k != 'shortcut'}, indent=1))
""")
    show = code("""from IPython.display import Image, display, Markdown
display(Markdown(open(OUT + '/tables/T0_data.md').read()))
for p in sorted(glob.glob(OUT + '/qc/*.png')):
    print(p); display(Image(p, width=900))
""")
    return [head, cfg] + src_cells(ALL) + [code(SETUP), run, show]


LOAD_CODE = """# Load the shared code from the private dataset glaucoma-v3-code (same files as src/glaucoma)
import os, sys, glob, json, shutil, hashlib
CODE = sorted([d for d in glob.glob('/kaggle/input/**/glaucoma-v3-code', recursive=True) if os.path.isdir(d)], key=len)
assert CODE, 'Add Input: dataset vamsidharreddy51/glaucoma-v3-code'
os.makedirs('/kaggle/working/src/glaucoma', exist_ok=True)
for f in sorted(glob.glob(CODE[0] + '/**/*.py', recursive=True)):
    shutil.copy(f, '/kaggle/working/src/glaucoma/' + os.path.basename(f))
    print(hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16], os.path.basename(f))
sys.path.insert(0, '/kaggle/working/src')
def find_input(slug):
    hits = [d for d in glob.glob('/kaggle/input/**/' + slug, recursive=True) if os.path.isdir(d)]
    assert hits, f'Input {slug} not attached. Add it in the right panel: Add Input.'
    return sorted(hits, key=len)[0]
print('inputs:', os.listdir('/kaggle/input'))
"""


def kaggle_nb(title, inputs, settings, cfg, run, show=None):
    """Notebook as run on Kaggle: loads code from the glaucoma-v3-code dataset."""
    head = md(f"# {title}\n\n{RULE}\n\n**Inputs to add (right panel -> Add Input):**\n" +
              "".join(f"{i + 1}. `{x}`\n" for i, x in enumerate(inputs)) +
              f"\n**Settings:** {settings}\n")
    cells = [head, code(cfg), code(LOAD_CODE), code(run)]
    if show:
        cells.append(code(show))
    return cells


def k01():
    return kaggle_nb(
        "Glaucoma v3 - 01 prepare data (Phase 1)",
        ["vamsidharreddy51/glaucoma-v3-raw", "vamsidharreddy51/glaucoma-v3-code"],
        "Accelerator GPU T4 x2, Internet ON. Set SMOKE = True for the quick check, False for the full run.",
        "SMOKE = True   # True = small subset (quick code check); False = full run\nUNET_EPOCHS = 60\nOUT = '/kaggle/working/phase1'\n",
        "from glaucoma import prepare\nRAW = find_input('glaucoma-v3-raw')\nprint('RAW =', RAW)\n"
        "summary = prepare.run(RAW, OUT, smoke=SMOKE, workers=os.cpu_count() or 4, unet_epochs=UNET_EPOCHS)\n"
        "print(json.dumps({k: v for k, v in summary.items() if k != 'shortcut'}, indent=1))\n",
        "from IPython.display import Image, display, Markdown\ndisplay(Markdown(open(OUT + '/tables/T0_data.md').read()))\n"
        "for p in sorted(glob.glob(OUT + '/qc/*.png')):\n    print(p); display(Image(p, width=900))\n")


def k00_smoke():
    run = """from glaucoma import phases as PH
import traceback, glob
results = {}
steps = [("02 train within", lambda: PH.p3_train(smoke=True, hours=HOURS)),
         ("03 train cross + CLIP", lambda: PH.p4_train(smoke=True, hours=HOURS)),
         ("04 optuna best + retrain", lambda: PH.p5_optuna_best(smoke=True, hours=HOURS, tune_hours=0.5)),
         ("05 test final results", lambda: PH.p5_test_final())]
for name, fn in steps:
    try:
        fn(); results[name] = "OK"
    except Exception as e:
        results[name] = "FAIL: " + repr(e)[:300]; traceback.print_exc()
    print("=====", name, "->", results[name], flush=True)
for f in sorted(glob.glob('/kaggle/working/experiments/logs/worker_gpu*.log')):
    lines = open(f).read().splitlines()
    print('#####', f); print(chr(10).join([l for l in lines if 'ERROR' in l or 'Traceback' in l or 'Error' in l][:40]))
print(json.dumps(results, indent=1))
"""
    return kaggle_nb(
        "Glaucoma v3 - 00 smoke test training (notebooks 02-05, tiny subset)",
        ["vamsidharreddy51/glaucoma-v3-code", "notebook output: glaucoma-v3 01 prepare data"],
        "Accelerator GPU T4 x2, Internet ON.",
        "HOURS = 1.0\nimport subprocess, sys\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'open_clip_torch'], check=False)\n",
        run)


CLIP_PIP = "import subprocess, sys\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'open_clip_torch'], check=False)\n"
P1 = "notebook output: glaucoma-v3 01 prepare data"
CODE_IN = "vamsidharreddy51/glaucoma-v3-code"
GPU = "Accelerator GPU T4 x2, Internet ON. Save Version -> Save & Run All. If a session stops at 12 h, attach this notebook's own output as an input and run again: finished runs are copied and skipped."
CPU = "Accelerator None (CPU is enough), Internet ON."
SHOW = "from IPython.display import Markdown, display, Image\nfor f in sorted(glob.glob('/kaggle/working/results/tables/*.md')):\n    display(Markdown(open(f).read()))\nfor f in sorted(glob.glob('/kaggle/working/results/figures/*.png'))[:12]:\n    print(f); display(Image(f, width=900))\n"

FULL = {
    "02_train_within_WD": ("glaucoma-v3 02 train within WD", [CODE_IN, P1], GPU,
        "HOURS = 11.0\n", "from glaucoma import phases as PH\nst = PH.p3_train(hours=HOURS)\nprint(st)\n", None),
    "03_train_cross_XD": ("glaucoma-v3 03 train cross XD", [CODE_IN, P1], GPU,
        "HOURS = 11.0\n" + CLIP_PIP, "from glaucoma import phases as PH\nst = PH.p4_train(hours=HOURS)\nprint(st)\n", None),
    "04_train_optuna_best_XD": ("glaucoma-v3 04 train optuna best XD", [CODE_IN, P1, "notebook output: glaucoma-v3 03 train cross XD"], GPU,
        "HOURS = 11.0\nN_TRIALS = 20\nTUNE_HOURS = 7.0\n",
        "from glaucoma import phases as PH\nbest, st = PH.p5_optuna_best(hours=HOURS, n_trials=N_TRIALS, tune_hours=TUNE_HOURS)\nprint('best model:', best)\nprint(st)\n", None),
    "05_test_final_results": ("glaucoma-v3 05 test final results", [CODE_IN, P1, "notebook output: glaucoma-v3 02 train within WD",
        "notebook output: glaucoma-v3 03 train cross XD", "notebook output: glaucoma-v3 04 train optuna best XD"], CPU,
        "", "from glaucoma import phases as PH\nt1, t2, t3, opt = PH.p5_test_final()\n",
        "from IPython.display import Markdown, display, Image\ndisplay(Markdown(open('/kaggle/working/results/FINAL_RESULTS.md').read()))\n"
        "for f in sorted(glob.glob('/kaggle/working/results/figures/*.png')):\n    print(f); display(Image(f, width=900))\n"),
    "06_test_xai_best": ("glaucoma-v3 06 test xai best", [CODE_IN, P1, "notebook output: glaucoma-v3 03 train cross XD",
        "notebook output: glaucoma-v3 04 train optuna best XD"], "Accelerator GPU T4 x2, Internet ON. (SMOKE = True only for the quick code check with the smoke-test output attached instead.)",
        "SMOKE = False\n", "from glaucoma import phases as PH\nt, agree, deletion = PH.p6_xai_best(smoke=SMOKE)\n",
        "from IPython.display import Markdown, display, Image\ndisplay(Markdown(open('/kaggle/working/results/XAI_RESULTS.md').read()))\n"
        "for f in sorted(glob.glob('/kaggle/working/results/figures/xai_best_*.png')):\n    print(f); display(Image(f, width=900))\n"),
    "07_test_clip_rerun": ("glaucoma-v3 07 test clip rerun", [CODE_IN, P1, "notebook output: glaucoma-v3 03 train cross XD"],
        "Accelerator GPU T4 x2, Internet ON (about 10 minutes).", CLIP_PIP,
        "from glaucoma import phases as PH\nt = PH.p7_clip_rerun()\n",
        "from IPython.display import Markdown, display\ndisplay(Markdown(open('/kaggle/working/results/CLIP_RERUN.md').read()))\n"),
    "08_test_xai_per_target": ("glaucoma-v3 08 test xai per target", [CODE_IN, P1, "notebook output: glaucoma-v3 03 train cross XD"],
        "Accelerator GPU T4 x2, Internet ON (about 15 minutes).", "SMOKE = False\n",
        "from glaucoma import phases as PH\nt, summ = PH.p8_xai_per_target(smoke=SMOKE)\n",
        "from IPython.display import Markdown, display, Image\ndisplay(Markdown(open('/kaggle/working/results/XAI_PER_TARGET.md').read()))\n"
        "for f in sorted(glob.glob('/kaggle/working/results/figures/xai_target_*.png')):\n    print(f); display(Image(f, width=1000))\n"),
    "09_test_lime_per_target": ("glaucoma-v3 09 test lime per target", [CODE_IN, P1, "notebook output: glaucoma-v3 03 train cross XD",
        "notebook output: glaucoma-v3 08 test xai per target"], "Accelerator GPU T4 x2, Internet ON (about 15 minutes).",
        "SMOKE = False\nimport subprocess, sys\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'lime'], check=False)\n",
        "from glaucoma import phases as PH\nt, s = PH.p9_lime_per_target(smoke=SMOKE)\n",
        "from IPython.display import Markdown, display, Image\ndisplay(Markdown(open('/kaggle/working/results/LIME_PER_TARGET.md').read()))\n"
        "import matplotlib\nmatplotlib.use('module://matplotlib_inline.backend_inline')   # p9 switches to Agg; switch back so figures show\n"
        "import matplotlib.pyplot as plt\nplt.rcParams['figure.dpi'] = 100\n"
        "for tgt in ['ACRIMA', 'DRISHTI', 'LAG']:\n"
        "    fs = sorted(glob.glob(f'/kaggle/working/results/figures/lime_panel_{tgt}_*.png'))\n"
        "    fig, axes = plt.subplots(1, 12, figsize=(30, 3.0), squeeze=False)\n"
        "    for a in axes.ravel(): a.axis('off')\n"
        "    for a, f in zip(axes.ravel(), fs): a.imshow(plt.imread(f)); a.set_title(os.path.basename(f)[11:-9], fontsize=9)\n"
        "    fig.suptitle('LIME ' + tgt); plt.tight_layout(); plt.show()\n"),
}

def full_nb(key):
    title, inputs, settings, cfg, run, show = FULL[key]
    return kaggle_nb(title, inputs, settings, cfg or "# no settings\n", run, show)


if __name__ == "__main__":
    which = sys.argv[1:] or ["01"]
    os.makedirs(os.path.join(HERE, "standalone"), exist_ok=True)
    if "01" in which:
        write("standalone/01_prepare_data_standalone.ipynb", nb01(False))
        write("01_prepare_data.ipynb", k01())
    if "full" in which:
        for k in FULL:
            write(f"{k}.ipynb", full_nb(k))
    if "00" in which:
        write("00_smoke_test_training.ipynb", k00_smoke())
