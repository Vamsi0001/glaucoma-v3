"""Shared helpers: seeds, paths, logging, time budget, JSON."""
import os, sys, json, time, random, datetime, glob
import numpy as np

SEED = 42
DATASETS = ["ACRIMA", "DRISHTI", "LAG"]
SHORT = {"ACRIMA": "A", "DRISHTI": "D", "LAG": "L"}
XD_SETS = {  # leave-one-dataset-out (Diaz-Pinto et al. 2019)
    "XD-L": {"sources": ["ACRIMA", "DRISHTI"], "target": "LAG"},
    "XD-D": {"sources": ["ACRIMA", "LAG"], "target": "DRISHTI"},
    "XD-A": {"sources": ["DRISHTI", "LAG"], "target": "ACRIMA"},
}
WD_SETS = {"WD-A": "ACRIMA", "WD-D": "DRISHTI", "WD-L": "LAG"}
TEST_RULE = ("The test dataset is never used for training, tuning, threshold choice "
             "or model selection.")


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Logger:
    """Print and append to a log file."""
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def __call__(self, *msg):
        line = f"[{now()}] " + " ".join(str(m) for m in msg)
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


class Budget:
    """Stop work before the Kaggle 12 h limit."""
    def __init__(self, hours):
        self.t0 = time.time(); self.limit = hours * 3600

    def left(self):
        return self.limit - (time.time() - self.t0)

    def ok(self, need_sec=0):
        return self.left() > need_sec


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_jdefault)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def find_dir(root, name, must_contain=None):
    """Find a directory called 'name' below root (Kaggle may nest zips)."""
    hits = []
    for d, sub, _ in os.walk(root):
        if os.path.basename(d) == name:
            if must_contain is None or all(os.path.isdir(os.path.join(d, m)) for m in must_contain):
                hits.append(d)
    hits.sort(key=len)
    return hits[0] if hits else None


def find_input(*names):
    """Find the first /kaggle/input/** folder whose path ends with one of names."""
    for base in ["/kaggle/input"]:
        for d, sub, _ in os.walk(base):
            if any(d.rstrip("/").endswith(n) for n in names):
                return d
            if d.count(os.sep) > 6:
                sub[:] = []
    return None


def gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    return []
