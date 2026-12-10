"""Experiment jobs (Set 1 within-dataset, Set 2 cross-dataset, Optuna) and a launcher
that runs one worker process per GPU. Every run is skipped if already finished."""
import os, sys, json, time, subprocess, glob
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .common import SEED, WD_SETS, XD_SETS, Logger, Budget, save_json, TEST_RULE
from .models import MODELS, SCHEDULE, DEFAULTS

TRAINABLE = list(MODELS)
COST = {"custom_cnn": 0.6, "resnet50": 1.0, "densenet121": 1.1, "efficientnet_b0": 0.7, "deit_small": 0.8, "swin_tiny": 1.3}
N_FOR_COST = {"WD-A": 0.15, "WD-D": 0.03, "WD-L": 1.0, "XD-L": 0.17, "XD-D": 1.15, "XD-A": 1.05}


# ---------------------------------------------------------------- job lists
def wd_jobs(models=TRAINABLE, folds=range(5), tag="", params=None, smoke=False):
    return [dict(kind="wd", scheme=s, model=m, fold=k, tag=tag, params=params, smoke=smoke)
            for s in WD_SETS for m in models for k in folds]


def xd_jobs(models=TRAINABLE, folds=range(5), tag="", params=None, best_from=None, smoke=False,
            variant="final", gamma=None):
    return [dict(kind="xd", scheme=s, model=m, fold=k, tag=tag, params=params, best_from=best_from,
                 smoke=smoke, variant=variant, gamma=gamma)
            for s in XD_SETS for m in models for k in folds]


def tune_jobs(models=TRAINABLE, n_trials=20, smoke=False):
    return [dict(kind="tune", scheme=s, model=m, n_trials=n_trials, smoke=smoke) for s in XD_SETS for m in models]


def da_jobs(models, start_root, folds=range(5), methods=("SRC", "CORAL", "MMD", "FT25", "FT100"), smoke=False):
    out = []
    for s in XD_SETS:
        for m in models:
            for k in folds:
                for meth in methods:
                    out.append(dict(kind="ft" if meth.startswith("FT") else "uda", method=meth, scheme=s, model=m,
                                    fold=k, start_root=start_root, smoke=smoke))
    return out


def job_cost(j):
    c = COST[j["model"]] * N_FOR_COST[j["scheme"]]
    if j["kind"] in ("uda", "ft"):
        return COST[j["model"]] * 0.5
    return c * (8 if j["kind"] == "tune" else 1)


def run_name(j):
    if j["kind"] == "tune":
        return f"{j['scheme']}_{j['model']}"
    if j["kind"] in ("uda", "ft"):
        return f"{j['scheme']}_{j['model']}_{j['method']}_f{j['fold']}"
    return f"{j['scheme']}_{j['model']}{j.get('tag') or ''}_f{j['fold']}"


# ---------------------------------------------------------------- split helpers
def wd_split(p1, scheme, fold):
    sp = p1.scheme(scheme)
    test = sp[sp.fold == fold].image_id.tolist()
    rest = sp[sp.fold != fold].reset_index(drop=True)
    y = rest.image_id.map(p1.lab).values; g = rest.image_id.map(p1.grp).values
    tr, va = next(StratifiedGroupKFold(7, shuffle=True, random_state=SEED + fold).split(np.zeros(len(y)), y, g))
    return rest.image_id[tr].tolist(), rest.image_id[va].tolist(), test


def xd_split(p1, scheme, fold):
    sp = p1.scheme(scheme)
    src = sp[sp.fold >= 0]
    return (src[src.fold != fold].image_id.tolist(), src[src.fold == fold].image_id.tolist(),
            sp[sp.fold == -1].image_id.tolist())


def tune_split(p1, scheme):
    sp = p1.scheme(scheme)
    return sp[sp.tune_role == "train"].image_id.tolist(), sp[sp.tune_role == "val"].image_id.tolist()


def _smoke_cut(ids, p1, n):
    """Small but class-balanced subset for smoke tests."""
    df = pd.DataFrame(dict(i=ids, y=[p1.lab[x] for x in ids]))
    return df.groupby("y", group_keys=False).apply(lambda s: s.head(n // 2)).i.tolist()


# ---------------------------------------------------------------- run one job
def run_job(j, p1, dev, exp_root, log, budget):
    from .train import train_run
    m = j["model"]
    ep, pat, warm = SCHEDULE[m]
    if j["kind"] == "tune":
        from .tune import run_study
        return run_study(j, p1, dev, exp_root, log, budget)
    if j["kind"] in ("uda", "ft"):
        from .adapt import uda_run, ft_run
        start = os.path.join(j["start_root"], f"{j['scheme']}_{m}_f{j['fold']}")
        params = json.load(open(os.path.join(start, "config.json")))["params"]
        out = os.path.join(exp_root, "05_adapt", run_name(j))
        if j["kind"] == "uda":
            return uda_run(j["method"], start, m, p1, j["scheme"], j["fold"], params, out, dev, log, j.get("smoke"))
        return ft_run(int(j["method"][2:]) / 100, start, m, p1, j["scheme"], j["fold"], params, out, dev, log, j.get("smoke"))
    if j["kind"] == "wd":
        tr, va, te = wd_split(p1, j["scheme"], j["fold"])
        phase = "03_within"; balanced = False
        params = dict(DEFAULTS[m])
    else:
        tr, va, te = xd_split(p1, j["scheme"], j["fold"])
        phase = "04_cross" if j.get("tag", "") in ("", "_optuna") else "07_ablation"
        balanced = True
        params = dict(DEFAULTS[m])
        if j.get("best_from"):
            bp = os.path.join(j["best_from"], f"{j['scheme']}_{m}", "optuna", "best_params.json")
            if os.path.exists(bp):
                params.update(json.load(open(bp))); params["source"] = "optuna"
            else:
                log(f"WARNING no Optuna params for {j['scheme']} {m}; using defaults")
                params["source"] = "default"
    if j.get("params"):
        params.update(j["params"])
    if j.get("gamma") is not None:
        params["gamma"] = j["gamma"]
    if j.get("smoke"):
        tr, va, te = _smoke_cut(tr, p1, 64), _smoke_cut(va, p1, 32), _smoke_cut(te, p1, 32)
        ep, pat, warm = 2, 1, 0
    cfg = dict(run_id=run_name(j), out_dir=os.path.join(exp_root, phase, run_name(j)), model=m, params=params,
               epochs=ep, patience=pat, warmup=warm, train_ids=tr, val_ids=va, predict_sets={"test": te},
               balanced=balanced, batch_size=32, workers=2, seed=SEED + j.get("fold", 0), save_weights=True,
               tta=True, scheme=j["scheme"], fold=j.get("fold"), kind=j["kind"], tag=j.get("tag", ""))
    return train_run(cfg, p1, dev, log)


def worker_main(jobs_file, phase1_root, exp_root, hours, gpu_name, variant="final"):
    import torch
    from .train import Phase1
    from .common import seed_everything
    seed_everything()
    log = Logger(os.path.join(exp_root, "logs", f"worker_{gpu_name}.log"))
    budget = Budget(hours)
    jobs = json.load(open(jobs_file))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p1s = {}
    log(f"worker {gpu_name}: {len(jobs)} jobs on {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}")
    status = []
    for j in jobs:
        v = j.get("variant", "final")
        if v not in p1s:
            p1s[v] = Phase1(phase1_root, variant=v)
        need = 60 * 25 * job_cost(j)
        if not budget.ok(need):
            log(f"time budget: not starting {run_name(j)}"); status.append((run_name(j), "not_started")); continue
        try:
            r = run_job(j, p1s[v], dev, exp_root, log, budget)
            status.append((run_name(j), "done"))
        except Exception as e:
            import traceback
            log(f"ERROR {run_name(j)}: {e}\n{traceback.format_exc()}"); status.append((run_name(j), f"error: {e}"))
    pd.DataFrame(status, columns=["run", "status"]).to_csv(os.path.join(exp_root, "logs", f"status_{gpu_name}.csv"), index=False)
    log("worker finished")


# ---------------------------------------------------------------- launcher (notebook)
def launch(jobs, phase1_root, exp_root, hours=11.0, n_gpus=None, poll=120, log=print):
    import torch
    n_gpus = n_gpus or max(1, torch.cuda.device_count())
    os.makedirs(os.path.join(exp_root, "logs"), exist_ok=True)
    # greedy balance by estimated cost
    jobs = sorted(jobs, key=job_cost, reverse=True)
    queues, load = [[] for _ in range(n_gpus)], [0.0] * n_gpus
    for j in jobs:
        k = int(np.argmin(load)); queues[k].append(j); load[k] += job_cost(j)
    procs = []
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for g, q in enumerate(queues):
        jf = os.path.join(exp_root, "logs", f"jobs_gpu{g}.json")
        json.dump(q, open(jf, "w"), indent=1)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONPATH=src)
        cmd = [sys.executable, "-m", "glaucoma.worker", jf, phase1_root, exp_root, str(hours), f"gpu{g}"]
        procs.append(subprocess.Popen(cmd, env=env, stdout=open(os.path.join(exp_root, "logs", f"stdout_gpu{g}.txt"), "w"),
                                      stderr=subprocess.STDOUT))
        log(f"GPU {g}: {len(q)} jobs, est. load {load[g]:.1f}")
    t0 = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(poll)
        for g in range(n_gpus):
            lf = os.path.join(exp_root, "logs", f"worker_gpu{g}.log")
            if os.path.exists(lf):
                tail = open(lf).read().splitlines()[-2:]
                log(f"[{(time.time() - t0) / 60:.0f} min] gpu{g}: " + " | ".join(tail))
    for g in range(n_gpus):
        log(open(os.path.join(exp_root, "logs", f"stdout_gpu{g}.txt")).read()[-3000:])
    return [p.returncode for p in procs]


def restore_previous(prev_roots, exp_root, log=print):
    """Copy finished runs from earlier notebook versions (attached as inputs), so a new
    session continues where the old one stopped. Finished runs are never overwritten."""
    import shutil
    n = 0
    for root in prev_roots:
        for done in glob.glob(os.path.join(root, "**", "done.json"), recursive=True):
            run_dir = os.path.dirname(done)
            rel = os.path.relpath(run_dir, root)
            parts = rel.split(os.sep)
            if "experiments" in parts:
                rel = os.path.join(*parts[parts.index("experiments") + 1:])
            dst = os.path.join(exp_root, rel)
            if not os.path.exists(os.path.join(dst, "done.json")):
                shutil.copytree(run_dir, dst, dirs_exist_ok=True); n += 1
    log(f"restored {n} finished runs from previous versions")
    return n
