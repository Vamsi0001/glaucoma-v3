"""Optuna tuning on the SOURCE datasets only (70 % train / 30 % validation split).
TPE sampler + median pruner; objective = validation AUC. One study per network
family and per cross-dataset setting; study.db is saved so a study can resume."""
import os, json, time
import pandas as pd
import optuna

from .common import SEED, save_json
from .models import DEFAULTS

TRIAL_EPOCHS, TRIAL_PATIENCE, TRIAL_WARMUP, PRUNE_FROM = 15, 4, 1, 3


def space(trial, model):
    if model == "custom_cnn":
        lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
    elif model in ("deit_small", "swin_tiny"):
        lr = trial.suggest_float("lr", 1e-5, 3e-4, log=True)
    else:
        lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    return dict(lr=lr,
                weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
                gamma=trial.suggest_float("gamma", 0.0, 3.0),
                dropout=trial.suggest_float("dropout", 0.0, 0.5),
                aug=trial.suggest_float("aug", 0.3, 1.0))


def run_study(j, p1, dev, exp_root, log, budget):
    from .train import train_run
    from .experiments import tune_split, _smoke_cut, run_name
    name = run_name(j)
    out = os.path.join(exp_root, "02_tune", name, "optuna")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "done.json")):
        log(f"skip study {name} (finished)"); return json.load(open(os.path.join(out, "done.json")))
    tr, va = tune_split(p1, j["scheme"])
    epochs, patience, n_trials = TRIAL_EPOCHS, TRIAL_PATIENCE, j["n_trials"]
    if j.get("smoke"):
        tr, va = _smoke_cut(tr, p1, 64), _smoke_cut(va, p1, 32); epochs, patience, n_trials = 2, 1, 2
    storage = f"sqlite:///{os.path.join(out, 'study.db')}"
    study = optuna.create_study(study_name=name, storage=storage, direction="maximize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=PRUNE_FROM))
    if len(study.trials) == 0:
        study.enqueue_trial({k: v for k, v in DEFAULTS[j["model"]].items()})   # default recipe as trial 0
    t0 = time.time()

    def objective(trial):
        params = space(trial, j["model"])

        def report(ep, auc):
            trial.report(auc, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
        cfg = dict(run_id=f"{name}_t{trial.number}", out_dir=None, model=j["model"], params=params,
                   epochs=epochs, patience=patience, warmup=TRIAL_WARMUP, train_ids=tr, val_ids=va,
                   predict_sets={}, balanced=True, batch_size=32, workers=2, seed=SEED, tta=False)
        try:
            r = train_run(cfg, p1, dev, log, report=report)
        finally:
            import torch
            torch.cuda.empty_cache()
        trial.set_user_attr("best_epoch", r["best_epoch"])
        return r["best_val_auc"]

    def finished():
        return sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED,
                               optuna.trial.TrialState.FAIL) for t in study.trials)

    while finished() < n_trials:
        per_trial = (time.time() - t0) / max(1, finished()) if finished() else 600
        if not budget.ok(per_trial * 1.5 + 300):
            log(f"time budget: study {name} paused at {finished()} trials (resumes from study.db)"); break
        study.optimize(objective, n_trials=1, catch=(RuntimeError,))
    df = study.trials_dataframe()
    df.to_csv(os.path.join(out, "trials.csv"), index=False)
    done = finished() >= n_trials
    best = dict(study.best_params) if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) else {}
    save_json(best, os.path.join(out, "best_params.json"))
    res = dict(study=name, n_trials=finished(), best_value=study.best_value if best else None, best_params=best,
               n_pruned=int(sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)),
               minutes=round((time.time() - t0) / 60, 1))
    if done:
        save_json(res, os.path.join(out, "done.json"))
    log(f"study {name}: {res}")
    return res
