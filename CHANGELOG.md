# Changelog

## 2026-10-28 - Phase 0
- Created folder tree, README, requirements.txt, configs/base.yaml, logs/runs.csv.
- Checked raw data: ACRIMA 705, DRISHTI-GS 101, LAG 4,854 (all match).
- Found 24 LAG test-glaucoma photos without attention map; 21 are in `lag\test\glaucoma\attention_map`; 3 missing (4281, 4283, 4284).
- Added `notebooks/00_upload_raw_to_kaggle.bat` for the private Kaggle dataset.
- Created private Kaggle dataset `vamsidharreddy51/glaucoma-v3-raw` (1.5 GB, 11.1k files) from the raw zips; added Kaggle paths to configs/base.yaml.

## 2026-10-28 - code v8 / v9
- v8: fixed 4 smoke-test failures (T1 CI columns, DeLong with one class, Grad-CAM hook, empty dashboard setting).
- v9: every model and setting now records all metrics: AUC-ROC, AUC-PR, accuracy, balanced accuracy, sensitivity,
  specificity, precision, NPV, FPR, FNR, F1 (glaucoma), F1 (normal), macro F1, weighted F1, F2, macro precision,
  macro recall, MCC, Cohen kappa, Youden J, LR+, LR-, DOR, log-loss, Brier, ECE, sens@90/95 % spec,
  spec@90/95 % sens, TN/FP/FN/TP; 95 % eye-group bootstrap CIs for 12 of them.
- v9: saved curves: ROC, PR, calibration points, 0-1 threshold sweep (CSV + figure), training history
  (train loss, val loss, val AUC per epoch; CSV + figure), per-fold metrics, all test predictions. With and without TTA.
- Phase 1 v5: eye grouping fix -> LAG 4,629 groups (248 verified pairs), 0 mixed-label groups (was 27).
- v10: training-curve plot also handles adaptation histories (loss/align, val_auc). Smoke test 2: 10/11 OK; the one failure was this plot.
- Phase 2 started: "glaucoma-v3 02 train optuna XD", version 1 "full run 1 (Optuna, code v10)", GPU T4 x2, 2026-10-28 15:37 UTC.

## 2026-10-28 - new, shorter plan (user decision, 22:00 IST)
- Scope now ends at results: all models with default settings (Set 1 + Set 2 + CLIP, with TTA) -> pick the best model
  by mean SOURCE out-of-fold AUC (never the target) -> Optuna on that model only -> retrain it (tag _optuna) -> final results.
- Removed: domain adaptation, explainability, ablations, dashboard (old notebooks moved to notebooks/old_plan/).
- The Optuna-on-all-models run (glaucoma-v3 02 train optuna XD) was stopped after ~1 h.
- New notebooks: 02_train_within_WD, 03_train_cross_XD, 04_train_optuna_best_XD, 05_test_final_results (+ 00 smoke test).
- Code v11: phases.py (pick_best, p5_optuna_best, p5_test_final; Set 2 uses defaults), experiments.py (_optuna runs go to 04_cross).
- Started: "glaucoma-v3 02 train within WD" v1 and smoke test v3, 2026-10-28 ~16:40 UTC.

## 2026-10-29 - explainability of the best model (user request, 01:36 IST)
- Code v12: phases.p6_xai_best - Grad-CAM (5-fold ensemble of the tuned best model) on each held-out target of Set 2:
  TP/TN/FP/FN examples with test probabilities, LAG heat maps vs doctors' attention maps (CC, KL, disc share; vs centre-blob
  baseline, Wilcoxon), deletion (faithfulness) test, test metrics + ROC/PR/calibration + confusion matrix -> XAI_RESULTS.md.
- New notebook 06_test_xai_best (GPU; inputs: code, 01, 03 output, 04 output). Smoke-tested first on the smoke-test output.
- 02 train within WD finished: 90/90 runs, none stopped at max epochs.

## v13 (2026-10-29) — CLIP QuickGELU fix
- `clipzs.py`: `load_clip` / `run_clip` now pass `force_quick_gelu=True` (OpenAI CLIP weights were trained with QuickGELU; v12 used plain GELU and printed a mismatch warning).
- `phases.py`: new `p7_clip_rerun()` — re-scores all photos, evaluates on the 3 unseen targets exactly as in Set 2 (threshold from the two source datasets only), writes `results/CLIP_RERUN.md` and `results/tables/T2_clip_quickgelu.csv` with old vs fixed rows. Old CLIP predictions are not overwritten.
- New notebook `07_test_clip_rerun` (Kaggle code dataset version 13).

## v14 (2026-11-04) — Grad-CAM for the best model of each unseen hospital
- `phases.py`: `BEST_PER_TARGET = {XD-A: custom_cnn, XD-D: deit_small, XD-L: swin_tiny}` (highest TEST AUC per target, chosen after testing, for reporting only) and `p8_xai_per_target()` — Grad-CAM grids (TP/TN/FP/FN), disc share, deletion test (drop in P(glaucoma), heat vs random pixels). Writes `XAI_PER_TARGET.md`, `tables/xai_target_*.csv`.
- New notebook `08_test_xai_per_target` (Kaggle code dataset v14).

## v15 (2026-11-04) — LIME for the same 3 models
- `phases.py`: `p9_lime_per_target()` — LIME (SLIC ~60 superpixels, 1,000 samples, 5-fold ensemble), same 35 photos as notebook 08. Writes `LIME_PER_TARGET.md`, `tables/lime_per_photo.csv`, `tables/lime_summary.csv`, `figures/lime_panel_*.png`.
- Fix: Kaggle's `lime` version has no `progress_bar` argument; the call now passes only the options the installed version supports (`inspect.signature`). Notebook 09 v1 failed on this; v2 ran OK (426 s).
- Notebook 09 display cell switches matplotlib back to the inline backend so the panel figures show.
- Results saved locally: `results/reports/LIME_PER_TARGET.md`, `results/tables/lime_*.csv`, `results/figures/lime/` (35 panels + 3 photo/Grad-CAM/LIME comparison figures).
- Summary: LIME disc share — ACRIMA (Custom CNN) 23%, DRISHTI-GS (DeiT-S) 41%, LAG (Swin-T) 32%; LIME fit R² 0.39 / 0.56 / 0.69.
