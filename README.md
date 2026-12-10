# Glaucoma v3: robust cross-dataset glaucoma detection

Binary glaucoma detection (glaucoma = 1, normal = 0) on fundus photos, with cross-dataset testing,
domain adaptation and explainability. Compute: Kaggle GPU (T4).

**Rule:** the test dataset is never used for training, tuning, threshold choice or model selection.

## Data

| Dataset | Glaucoma | Normal | Total | Type |
|---|---|---|---|---|
| ACRIMA | 396 | 309 | 705 | disc crops |
| DRISHTI-GS | 70 | 31 | 101 | full fundus + expert disc masks |
| LAG | 1,711 | 3,143 | 4,854 | full fundus (500 px) + doctors' attention maps |

Raw data (read only): `C:\Users\kvams\Desktop\sem3\main_project\dataset`
Kaggle (private): `vamsidharreddy51/glaucoma-v3-raw`

## Folders

| Folder | What is inside |
|---|---|
| `configs/` | one YAML per experiment (`base.yaml` = shared settings) |
| `src/glaucoma/` | shared code (data, preprocessing, splits, models, losses, train, tune, adapt, xai, metrics, stats) |
| `notebooks/` | numbered Kaggle notebooks (`00_upload...bat`, `01_prepare`, ...) |
| `data/manifest/` | `manifest.csv`, `splits.csv`, `quality.csv` |
| `data/processed/` | small sample of preprocessed crops (full set on Kaggle) |
| `data/qc/` | quality-check sheets |
| `experiments/<phase>/<run_id>/` | config, log, history, predictions, metrics, weights |
| `results/tables/` | T0-T8 (CSV + Markdown) |
| `results/figures/` | ROC, PR, calibration, Grad-CAM ... (PNG 300 dpi + SVG) |
| `results/reports/` | `PHASE_N_RESULTS.md`, `FINAL_RESULTS.md` |
| `dashboard/` | Kaggle dashboard notebook + static HTML |
| `docs/` | architecture, methodology, data card, model cards |
| `logs/` | `runs.csv` (every Kaggle run) |

Run names: `<SET>-<target>_<model>_<fold or seed>`, e.g. `XD-L_resnet50_f2`. Finished runs are never overwritten.

## How to run

1. Phase 0: double-click `notebooks\00_upload_raw_to_kaggle.bat` (creates the private Kaggle dataset).
2. Phase 1+: import the numbered notebook into Kaggle, add the inputs listed at its top, turn GPU on, run.

## Status

| Phase | Name | Status |
|---|---|---|
| 0 | Setup | done |
| 1 | Data preparation (U-Net disc crop, eye grouping, splits) | done |
| 2 | Optuna tuning (DeiT-S) | done |
| 3 | Set 1 within-dataset (90 models) | done |
| 4 | Set 2 cross-dataset (90 models) + CLIP zero-shot | done |
| 5 | Domain adaptation | code prepared, not used in final results |
| 6 | Explainability (Grad-CAM, deletion test, LIME) | done |
| 7 | Ablations, final tables | final tables done; ablations not completed |
| 8 | Dashboard | done (`streamlit_app/`) |

## Main results

| Setting | ACRIMA | DRISHTI-GS | LAG |
|---|---|---|---|
| Set 1, same hospital (best: DeiT-S), test AUC | 0.997 | 0.854 | 0.978 |
| Set 2, unseen hospital, best model | Custom CNN 0.765 | DeiT-S 0.901 | Swin-T 0.875 |
| CLIP ViT-B/16 zero-shot | 0.680 | 0.670 | 0.777 |

Full tables: `results/reports/FINAL_RESULTS.md`. LIME per target: `results/reports/LIME_PER_TARGET.md`.

## Results viewer

Windows: double-click `streamlit_app\run_app.bat` (installs Streamlit on first run and opens the app in the browser).
