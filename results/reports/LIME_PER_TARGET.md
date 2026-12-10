# LIME: best model of each unseen hospital (Set 2)

The test dataset is never used for training, tuning or threshold choice. The best model per hospital (highest test AUC) was picked after testing, for reporting only.

**Run:** Kaggle notebook `glaucoma-v3 09 test lime per target`, version 2 (2026-11-04, GPU T4 x2, 426 s). Code: `phases.p9_lime_per_target` (code v15).
Settings: LIME image explainer, SLIC superpixels (about 60 per photo), 1,000 random samples per photo, 5-fold ensemble P(glaucoma), seed 42.
Same 35 test photos as the Grad-CAM notebook 08 (per hospital: 4 TP, 4 TN, 2 FP, 2 FN; DRISHTI-GS has only 1 FN).

- **lime_disc_share** = share of the positive (towards-glaucoma) LIME weight that lies inside the optic disc.
- **lime_r2** = how well LIME's simple linear model fits the network around the photo (higher = more reliable map).

## Summary

| Unseen hospital | Model | LIME on disc | LIME fit (R²) | Grad-CAM on disc | Grad-CAM faithful? | n |
|---|---|---|---|---|---|---|
| ACRIMA | Custom CNN | 23.0% | 0.390 | 23.3% | No | 12 |
| DRISHTI | DeiT-S | 41.1% | 0.562 | 20.9% | No | 11 |
| LAG | Swin-T | 32.5% | 0.687 | 40.1% | Yes | 12 |

## What it means

- **Swin-T on LAG** is the most trustworthy: Grad-CAM passes the deletion test, LIME fits best (R² 0.69) and both point at the disc.
- **DeiT-S on DRISHTI-GS**: LIME puts 41% of the glaucoma weight on the disc, twice Grad-CAM's 21%, so Grad-CAM may under-show the disc for this transformer.
- **Custom CNN on ACRIMA**: both methods give about 23%, so this model mostly uses areas outside the disc (matches its lower AUC, 0.765).

## Per photo

| Hospital | # | Kind | Image | P(glaucoma) | LIME on disc | LIME R² | Superpixels |
|---|---|---|---|---|---|---|---|
| ACRIMA | 0 | TP | A_Im542_g_ACRIMA | 0.954 | 0.126 | 0.507 | 48 |
| ACRIMA | 1 | TP | A_Im590_g_ACRIMA | 0.952 | 0.298 | 0.350 | 55 |
| ACRIMA | 2 | TP | A_Im580_g_ACRIMA | 0.939 | 0.192 | 0.502 | 49 |
| ACRIMA | 3 | TP | A_Im382_g_ACRIMA | 0.915 | 0.345 | 0.423 | 55 |
| ACRIMA | 4 | TN | A_Im188_ACRIMA | 0.170 | 0.384 | 0.366 | 53 |
| ACRIMA | 5 | TN | A_Im145_ACRIMA | 0.207 | 0.197 | 0.325 | 56 |
| ACRIMA | 6 | TN | A_Im157_ACRIMA | 0.218 | 0.126 | 0.299 | 58 |
| ACRIMA | 7 | TN | A_Im070_ACRIMA | 0.219 | 0.065 | 0.429 | 55 |
| ACRIMA | 8 | FP | A_Im129_ACRIMA | 0.777 | 0.123 | 0.302 | 50 |
| ACRIMA | 9 | FP | A_Im259_ACRIMA | 0.773 | 0.255 | 0.407 | 46 |
| ACRIMA | 10 | FN | A_Im654_g_ACRIMA | 0.159 | 0.350 | 0.368 | 51 |
| ACRIMA | 11 | FN | A_Im627_g_ACRIMA | 0.165 | 0.292 | 0.407 | 52 |
| DRISHTI | 0 | TP | D_drishtiGS_087 | 0.993 | 0.571 | 0.592 | 53 |
| DRISHTI | 1 | TP | D_drishtiGS_028 | 0.991 | 0.433 | 0.514 | 53 |
| DRISHTI | 2 | TP | D_drishtiGS_063 | 0.991 | 0.523 | 0.535 | 57 |
| DRISHTI | 3 | TP | D_drishtiGS_070 | 0.991 | 0.561 | 0.643 | 58 |
| DRISHTI | 4 | TN | D_drishtiGS_090 | 0.257 | 0.309 | 0.659 | 47 |
| DRISHTI | 5 | TN | D_drishtiGS_100 | 0.262 | 0.139 | 0.643 | 52 |
| DRISHTI | 6 | TN | D_drishtiGS_094 | 0.299 | 0.298 | 0.467 | 51 |
| DRISHTI | 7 | TN | D_drishtiGS_072 | 0.310 | 0.221 | 0.418 | 52 |
| DRISHTI | 8 | FP | D_drishtiGS_085 | 0.979 | 0.580 | 0.540 | 52 |
| DRISHTI | 9 | FP | D_drishtiGS_013 | 0.977 | 0.699 | 0.742 | 48 |
| DRISHTI | 10 | FN | D_drishtiGS_056 | 0.434 | 0.190 | 0.425 | 52 |
| LAG | 0 | TP | L_0308 | 0.996 | 0.454 | 0.650 | 48 |
| LAG | 1 | TP | L_3764 | 0.993 | 0.555 | 0.587 | 55 |
| LAG | 2 | TP | L_2377 | 0.992 | 0.630 | 0.588 | 57 |
| LAG | 3 | TP | L_0548 | 0.992 | 0.608 | 0.641 | 55 |
| LAG | 4 | TN | L_5357 | 0.007 | 0.037 | 0.776 | 55 |
| LAG | 5 | TN | L_1591 | 0.008 | 0.194 | 0.764 | 51 |
| LAG | 6 | TN | L_0467 | 0.008 | 0.238 | 0.774 | 55 |
| LAG | 7 | TN | L_3246 | 0.008 | 0.023 | 0.804 | 48 |
| LAG | 8 | FP | L_1903 | 0.985 | 0.592 | 0.531 | 53 |
| LAG | 9 | FP | L_2794 | 0.982 | 0.398 | 0.532 | 53 |
| LAG | 10 | FN | L_1011 | 0.011 | 0.063 | 0.801 | 51 |
| LAG | 11 | FN | L_2300 | 0.013 | 0.114 | 0.796 | 49 |

Figures: `results/figures/lime/lime_panel_<hospital>_<idx>_<kind>_lime.png` (red = towards glaucoma, blue = towards normal, white lines = superpixels) and `results/figures/lime/compare_<hospital>.png` (photo / Grad-CAM / LIME).
Note: the single LIME panels were copied from the Kaggle output as high-quality JPEG and saved as PNG (224 × 224).
