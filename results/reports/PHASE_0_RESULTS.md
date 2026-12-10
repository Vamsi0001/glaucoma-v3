# Phase 0 results: setup

Date: 2026-10-28

> Rule: the test dataset is never used for training, tuning, threshold choice or model selection.

## 1. Raw data check (real counts)

| Dataset | Folder | Glaucoma | Normal | Total | Expected | OK? |
|---|---|---|---|---|---|---|
| ACRIMA | `Acrima\Database\glucoma`, `Acrima\Database\Images` | 396 | 309 | 705 | 705 | Yes |
| DRISHTI-GS | `dristi\Training-...\Training`, `dristi\Test-...\Test` | 70 | 31 | 101 | 101 | Yes |
| LAG | `lag\LAG\train`, `lag\LAG\test` | 1,711 | 3,143 | 4,854 | 4,854 | Yes |
| **Total** | | **2,177** | **3,483** | **5,660** | | |

Details:
- ACRIMA: label is in the file name (`_g_` = glaucoma). The folder name is spelled `glucoma`.
- DRISHTI-GS: Training 32 G / 18 N; Test 38 G / 13 N. Expert disc and cup soft maps exist for **all 101** photos
  (`GT\drishtiGS_xxx\SoftMap\*.png`), plus boundary files and a CDR text file. One Excel file in `Training\GT`.
- LAG: all photos are 500 x 500 px. Attention maps are 112 x 112 grayscale. Train 1,226 G / 2,658 N; test 485 G / 485 N.

## 2. Problems found (please check)

| # | Problem | What I will do |
|---|---|---|
| 1 | 24 LAG test-glaucoma photos have no attention map in `lag\LAG\test\glaucoma\attention_map`. 21 of them are in a separate folder `lag\test\glaucoma\attention_map`. | Use the 21 extra maps. **3 photos (4281, 4283, 4284) have no map**: keep them for classification, skip them in explainability. |
| 2 | Extra zip files: `dataset\archive.zip` (358 MB), `dataset\dristi.zip`, `dataset\lag.zip`, `lag\LAG.zip`, `Acrima\Acrima.zip`. | Not used. I use the unzipped folders, which have the correct counts. `lag\LAG.zip` matches the LAG folder. |
| 3 | LAG is 7x larger than ACRIMA + DRISHTI together (note in your folder). | Planned: dataset-balanced sampler in Set 2 (section 7 of the plan). |
| 4 | Kaggle API cannot be reached from my cloud workspace. | Upload with `notebooks\00_upload_raw_to_kaggle.bat` on your PC (one double-click). |

## 3. Created

- Folder tree `glaucoma-v3\` (see README).
- `README.md`, `CHANGELOG.md`, `requirements.txt`, `configs\base.yaml`, `logs\runs.csv`.
- `results\tables\T0_raw_inventory.csv` (raw counts; the full T0 comes in Phase 1).
- `src\glaucoma\*.py` placeholders (one per module).

## 4. Kaggle dataset

| Item | Value |
|---|---|
| Name | `vamsidharreddy51/glaucoma-v3-raw` |
| Privacy | Private ✅ |
| Size | 1.5 GB, 11.1k files (expected 11,119 ✅) |
| Folders | `Acrima/Database`, `dristi/dristi`, `LAG/LAG`, `LAG_extra_maps/LAG_extra_maps` |
| Status | Created 2026-10-28. Exact per-folder counts are re-checked in the first cell of `01_prepare`. |

Expected 11,119 files = ACRIMA 706 (705 photos + readme) + DRISHTI 708 (101 photos + GT files) + LAG 9,684 (4,854 photos + 4,830 maps) + 21 extra maps.
