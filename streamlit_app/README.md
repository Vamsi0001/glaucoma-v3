# Glaucoma-v3 explainability app (Streamlit)

Grad-CAM and LIME explanations for the best model of each unseen hospital:
Custom CNN (tested on ACRIMA), DeiT-S (tested on DRISHTI-GS), Swin-T (tested on LAG).
The same 11–12 test photos per hospital are shown with both methods (glaucoma caught, healthy cleared,
false alarms, glaucoma missed).

## Run on Windows
Double-click `run_app.bat`. It finds Python, installs streamlit once and opens http://localhost:8501.

## Files
- `app.py` – the app
- `data/xai.json` – model and heat-map numbers (Kaggle notebooks 08 and 09)
- `images/xai/` – photos and Grad-CAM maps (notebook 08)
- `images/lime/` – LIME maps (notebook 09)
