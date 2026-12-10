@echo off
REM Phase 0: create the PRIVATE Kaggle dataset vamsidharreddy51/glaucoma-v3-raw.
REM Uses Node.js + the Kaggle REST API + kaggle.json (no Python needed).
REM Log: glaucoma-v3\logs\kaggle_upload_log.txt
set NODE=node
if exist "C:\Program Files\nodejs\node.exe" set NODE="C:\Program Files\nodejs\node.exe"
%NODE% "%~dp000_upload_raw_to_kaggle.js"
echo.
echo Finished. See glaucoma-v3\logs\kaggle_upload_log.txt
pause
