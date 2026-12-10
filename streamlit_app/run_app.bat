@echo off
title Glaucoma-v3 results app
cd /d "%~dp0"

REM ---- find Python: 1) per-user install folder, 2) PATH, 3) py launcher
set "PY="
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do if exist "%%D\python.exe" set "PY=%%D\python.exe"
if not defined PY for /d %%D in ("%ProgramFiles%\Python3*") do if exist "%%D\python.exe" set "PY=%%D\python.exe"
if not defined PY for /f "delims=" %%P in ('where python 2^>nul') do (
  if not defined PY ( "%%P" --version >nul 2>&1 && set "PY=%%P" )
)
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Launcher\py.exe" (
  for /f "delims=" %%P in ('"%LOCALAPPDATA%\Programs\Python\Launcher\py.exe" -3 -c "import sys;print(sys.executable)"') do set "PY=%%P"
)
if not defined PY (
  echo.
  echo  Python was not found. Install Python 3.12+ from https://www.python.org/downloads/
  echo  and tick "Add python.exe to PATH" in the installer.
  echo.
  pause
  exit /b 1
)
echo Using Python: "%PY%"
"%PY%" --version

REM ---- install the three packages (slow only the first time)
echo Installing / checking packages (first time takes 1-2 minutes) ...
"%PY%" -m pip install --user -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo.
  echo  Package install failed. Check the internet connection and run again.
  pause
  exit /b 1
)

REM ---- pick a free port (8501 is often taken by another Streamlit app, which then opens instead)
set "PORT="
for /f %%P in ('powershell -NoProfile -Command "$p=8510; while (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) { $p++ }; $p"') do set "PORT=%%P"
if not defined PORT set "PORT=8510"

REM ---- open the browser a few seconds after the server starts
start "" cmd /c "timeout /t 8 >nul & start http://localhost:%PORT%"
echo.
echo  The app opens at http://localhost:%PORT%  (keep this window open; close it to stop the app)
echo.
"%PY%" -m streamlit run app.py --server.port %PORT% --server.headless true --browser.gatherUsageStats false
echo.
echo  The app stopped. If you see an error above, send a screenshot of this window.
pause
