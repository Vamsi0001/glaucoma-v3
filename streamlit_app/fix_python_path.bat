@echo off
title Add Python to PATH (current user only)
REM Adds the per-user Python 3 folder and its Scripts folder to YOUR user PATH (no admin needed).
set "PYDIR="
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do if exist "%%D\python.exe" set "PYDIR=%%D"
if not defined PYDIR (
  echo Python was not found in %LOCALAPPDATA%\Programs\Python
  pause
  exit /b 1
)
echo Adding to your user PATH:
echo   %PYDIR%
echo   %PYDIR%\Scripts
powershell -NoProfile -Command ^
  "$p=[Environment]::GetEnvironmentVariable('Path','User'); if(-not $p){$p=''};" ^
  "$add=@('%PYDIR%','%PYDIR%\Scripts') | Where-Object { ($p -split ';') -notcontains $_ };" ^
  "if($add){ [Environment]::SetEnvironmentVariable('Path', (($p.TrimEnd(';'),($add -join ';')) -join ';').TrimStart(';'), 'User'); 'PATH updated.' } else { 'Already in PATH.' }"
echo.
echo Done. Close and reopen any terminal windows, then type:  python --version
pause
