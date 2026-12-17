@echo off
setlocal
cd /d "%~dp0"
if not exist "offline_packages" (
  echo offline_packages folder not found.
  pause
  exit /b 1
)
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher not found.
  pause
  exit /b 1
)
echo Installing only from offline_packages. No internet access will be used.
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m pip install --no-index --find-links="%CD%\offline_packages" -r requirements-offline.txt
) else (
  py -3.11 -m pip install --no-index --find-links="%CD%\offline_packages" -r requirements-offline.txt
)
if errorlevel 1 (
  echo Installation failed. Check matching Windows Python 3.11 x64 wheel files for every package in requirements-offline.txt.
  pause
  exit /b 1
)
echo Offline training and Transformers runtime installation completed.
pause
