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
py -3 -m pip install --no-index --find-links="%CD%\offline_packages" torch
if errorlevel 1 (
  echo Installation failed. Check matching PyTorch and dependency wheel files.
  pause
  exit /b 1
)
echo PyTorch installation completed.
pause
