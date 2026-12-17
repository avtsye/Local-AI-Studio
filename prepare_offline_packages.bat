@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher was not found. Install Python 3.13 x64 first.
  pause
  exit /b 1
)
py -3.13 -c "import sys, struct; sys.exit(0 if sys.version_info[:2] == (3,13) and struct.calcsize('P') == 8 else 1)"
if errorlevel 1 (
  echo Python 3.13 x64 is required.
  pause
  exit /b 1
)
if not exist "offline_packages" mkdir "offline_packages"
echo Downloading CPU-only PyTorch wheels...
py -3.13 -m pip download "torch>=2.6,<3" --no-deps --index-url https://download.pytorch.org/whl/cpu --dest offline_packages
if errorlevel 1 goto failed
echo Downloading PyTorch runtime dependencies...
py -3.13 -m pip download filelock typing-extensions sympy networkx jinja2 fsspec --dest offline_packages
if errorlevel 1 goto failed
echo Downloading Transformers, Accelerate, Safetensors, PEFT and dependencies from PyPI...
py -3.13 -m pip download "transformers>=4.49,<5" "accelerate>=1.2,<2" "safetensors>=0.5,<1" "peft>=0.14,<1" --dest offline_packages
if errorlevel 1 goto failed
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0create_offline_manifest.ps1"
if errorlevel 1 goto failed
echo.
echo Offline wheelhouse prepared in offline_packages with SHA-256 manifest.
echo Copy the complete project folder and offline_packages to the offline computer.
echo Then run install_offline.bat there.
pause
exit /b 0
:failed
echo.
echo Download failed. Check the internet connection and retry.
pause
exit /b 1
