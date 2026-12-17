@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher not found.
  echo Install Python 3.11 x64 from https://www.python.org/downloads/windows/
  pause
  exit /b 1
)
py -3.11 -c "import sys, struct; sys.exit(0 if sys.version_info[:2] == (3,11) and struct.calcsize('P') == 8 else 1)"
if errorlevel 1 (
  echo Python 3.11 x64 is required for this setup.
  echo Install Python 3.11 x64 from https://www.python.org/downloads/windows/
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating an isolated Python environment...
  py -3.11 -m venv .venv
  if errorlevel 1 goto failed
)
echo Updating pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
echo Installing CPU-only PyTorch for Scratch training...
".venv\Scripts\python.exe" -m pip install "torch>=2.4,<3" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
echo.
echo PyTorch installation completed. Start the app with run.bat.
pause
exit /b 0
:failed
echo.
echo Installation failed. Check internet access and Python 3.11 x64.
pause
exit /b 1
