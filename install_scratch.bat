@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher was not found.
  echo Python 3.13 x64 must be installed.
  pause
  exit /b 1
)
py -3.13 -c "import sys, struct; sys.exit(0 if sys.version_info[:2] == (3,13) and struct.calcsize('P') == 8 else 1)"
if errorlevel 1 (
  echo Python 3.13 x64 is required. This installer will not install another Python version.
  pause
  exit /b 1
)
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3,13) else 1)"
  if errorlevel 1 (
    echo The existing .venv was created with another Python version.
    echo Delete only the project .venv folder, then run this installer again.
    pause
    exit /b 1
  )
) else (
  echo Creating an isolated Python 3.13 environment...
  py -3.13 -m venv .venv
  if errorlevel 1 goto failed
)
echo Updating pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
echo Installing CPU-only PyTorch compatible with Python 3.13...
".venv\Scripts\python.exe" -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
echo.
echo Python 3.13 and PyTorch setup completed. Start the app with run.bat.
pause
exit /b 0
:failed
echo.
echo Installation failed. Check internet access and the Python 3.13 x64 installation.
pause
exit /b 1
