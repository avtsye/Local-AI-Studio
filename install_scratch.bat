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
    echo Recreating the project environment with Python 3.13...
    rmdir /s /q ".venv"
  )
)
if exist ".venv\pyvenv.cfg" (
  findstr /i /c:"include-system-site-packages = true" ".venv\pyvenv.cfg" >nul
  if errorlevel 1 (
    echo Recreating the environment so it can use globally installed packages...
    rmdir /s /q ".venv"
  )
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating environment with access to packages already installed in Python 3.13...
  py -3.13 -m venv --system-site-packages .venv
  if errorlevel 1 goto failed
)
echo Checking CPU-only PyTorch. A compatible installed version will be reused.
".venv\Scripts\python.exe" -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
echo.
echo Setup completed. Existing compatible global packages were reused.
echo Start the app with run.bat.
pause
exit /b 0
:failed
echo.
echo Installation failed. Check internet access and the Python 3.13 x64 installation.
pause
exit /b 1
