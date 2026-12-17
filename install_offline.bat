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
  echo Python Launcher not found.
  pause
  exit /b 1
)
py -3.13 -c "import sys, struct; sys.exit(0 if sys.version_info[:2] == (3,13) and struct.calcsize('P') == 8 else 1)"
if errorlevel 1 (
  echo Python 3.13 x64 is required. No other Python version will be installed.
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
echo Verifying SHA-256 checksums for offline_packages...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0verify_offline_packages.ps1"
if errorlevel 1 goto failed
echo Installing only missing or incompatible packages from offline_packages.
echo Compatible globally installed packages will be reused.
".venv\Scripts\python.exe" -m pip install --no-index --find-links="%CD%\offline_packages" -r requirements-offline.txt
if errorlevel 1 goto failed
echo Offline installation completed. Existing compatible packages were reused.
pause
exit /b 0
:failed
echo.
echo Installation failed. Check that offline_packages contains Python 3.13 x64 wheels for missing packages and dependencies.
pause
exit /b 1
