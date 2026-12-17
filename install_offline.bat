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
if not exist ".venv\Scripts\python.exe" (
  echo Creating Python 3.13 environment...
  py -3.13 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3,13) else 1)"
if errorlevel 1 (
  echo The existing .venv was created with another Python version.
  echo Delete the project .venv folder and run this installer again.
  pause
  exit /b 1
)
echo Installing only from offline_packages. No internet access will be used.
".venv\Scripts\python.exe" -m pip install --no-index --find-links="%CD%\offline_packages" -r requirements-offline.txt
if errorlevel 1 goto failed
echo Offline installation completed for Python 3.13.
pause
exit /b 0
:failed
echo.
echo Installation failed. Check that offline_packages contains Python 3.13 x64 wheels and all dependencies.
pause
exit /b 1
