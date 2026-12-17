@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher was not found.
  echo Python 3.13 must be installed.
  pause
  exit /b 1
)
py -3.13 -c "import sys; sys.exit(0 if sys.version_info[:2] == (3,13) else 1)"
if errorlevel 1 (
  echo Python 3.13 is required. The application will not use another Python version.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Project environment is not installed yet.
  echo Run install_scratch.bat first, then run this file again.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3,13) else 1)"
if errorlevel 1 (
  echo The project .venv uses a different Python version.
  echo Delete only the project .venv folder and run install_scratch.bat again.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" app\server.py
if errorlevel 1 (
  echo.
  echo Local AI Studio stopped with an error.
  pause
)
