@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python 3.11 or newer was not found.
  echo Install Python from an offline installer, then run this file again.
  pause
  exit /b 1
)
py -3 app\server.py
if errorlevel 1 (
  echo.
  echo Local AI Studio stopped with an error.
  pause
)
