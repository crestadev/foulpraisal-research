@echo off
rem Starts the local Foulpraisal Research Lab service (http://127.0.0.1:8765). Localhost only.
rem Requires: Python with the lab environment on PYTHONPATH (see lab/requirements.txt) and FOULPRAISAL_ORIGINAL_AI.
setlocal
set LAB=%~dp0
if "%FOULPRAISAL_ORIGINAL_AI%"=="" (
  echo Set FOULPRAISAL_ORIGINAL_AI to the ai directory of the read-only original application.
  exit /b 1
)
if "%PYTHONPATH%"=="" set PYTHONPATH=%LAB%..\.venv\demo
set PYTHONDONTWRITEBYTECODE=1
cd /d %LAB%
python -m service.api
