@echo off
rem Foulpraisal Research Lab launcher. Serves http://127.0.0.1:8765/ on this computer only.
rem
rem   start.cmd                              uses the Python found as described below
rem   start.cmd "C:\path\to\python.exe"      uses this Python
rem
rem Python is taken from, in this order: the argument, FOULPRAISAL_PYTHON, ..\.venv\Scripts\python.exe, the py launcher, python on PATH.
rem Settings (environment variables):
rem   FOULPRAISAL_ORIGINAL_AI   the "ai" folder of the original Foulpraisal application (model weights). Needed to analyse videos.
rem   FOULPRAISAL_PYTHON        a Python 3.10+ interpreter
rem   FOULPRAISAL_SITE          a folder of installed packages (pip install --target). Default: ..\.venv\demo when it exists.
rem   FOULPRAISAL_PORT, FOULPRAISAL_HOST, FOULPRAISAL_MAX_UPLOAD_MB, FOULPRAISAL_LAB_DATA   optional
setlocal EnableExtensions DisableDelayedExpansion
set "LAB=%~dp0"
set "PY="
set "PYARGS="
if not "%~1"=="" set "PY=%~1"
if not defined PY if defined FOULPRAISAL_PYTHON set "PY=%FOULPRAISAL_PYTHON%"
if not defined PY if exist "%LAB%..\.venv\Scripts\python.exe" set "PY=%LAB%..\.venv\Scripts\python.exe"
if defined PY goto check_python
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY=py"
if defined PY set "PYARGS=-3"
if defined PY goto check_python
rem The Microsoft Store placeholder named python.exe fails this test, so it is not mistaken for Python.
python -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY=python"
if defined PY goto check_python
echo.
echo [start] Cannot start: no Python interpreter was found.
echo         Install Python 3.10 or newer, or tell the launcher where yours is:
echo           Command Prompt:  set FOULPRAISAL_PYTHON=C:\path\to\python.exe
echo           PowerShell:      $env:FOULPRAISAL_PYTHON = "C:\path\to\python.exe"
echo         or pass it as an argument:  start.cmd "C:\path\to\python.exe"
exit /b 2

:check_python
"%PY%" %PYARGS% -c "import sys" >nul 2>&1
if not errorlevel 1 goto run
echo.
echo [start] Cannot start: this Python could not be run:
echo           "%PY%"
echo         Check the path given in FOULPRAISAL_PYTHON or as the argument.
exit /b 2

:run
if defined FOULPRAISAL_SITE set "PYTHONPATH=%FOULPRAISAL_SITE%;%PYTHONPATH%"
if not defined FOULPRAISAL_SITE if not defined PYTHONPATH if exist "%LAB%..\.venv\demo" set "PYTHONPATH=%LAB%..\.venv\demo"
set PYTHONDONTWRITEBYTECODE=1
cd /d "%LAB%"
"%PY%" %PYARGS% -m service.preflight
if errorlevel 1 exit /b 1
"%PY%" %PYARGS% -m service.api
exit /b %errorlevel%
