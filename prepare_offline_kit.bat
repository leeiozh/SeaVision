@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PY_EXE="
set "PY_ARGS="

REM 1. Prefer Windows Python Launcher (3.8 64-bit, then any Python 3)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.8-64 -c "import sys" >nul 2>&1
    if !errorlevel!==0 (
        set "PY_EXE=py"
        set "PY_ARGS=-3.8-64"
        goto :found_py
    )
    py -3 -c "import sys" >nul 2>&1
    if !errorlevel!==0 (
        set "PY_EXE=py"
        set "PY_ARGS=-3"
        goto :found_py
    )
)

REM 2. Check standard Python 3.8 install locations
for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python38\python.exe"
    "C:\Python38\python.exe"
    "C:\Program Files\Python38\python.exe"
) do (
    if exist "%%~P" (
        "%%~P" -c "import sys" >nul 2>&1
        if !errorlevel!==0 (
            set "PY_EXE=%%~P"
            goto :found_py
        )
    )
)

REM 3. Fall back to python on PATH (skipping Windows Store stub)
python -c "import sys" >nul 2>&1
if %errorlevel%==0 (
    set "PY_EXE=python"
    goto :found_py
)

echo ERROR: Python not found on PATH.
echo Install Python 3.8.10 x64 or any Python 3 with pip, then retry.
pause
exit /b 1

:found_py
echo Using Python: "%PY_EXE%" %PY_ARGS%
"%PY_EXE%" %PY_ARGS% scripts\prepare_offline_kit.py --with-python-installer %*
set "RC=%errorlevel%"
if not "%RC%"=="0" goto :fail

echo.
echo OFFLINE KIT READY.
pause
exit /b 0

:fail
echo.
echo FAILED - exit code %RC%.
pause
exit /b %RC%
