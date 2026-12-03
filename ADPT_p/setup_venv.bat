@echo off
REM Windows virtual environment setup for ADPT (Astrodynamics & Propulsion Trade-Study).
REM Usage:
REM   setup_venv.bat                 -> Core install (Analytic + Excel + UI + charts)
REM   setup_venv.bat --with-basilisk -> Full install including Basilisk 3-DOF simulator

setlocal
cd /d "%~dp0"

set WITH_BSK=0
if "%~1"=="--with-basilisk" set WITH_BSK=1

if not exist ".venv" (
    echo [ADPT setup] Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [error] Failed to create .venv. Make sure Python 3.10-3.12 is installed and on PATH.
        pause
        exit /b 1
    )
)

echo [ADPT setup] Upgrading pip...
.venv\Scripts\python.exe -m pip install --upgrade pip

if "%WITH_BSK%"=="1" (
    echo [ADPT setup] Installing core dependencies + Basilisk ^(bsk^)...
    .venv\Scripts\pip.exe install -r requirements-basilisk.txt
) else (
    echo [ADPT setup] Installing core dependencies ^(Analytic mode^)...
    .venv\Scripts\pip.exe install -r requirements.txt
)

echo.
echo [ADPT setup] Complete!
echo [ADPT setup] To run tests: set PYTHONPATH=. ^&^& .venv\Scripts\pytest.exe -v tests\
pause
