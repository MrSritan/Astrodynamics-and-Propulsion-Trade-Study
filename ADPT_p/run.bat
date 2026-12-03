@echo off
REM Launch ADPT (Astrodynamics & Propulsion Trade-Study) on Windows.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [error] Virtual environment .venv not found. Run setup_venv.bat first.
    pause
    exit /b 1
)

if "%PORT%"=="" set PORT=5000
echo [ADPT] Starting Astrodynamics ^& Propulsion Trade-Study server...
echo [ADPT] Local interface: http://127.0.0.1:%PORT% ^(Ctrl+C to stop^)
.venv\Scripts\python.exe app.py %*
pause
