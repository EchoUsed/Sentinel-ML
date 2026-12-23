@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo SENTINEL ML - Automated Reproduction
echo ==========================================
echo.

if not exist ".venv\Scripts\python.exe" (
    py -m venv .venv
    if errorlevel 1 goto error
)

set "PYTHON=.venv\Scripts\python.exe"

echo [1/9] Installing dependencies
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto error
echo.

echo [2/9] Checking dependencies
"%PYTHON%" -m pip check
if errorlevel 1 goto error
echo.

echo [3/9] Dataset analysis
"%PYTHON%" inspect_dataset.py
if errorlevel 1 goto error
echo.

echo [4/9] Training V1
"%PYTHON%" train_v1.py
if errorlevel 1 goto error
echo.

echo [5/9] Demonstration
"%PYTHON%" demo_v1.py
if errorlevel 1 goto error
echo.

echo [6/9] Evaluating modified dataset
"%PYTHON%" eval_modified_v1.py
if errorlevel 1 goto error
echo.

echo [7/9] Training and evaluating temporal V2
"%PYTHON%" train_v2_temporelle.py
if errorlevel 1 goto error
echo.

echo [8/9] Generating dashboard and figures
"%PYTHON%" Sentinel_ML_Graphiques\sentinel_ml\generer_visuels.py --data data
if errorlevel 1 goto error
echo.

echo [9/9] Evaluating simple threshold baseline
"%PYTHON%" comparer_regle.py
if errorlevel 1 goto error
echo.

echo ==========================================
echo REPRODUCTION COMPLETED SUCCESSFULLY
echo ==========================================

exit /b 0

:error
echo ==========================================
echo ERROR - Reproduction failed.
echo ==========================================
exit /b 1