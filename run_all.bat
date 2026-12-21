@echo off
setlocal
cd /d "%~dp0"

echo ====================================
echo SENTINEL ML - Automated Reproduction
echo ====================================

if not exist ".venv\Scripts\python.exe" (
    py -m venv .venv
    if errorlevel 1 goto error
)

set "PYTHON=.venv\Scripts\python.exe"

echo [1/8] Installing dependencies
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto error

echo [2/8] Checking dependencies
"%PYTHON%" -m pip check
if errorlevel 1 goto error

echo [3/8] Dataset analysis
"%PYTHON%" inspect_dataset.py
if errorlevel 1 goto error

echo [4/8] Training V1
"%PYTHON%" train_v1.py
if errorlevel 1 goto error

echo [5/8] Demonstration
"%PYTHON%" demo_v1.py
if errorlevel 1 goto error

echo [6/8] Evaluating modified dataset
"%PYTHON%" eval_modified_v1.py
if errorlevel 1 goto error

echo [7/8] Training and evaluating temporal V2
"%PYTHON%" train_v2_temporelle.py
if errorlevel 1 goto error

echo [8/8] Generating dashboard and figures
"%PYTHON%" Sentinel_ML_Graphiques\sentinel_ml\generer_visuels.py --data data
if errorlevel 1 goto error

echo ====================================
echo REPRODUCTION COMPLETED SUCCESSFULLY
echo ====================================

exit /b 0

:error
echo ERROR - Reproduction failed.
exit /b 1