@echo off
title ISL Translator Demo
echo ====================================================
echo Starting Real-Time Indian Sign Language Translator
echo ====================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Error: .venv virtual environment not found!
    pause
    exit /b 1
)

if not exist "model\isl_model.pkl" (
    echo Warning: Trained model 'model\isl_model.pkl' not found.
    echo Please train a model first using: python train_model.py
    pause
    exit /b 1
)

echo Launching live camera feed (English + Kannada | Threshold 55%)...
echo Shortcuts: [SPACE/S] Speak | [H] Setup Specs | [L] Language | [-/+] Sensitivity
".venv\Scripts\python.exe" live_translate.py --model model\isl_model.pkl --min-conf 0.55 --need 6
pause
