@echo off
setlocal
title Sclera and Iris Segmentation (Team 37)
REM One-click launcher: starts the web app and opens http://127.0.0.1:8000 in the browser.
REM Extra options are passed through, e.g.  run_app.bat --port 8001   or   run_app.bat --no-browser
cd /d "%~dp0"

REM Use the validation-selected close-up robustness model for this launcher.
set "CVPRO_CKPT=%~dp0runs\robustness_20261208\mixed\seed0\best.pt"
if not exist "%CVPRO_CKPT%" (
    echo The updated model checkpoint is missing:
    echo "%CVPRO_CKPT%"
    pause
    exit /b 1
)

python --version >nul 2>nul
if errorlevel 1 (
    echo Python was not found on PATH. Install Python 3.10+ and try again.
    pause
    exit /b 1
)

echo Starting the app... the browser opens when the model has loaded. Close this window to stop the server.
echo Model: updated close-up model ^(experimental^).
echo Check the predicted mask before interpreting colour measurements.
echo.
python app\server.py %*

REM Only keep the window open if the server stopped with an error, so the message can be read.
if errorlevel 1 (
    echo.
    echo The app exited with an error. See the message above.
    pause
)
