@echo off
REM Double-click to start the AI Virtual Mouse.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m gesture_mouse.app
) else if exist "..\.venv\Scripts\python.exe" (
    "..\.venv\Scripts\python.exe" -m gesture_mouse.app
) else (
    python -m gesture_mouse.app
)
if errorlevel 1 pause
