@echo off
cd /d "%~dp0"
echo Starting Face Tracker...
.venv\Scripts\python.exe face_tracker.py
pause
