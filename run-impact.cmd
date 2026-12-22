@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\osu_replay_ml"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B -m osu_replay_ml.live --checkpoint work/gru-large-impact.pt %*
) else (
    set "PYTHONPATH=%CD%\.deps;%CD%\osu_replay_ml"
    python -B -m osu_replay_ml.live --checkpoint work/gru-large-impact.pt %*
)
