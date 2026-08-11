@echo off
setlocal EnableExtensions
set "HERE=%~dp0"
set "ROOT=%HERE%..\..\"
set "PY=%ROOT%.tools\gpt-python\python.exe"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
"%PY%" "%HERE%prepare_sovits.py" train --config "%HERE%train_config.json" --min-free-vram 5000
exit /b %errorlevel%
