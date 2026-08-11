@echo off
setlocal EnableExtensions
set "HERE=%~dp0"
set "ROOT=%HERE%..\..\"
set "PY=%ROOT%.tools\gpt-python\python.exe"

"%PY%" "%HERE%prepare_sovits.py" features --min-free-vram 4500
exit /b %errorlevel%
