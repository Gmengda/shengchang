@echo off
setlocal EnableExtensions
set "HERE=%~dp0"
set "ROOT=%HERE%..\..\"
set "PY=%ROOT%.tools\gpt-python\python.exe"

"%PY%" "%HERE%prepare_sovits.py" dataset --source "D:\桌面\女射手座.mp3"
exit /b %errorlevel%
