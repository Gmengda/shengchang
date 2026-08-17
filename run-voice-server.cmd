@echo off
setlocal
cd /d "%~dp0"
set "NODE_EXE="
for /f "delims=" %%N in ('where node.exe 2^>nul') do if not defined NODE_EXE set "NODE_EXE=%%N"
if not defined NODE_EXE if exist "D:\AI\node.exe" set "NODE_EXE=D:\AI\node.exe"
if not defined NODE_EXE exit /b 1
if not exist "%~dp0.data" mkdir "%~dp0.data"
call :rotate "%~dp0.data\server.log"
call :rotate "%~dp0.data\server.err.log"
"%NODE_EXE%" "%~dp0server.js" 1>>"%~dp0.data\server.log" 2>>"%~dp0.data\server.err.log"
exit /b %errorlevel%

:rotate
rem 单个日志超过 5 MB 时滚动为 .old，保留最近一代历史
if not exist "%~1" exit /b 0
if %~z1 leq 5242880 exit /b 0
del "%~1.old" >nul 2>nul
ren "%~1" "%~nx1.old"
exit /b 0
