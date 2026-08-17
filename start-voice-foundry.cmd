@echo off
setlocal
cd /d "%~dp0"
set "NODE_EXE="
for /f "delims=" %%N in ('where node.exe 2^>nul') do if not defined NODE_EXE set "NODE_EXE=%%N"
if not defined NODE_EXE if exist "D:\AI\node.exe" set "NODE_EXE=D:\AI\node.exe"
if not defined NODE_EXE (
  echo Node.js was not found. Install Node.js 18 or newer, then run this file again.
  pause
  exit /b 1
)
curl.exe -sS -m 2 http://127.0.0.1:4181/api/status >nul 2>nul
if not errorlevel 1 goto open_browser
start "Voice Foundry Server" /min "%~dp0run-voice-server.cmd"
for /l %%I in (1,1,30) do (
  curl.exe -sS -m 2 http://127.0.0.1:4181/api/status >nul 2>nul
  if not errorlevel 1 goto open_browser
  ping.exe 127.0.0.1 -n 2 -w 1000 >nul
)
:open_browser
start "" "http://localhost:4181/"
endlocal
