@echo off
setlocal
cd /d "%~dp0"
echo Stopping Voice Foundry ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$root='%~dp0'; $self=(Get-CimInstance Win32_Process -Filter ('ProcessId=' + $PID)).ParentProcessId; $all=Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($root) -and $_.ProcessId -ne $PID -and $_.ProcessId -ne $self }; $count=0; foreach($name in @('node.exe','python.exe')){ foreach($p in ($all | Where-Object { $_.Name -eq $name })){ Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue; $count++ } }; foreach($p in ($all | Where-Object { $_.Name -eq 'cmd.exe' -and $_.CommandLine -match 'run-voice-server' })){ Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue; $count++ }; Start-Sleep -Milliseconds 800; $busy=@(); foreach($port in 4181,4182){ if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { $busy += $port } }; if($busy.Count -gt 0){ Write-Host ('WARN: some ports are still in use: ' + ($busy -join ', ')); exit 1 } else { Write-Host ('OK: stopped ' + $count + ' process(es). Ports 4181/4182 are free.'); exit 0 }"
exit /b %errorlevel%
