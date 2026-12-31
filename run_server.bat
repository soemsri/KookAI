@echo off
title KookAI Workspace Chat Server
cd /d "%~dp0"
echo Starting KookAI Workspace Chat Server...

if not exist "venv\Scripts\python.exe" (
  echo Creating Python virtual environment...
  py -3 -m venv venv 2>nul
  if errorlevel 1 python -m venv venv
  if errorlevel 1 (
    echo Python 3.10+ is required but was not found.
    pause
    exit /b 1
  )
)

rem If a background KookAI main.py is already listening on 8080, stop its tree cleanly so this console can take over without [Errno 10048].
powershell -NoProfile -Command "$conns = Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue; if ($conns) { foreach ($procId in ($conns | Select-Object -ExpandProperty OwningProcess -Unique)) { $p = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $procId) -ErrorAction SilentlyContinue; if ($p -and $p.CommandLine -match 'main\.py') { Write-Host ('[Restart] Stopping existing background KookAI server on port 8080 (PID ' + $procId + ')...'); Start-Process -FilePath 'taskkill.exe' -ArgumentList ('/F','/T','/PID',$procId) -WindowStyle Hidden -Wait } else { Write-Host ('[Error] Port 8080 is already in use by non-KookAI process PID ' + $procId + ' (' + $p.Name + ').'); exit 1 } }; for ($i = 0; $i -lt 25; $i++) { if (-not (Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue)) { break }; Start-Sleep -Milliseconds 200 } }; exit 0"
if errorlevel 1 (
  pause
  exit /b 1
)

rem main.py installs missing Python and CLI requirements on first launch.
"venv\Scripts\python.exe" main.py
pause
