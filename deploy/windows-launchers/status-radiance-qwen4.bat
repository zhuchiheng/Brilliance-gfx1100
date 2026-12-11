@echo off
rem ============================================================================
rem  Status of the Radiance + Qwen4 server
rem
rem  Usage:  status-radiance-qwen4.bat
rem ============================================================================
setlocal EnableDelayedExpansion

set "HOME_DIR=%~dp0"
if "%HOME_DIR:~-1%"=="\" set "HOME_DIR=%HOME_DIR:~0,-1%"
set "PIDFILE=%HOME_DIR%\radiance.pid"
set "LOG=%HOME_DIR%\radiance.log"

echo ============================================================================
echo  Radiance + Qwen4-35B-A3B Uncensored IQ4R-V4
echo ============================================================================

set "PID="
if exist "%PIDFILE%" (
  for /f "usebackq delims=" %%p in ("%PIDFILE%") do set "PID=%%p"
)

if defined PID (
  tasklist /fi "pid eq !PID!" 2>nul | findstr /i "radiance.exe" >nul
  if errorlevel 1 set "PID="
)
if not defined PID (
  for /f "tokens=2 delims=," %%p in ('tasklist /fi "imagename eq radiance.exe" /fo csv /nh 2^>nul') do set "PID=%%~p"
)

if not defined PID (
  echo   process : NOT RUNNING
  echo.
  echo   Start with: start-radiance-qwen4.bat
  echo.
  endlocal
  exit /b 1
)

echo   process : running, PID !PID!

rem Memory the process holds (working set) and its start time.
powershell -NoProfile -Command ^
  "$p = Get-Process -Id !PID! -ErrorAction SilentlyContinue; if ($p) { Write-Host ('  working : ' + [math]::Round($p.WorkingSet64/1GB,2) + ' GiB'); Write-Host ('  since   : ' + $p.StartTime.ToString('yyyy-MM-dd HH:mm:ss')) }"

rem Card memory. The top LUID is the discrete card when the server is up.
powershell -NoProfile -Command ^
  "try { $s = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop; $top = $s.CounterSamples | Sort-Object CookedValue -Descending | Select-Object -First 1; Write-Host ('  VRAM    : ' + [math]::Round($top.CookedValue/1GB,2) + ' GiB dedicated') } catch { }"

echo.
echo   API:
powershell -NoProfile -Command ^
  "$ports = @(8099, 8080); $hit = $false; foreach ($pt in $ports) { try { $m = (Invoke-WebRequest -Uri ('http://127.0.0.1:' + $pt + '/v1/models') -UseBasicParsing -TimeoutSec 4).Content | ConvertFrom-Json; $d = $m.data[0]; Write-Host ('    http://127.0.0.1:' + $pt + '/v1  OK'); Write-Host ('      model   : ' + $d.id); Write-Host ('      context : ' + $d.max_model_len + ' tokens'); Write-Host ('      state   : ' + $d.state); Write-Host ('      VRAM    : ' + [math]::Round($d.vram_bytes_per_card/1GB,2) + ' GiB'); $hit = $true; break } catch { } }; if (-not $hit) { Write-Host '    not answering on 8099 or 8080 (still loading?)' }"

echo.
echo   Log: %LOG%
powershell -NoProfile -Command "if (Test-Path -LiteralPath '%LOG%') { Write-Host '   last lines:'; Get-Content -LiteralPath '%LOG%' -Tail 5 | ForEach-Object { Write-Host ('     ' + $_) } } else { Write-Host '   (no log yet)' }"

echo.
echo   Stop with: stop-radiance-qwen4.bat
echo.
endlocal
exit /b 0
