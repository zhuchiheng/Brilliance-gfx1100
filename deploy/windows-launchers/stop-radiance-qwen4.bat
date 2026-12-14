@echo off
rem ============================================================================
rem  Stop the Radiance + Qwen4 server started by start-radiance-qwen4.bat
rem
rem  Usage:  stop-radiance-qwen4.bat [/force]
rem
rem  A normal stop asks the process to exit, so Radiance can release the pinned
rem  host memory and the KV host mirror in order. Windows then reclaims the
rem  20 GiB of VRAM the card held. /force kills it outright, which is fine but
rem  leaves the pinned pages to the OS to clean up on its own schedule.
rem ============================================================================
setlocal EnableDelayedExpansion

set "HOME_DIR=%~dp0"
if "%HOME_DIR:~-1%"=="\" set "HOME_DIR=%HOME_DIR:~0,-1%"
set "PIDFILE=%HOME_DIR%\radiance.pid"
set "LOG=%HOME_DIR%\radiance.log"

set "FORCE=0"
if /i "%~1"=="/force" set "FORCE=1"

rem ---------------------------------------------------------------------------
rem  Find the process: the pid file first, tasklist as a fallback.
rem ---------------------------------------------------------------------------
set "PID="
if exist "%PIDFILE%" (
  for /f "usebackq delims=" %%p in ("%PIDFILE%") do set "PID=%%p"
)

if defined PID (
  tasklist /fi "pid eq !PID!" 2>nul | findstr /i "radiance.exe" >nul
  if errorlevel 1 set "PID="
)
if not defined PID (
  for /f "tokens=2 delims=," %%p in ('tasklist /fi "imagename eq radiance.exe" /fo csv /nh 2^>nul') do (
    set "PID=%%~p"
  )
)

if not defined PID (
  echo [note] radiance.exe is not running.
  call :restore_power
  del "%PIDFILE%" 2>nul
  exit /b 0
)

echo [ok] found radiance.exe, PID !PID!

rem ---------------------------------------------------------------------------
rem  Terminate. taskkill without /f posts WM_CLOSE, which a console program with
rem  no message loop never sees -- measured: it sat for the full 30 s and had to
rem  be forced anyway. The engine keeps no state that a graceful exit would
rem  flush (the KV host mirror and the pinned pages are released by the OS on
rem  process death; measured 23.84 GiB of VRAM free and 0 pinned immediately
rem  after a /f kill), so a short grace period then a force is both fast and
rem  safe. /t takes the spawned cmd wrapper with it.
rem ---------------------------------------------------------------------------
echo Stopping...
if "%FORCE%"=="1" goto doforce
echo   grace period 5 s...
taskkill /pid %PID% /t >nul 2>&1
powershell -NoProfile -Command "Start-Sleep -Seconds 5"
tasklist /fi "pid eq %PID%" 2>nul | findstr /i "radiance.exe" >nul
if errorlevel 1 goto stopped

:doforce
echo   forcing...
taskkill /pid %PID% /t /f >nul 2>&1
powershell -NoProfile -Command "Start-Sleep -Seconds 2"

tasklist /fi "pid eq %PID%" 2>nul | findstr /i "radiance.exe" >nul
if not errorlevel 1 (
  echo [error] could not stop PID %PID%
  exit /b 1
)

:stopped
del "%PIDFILE%" 2>nul
echo [ok] stopped.
call :restore_power

rem ---------------------------------------------------------------------------
rem  Report what the card holds now, so a stale allocation is obvious.
rem ---------------------------------------------------------------------------
powershell -NoProfile -Command "Start-Sleep -Seconds 2"
powershell -NoProfile -Command ^
  "$p = Get-Process -Name radiance -ErrorAction SilentlyContinue; if ($p) { Write-Host '[warn] radiance.exe still present' } else { Write-Host '[ok] radiance.exe gone' }; try { $s = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop; $top = $s.CounterSamples | Sort-Object CookedValue -Descending | Select-Object -First 1; Write-Host ('     card still holds ' + [math]::Round($top.CookedValue/1GB,2) + ' GiB (dedicated)') } catch { }"

echo.
echo Restart with: start-radiance-qwen4.bat
echo.
endlocal
exit /b 0
rem ---------------------------------------------------------------------------
rem  Release the CPU floor start-radiance-qwen4.bat pinned while the server ran:
rem  back to 5%, so an idle machine clocks down again. A detached start returns
rem  while the engine keeps running, so this file is the only place that sees its
rem  end. Harmless when the start script found itself on battery and pinned
rem  nothing -- it writes the same value the scheme already carries.
rem ---------------------------------------------------------------------------
:restore_power
powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMIN 5 >nul 2>&1
powercfg /setactive SCHEME_CURRENT >nul 2>&1
echo [power] CPU minimum restored to 5%%
exit /b 0
