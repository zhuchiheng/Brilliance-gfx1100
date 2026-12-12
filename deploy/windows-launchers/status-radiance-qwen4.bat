@echo off
rem ============================================================================
rem  Live status of the Radiance + Qwen4 server
rem
rem  Usage:  status-radiance-qwen4.bat [interval-seconds]
rem
rem  Ctrl+C stops the viewer. The engine keeps running -- nothing here
rem  signals it, only reads.
rem
rem  One snapshot and exit:  set ONCE=1   (before calling, for scripts)
rem ============================================================================
setlocal EnableDelayedExpansion

set "HOME_DIR=%~dp0"
if "%HOME_DIR:~-1%"=="\" set "HOME_DIR=%HOME_DIR:~0,-1%"
set "PIDFILE=%HOME_DIR%\radiance.pid"
set "LOG=%HOME_DIR%\radiance.log"
set "VIEW=%HOME_DIR%\radiance_status_view.ps1"

if not exist "%VIEW%" (
  echo [error] radiance_status_view.ps1 is missing beside this script.
  exit /b 1
)

set "INTERVAL=%~1"
if not defined INTERVAL set "INTERVAL=2"
rem A non-numeric argument would make the wait spin; reject it.
echo %INTERVAL%| findstr /r "^[0-9][0-9]*$" >nul || set "INTERVAL=2"

title Radiance status

:loop
rem One line per refresh, appended in place. No cls: the window does not flash,
rem and earlier samples stay visible so a trend can be read off the screen.
powershell -NoProfile -ExecutionPolicy Bypass -File "%VIEW%" -PidFile "%PIDFILE%" -LogFile "%LOG%" -Interval %INTERVAL% -OneLine

if defined ONCE goto done

rem timeout fails when stdin is redirected; ping is the fallback.
timeout /t %INTERVAL% /nobreak >nul 2>&1
if errorlevel 1 ping -n %INTERVAL% 127.0.0.1 >nul 2>&1
goto loop

:done
echo.
echo   The engine is still running. Stop it with: stop-radiance-qwen4.bat
endlocal
