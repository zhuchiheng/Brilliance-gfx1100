@echo off
rem ============================================================================
rem  Radiance (Brilliance 0.4.3 = upstream 2.8.0) + Qwen4-35B-A3B Uncensored
rem  IQ4R-V4 on the RX 7900 XTX, gfx1100, Windows 11
rem
rem  Serves an OpenAI-compatible API on http://127.0.0.1:8099/v1
rem
rem  Usage:  start-radiance-qwen4.bat [port] [effort] [detach]
rem            port    8099 by default
rem            effort  none|minimal|low|high|xhigh, low by default
rem                    (not medium: the chat template has no such level)
rem            detach  start with no console window and return at once
rem                    (for scripts; the default keeps this window)
rem  Stop:   Ctrl+C in this window, or stop-radiance-qwen4.bat
rem  Status: status-radiance-qwen4.bat
rem
rem  Examples:
rem    start-radiance-qwen4.bat                8099, low
rem    start-radiance-qwen4.bat 8099 none      no thinking at all
rem    start-radiance-qwen4.bat 8099 xhigh     the container's own default
rem
rem  The default keeps the engine in this window (Ctrl+C stops it). Pass `detach`
rem  for the old no-console start; see the start section below for why scripts
rem  must use it.
rem
rem  ---------------------------------------------------------------------------
rem  This is the Windows-native build. Brilliance ships gfx1201 (RDNA4) only;
rem  making it serve gfx1100 took seven source changes, recorded in
rem  D:\software\_brilliance_probe\README-gfx1100.md (and its zh-CN twin, mirrored
rem  on github.com/zhuchiheng/Brilliance-gfx1100). The two that matter at run time:
rem
rem    - libr3d's rad_plugin_open() read /sys/class/kfd/kfd/topology/nodes to
rem      decide whether a gfx11 card exists. Windows has no KFD topology, so it
rem      declined every machine and no architecture plugin could claim qwen4exp.
rem      It now returns OK on Windows and lets the loader's target_covers decide.
rem
rem    - MSVC 14.50's headers do not pull <algorithm> in transitively, so the
rem      avx kernels failed to find std::max/std::fill_n. Declared in
rem      libavx/avx_common.h.
rem
rem  ---------------------------------------------------------------------------
rem  What this machine needed, all measured 2026-12-11:
rem
rem    - HIP_VISIBLE_DEVICES=0 IS REQUIRED. HIP sees the 780M iGPU beside the
rem      discrete card; Windows divides its pinned-memory budget across every
rem      device it sees, so with both visible this process may pin 3.58 GiB and
rem      300K will not start (the KV mirror alone wants 3.25 GiB). Hiding the
rem      iGPU makes it 6.88 GiB and 400K loads. The desktop keeps running on the
rem      780M: the variable only changes what HIP enumerates, not WDDM.
rem
rem    - ngram-warm: false IS REQUIRED. The PLE n-gram table is 19.07 GiB; reading
rem      it into the OS file cache at load exhausts this machine's 27.8 GB and
rem      startup stops with "memory-low". The table stays on disk instead.
rem
rem    - Speculation runs at ceiling 3 with draft-window adaptive: the YAML's
rem      num-speculative-tokens 3 is a CEILING; the engine picks 1..3 per sequence
rem      from measured acceptance (watch /stats draft_ceiling move). History:
rem      depth 1 was the original advice because lcz.me/topic/3716 saw tool-call
rem      garbage at depth 2 on 2.6.0 -- that does not reproduce on 2.8.0 (10/10
rem      clean here) and a repeat-measured sweep put 3 ahead.
rem
rem    - draft-hybrid: on (YAML). Prompt-copy verification beside the MTP head;
rem      every official qwen4 profile ships it and we lacked it until 2026-12-11.
rem      Measured: code +5.4%, prose +15.4% decode at 16K prompts.
rem
rem    - checkpoint-dtype: f16 (YAML). Halves each linear-state snapshot
rem      (62.04 -> 33.02 MiB): checkpoint pins 1.94 -> 1.03 GiB, total GPUpin
rem      6.47 -> 5.54, decode +6% on top. Prefix hits unchanged (0.38 s).
rem
rem    - kv-cache-dtype: i8. bf16 caps the context near 125K on a 24 GB card, and
rem      i4r/i6r constrain block_size=4 while Qwen4 uses RAD_KV_BLOCK=16.
rem      kv-resident 65536 is the right ring: 131072 will not boot (the KV pool
rem      starves the expert plane ~0.45 GiB), and the host-pool workaround came
rem      back neutral-to-negative for 1 GiB more RAM. A/B table in README-gfx1100.md.
rem
rem    - checkpoint-slots: 32 (the YAML sets it). Qwen4 is 30 linear-attention
rem      layers plus 10 full ones, so without a linear-state snapshot a prefix hit
rem      still re-prefills from the start. Measured: the same 65K prompt twice
rem      gives TTFT 15.09 s then 0.31 s (cache_n 67,584) -- 48x. Costs 1.03 GiB of
rem      pinned host memory (f16). Never leave it on auto: on Qwen4 auto can pick
rem      320 slots / 19.8 GiB, which trips KFD evicting GPU queues and stalls decode.
rem
rem    - prefix-cache-mib is deliberately absent. It is the DRAM tier for demoted
rem      prefix blocks, and a streamed KV group has no such tier: kv-host-tokens
rem      411648 makes the KV rows their own pinned host mirror addressed by block
rem      id, so nothing can be demoted. The engine says so and turns it off:
rem        "a streamed KV group has no host cache: --prefix-cache-mib ... is off"
rem      Prefix caching itself still works -- that is checkpoint-slots' doing.
rem      Also: host-pool-mib is a MODEL-level key; in the memory: block the engine
rem      refuses to start.
rem
rem  ---------------------------------------------------------------------------
rem  Two Windows-eGPU accounting facts (measured 2026-12-11), relevant whenever
rem  this script restarts the server or runs something big beside it:
rem
rem    - COMMIT: every GB of VRAM carries ~1 GB of host-side commit through the
rem      WDDM shadow -- invisible in process private bytes (radiance private ~7
rem      GB; system commit 48.7 GB against the 51.8 GB ceiling = RAM 27.8 +
rem      pagefile 24). A pagefile smaller than the model's ~22 GB of VRAM means
rem      the service cannot start at all.
rem
rem    - PARKING: driver 32.0.23033.1002 (TheRock#7221) copies idle VRAM into
rem      host RAM -- Available went 7.7 -> 0.8 GB after ~1.5 h idle with the
rem      service up. Fixed in Adrenalin 26.9.2+; until updated, the scheduled
rem      task "RadianceKeepAlive" (1-token request every 5 min) holds it off.
rem      Benchmarks across an idle spell measure the park, not the engine: warm
rem      first, run back to back.
rem
rem  Measured on this build (400K config, cold cache, temperature 0, final config):
rem    load 13.1-13.4 s, VRAM 21.95 GiB, GPUpin 5.54 GiB
rem    16K prompt decode: code 176.9 / prose 222.3 tok/s (median of three)
rem    63.6K prompt: prefill 4,503-4,590 tok/s, TTFT 13.9-15.1 s, decode 150-164
rem    (the 63.6K row predates draft-hybrid; the 16K rows are the current truth)
rem ============================================================================
setlocal EnableDelayedExpansion

set "HOME_DIR=%~dp0"
if "%HOME_DIR:~-1%"=="\" set "HOME_DIR=%HOME_DIR:~0,-1%"

set "ENGINE=D:\software\_brilliance_probe\build-win\hip\bin\radiance.exe"
set "RAD_HOME=D:\software\_brilliance_probe\build-win\hip\radiance_home"
set "MODEL=D:\software\models\qwen4-unc\qwen4-35b-a3b-uncensored-iq4r-v4.rad"
set "NGRAM=D:\software\models\qwen4-unc\ngram"
set "CFG=%HOME_DIR%\qwen4-unc.radiance.yaml"
set "LOG=%HOME_DIR%\radiance.log"
set "ERRLOG=%HOME_DIR%\radiance.err.log"
set "PIDFILE=%HOME_DIR%\radiance.pid"

rem Port: argument wins, else 8099. The YAML carries 8099; overriding here
rem rewrites it so the two never disagree.
set "PORT=%~1"
if not defined PORT set "PORT=8099"

rem Foreground by default: the engine runs as this script's child, its log
rem streams into this window, and Ctrl+C stops it. A window opened by
rem double-click therefore stays put until the server does.
rem
rem `detach` as the third argument (or RADIANCE_DETACH=1) asks for the old
rem detached start instead. The benchmark scripts pass it, because they
rem redirect this script's output and a detached engine must not inherit
rem those handles -- see the start section for the 612 s measurement.
set "FG=1"
if /i "%~3"=="detach" set "FG="
if /i "%~3"=="fg" set "FG=1"
if defined RADIANCE_DETACH set "FG="
if defined RADIANCE_FG set "FG=1"

rem ---------------------------------------------------------------------------
rem  Thinking depth. Second argument, or RADIANCE_EFFORT in the environment.
rem
rem  The container advertises none|minimal|low|high|xhigh -- NOT medium: the value
rem  goes to the chat template verbatim, and this template has no medium level, so
rem  a request asking for it is refused with 400. Measured on this card, "What is
rem  17*23?":
rem
rem    none    0 chars of reasoning   13 tokens total   0.3 s
rem    low    35 chars                72 tokens         0.4 s
rem    xhigh  121 chars              116 tokens         0.7 s
rem
rem  xhigh is the container's own default, and on a short task it can spend the
rem  whole budget inside <think> and answer nothing, so "low" is set here.
rem  This is only the default for requests that do not name one; a client that
rem  sends reasoning_effort overrides it. reasoning-effort-map in the YAML can
rem  translate a client's level (e.g. high=xhigh) before the template sees it.
rem ---------------------------------------------------------------------------
set "REASONING_EFFORT=%~2"
if not defined REASONING_EFFORT set "REASONING_EFFORT=%RADIANCE_EFFORT%"
if not defined REASONING_EFFORT set "REASONING_EFFORT=low"

rem Validate with PowerShell: findstr /x with /c: groups proved unreliable here
rem (it rejected a valid "low"), and this keeps the comparison case-insensitive
rem and exact.
set "EFFORT_OK="
for /f "usebackq delims=" %%v in (`powershell -NoProfile -Command "if ('none','minimal','low','high','xhigh' -contains '%REASONING_EFFORT%'.ToLower()) { 'yes' }"`) do set "EFFORT_OK=%%v"
if not defined EFFORT_OK (
  echo [error] reasoning effort "%REASONING_EFFORT%" is not one this container has.
  echo         Use one of: none minimal low high xhigh
  echo         ^(medium is NOT valid here -- the chat template has no such level^)
  exit /b 1
)

rem The engine takes settings only from the YAML, so the effort is written into
rem it -- under the model, which is the level reasoning-effort belongs to (next
rem to min-p and the other sampler defaults). Done by _seteffort.ps1 rather than
rem inline: the YAML carries UTF-8 Chinese comments and a nested PowerShell
rem one-liner inside cmd mangles them. The script replaces the key in place when
rem present and inserts it when not, so repeated starts do not accumulate lines.
powershell -NoProfile -ExecutionPolicy Bypass -File "%HOME_DIR%\_seteffort.ps1" -Cfg "%CFG%" -Effort "%REASONING_EFFORT%"
if errorlevel 1 (
  echo [error] could not write reasoning-effort into %CFG%
  exit /b 1
)

rem ---------------------------------------------------------------------------
rem  Preflight. Fail loudly rather than let the engine stop 50 s into a load.
rem ---------------------------------------------------------------------------
if not exist "%ENGINE%" (
  echo [error] engine not built: %ENGINE%
  echo         build it: powershell -ExecutionPolicy Bypass -File D:\software\_brilliance_probe\win\build.ps1 -Flavor hip
  exit /b 1
)
if not exist "%RAD_HOME%\kernels\libr3d.dll" (
  echo [error] libr3d.dll missing under %RAD_HOME%\kernels
  echo         rebuild: ... build.ps1 -Flavor hip -Target libr3d
  exit /b 1
)
if not exist "%RAD_HOME%\architectures\qwen4exp_fp8.dll" (
  echo [error] qwen4exp_fp8.dll missing under %RAD_HOME%\architectures
  echo         rebuild: ... build.ps1 -Flavor hip -Target qwen4exp_fp8
  exit /b 1
)
if not exist "%MODEL%" (
  echo [error] model container missing: %MODEL%
  exit /b 1
)
if not exist "%CFG%" (
  echo [error] config missing: %CFG%
  exit /b 1
)
if not exist "%NGRAM%" mkdir "%NGRAM%" 2>nul

rem ---------------------------------------------------------------------------
rem  Memory guard. This box runs close to two ceilings at once: free RAM (the
rem  KV mirror + checkpoints + the driver's park habit) and the commit ceiling
rem  (every GB of VRAM arrives with a ~GB WDDM shadow). Warn, do not block:
rem  the engine itself may still fit, and a hard stop here would be worse than
rem  a startup that says why it failed. (wmic is gone from this Windows build;
rem  the check goes through PowerShell/CIM.)
rem ---------------------------------------------------------------------------
for /f "usebackq tokens=2,3" %%a in (`powershell -NoProfile -Command "$o=Get-CimInstance Win32_OperatingSystem; $av=[math]::Round($o.FreePhysicalMemory/1MB,1); $cl=[math]::Round($o.TotalVirtualMemorySize/1MB,1); $cc=[math]::Round((Get-Counter '\Memory\Committed Bytes' -ErrorAction SilentlyContinue).CounterSamples[0].CookedValue/1GB,1); if ($av -lt 3 -or ($cl-$cc) -lt 4) { Write-Output ('low {0} {1}' -f $av, [math]::Round($cl-$cc,1)) }" 2^>nul`) do (
  echo [warn] memory tight: %%a GB RAM free, %%b GB commit headroom.
  echo        Close large apps before starting; if startup stops with
  echo        "out of memory", free RAM or raise the pagefile.
)

rem Already serving?
set "RUNPID="
for /f "tokens=2 delims=," %%p in ('tasklist /fi "imagename eq radiance.exe" /fo csv /nh 2^>nul') do set "RUNPID=%%~p"
if defined RUNPID (
  echo [error] radiance.exe is already running, PID !RUNPID!
  echo         stop it first: stop-radiance-qwen4.bat
  exit /b 1
)

rem Port override, if one was given.
if not "%PORT%"=="8099" (
  echo [note] overriding port to %PORT% ^(config says 8099^)
  powershell -NoProfile -Command ^
    "(Get-Content -LiteralPath '%CFG%' -Raw) -replace 'port: 8099', 'port: %PORT%' | Set-Content -LiteralPath '%CFG%' -Encoding UTF8"
  if errorlevel 1 ( echo [error] could not rewrite the port in %CFG% & exit /b 1 )
)

rem ---------------------------------------------------------------------------
rem  Environment. These reach the engine because Start-Process below inherits
rem  this cmd's environment.
rem ---------------------------------------------------------------------------
rem Hide the 780M iGPU: it halves the pinned-memory budget (see the header).
set "HIP_VISIBLE_DEVICES=0"
rem xp shim (docs-xp-shim-plan.md): KV staging overlaps compute. 256K TTFT 87.4 -> 67.0 s, 128K 35.3 -> 26.5 s, byte-identical outputs. Set to 0 to disable.
set "BRILLIANCE_KVPIPE=1"
rem depth-2 stage stripes: i8 250K 67.0->61.8s (+7.3%), 370K 125.3->117.8s (+6.0%). i4r
rem (half-size stage) pays ~half that VRAM and should gain more -- enable after the i4r fix.
set "BRILLIANCE_KVDEPTH=4"

rem ---------------------------------------------------------------------------
rem  CPU power envelope. On AC this pins the processor's MINIMUM and MAXIMUM to
rem  100% for as long as the server runs; every exit path puts the minimum back to
rem  5% so an idle machine clocks down again. stop-radiance-qwen4.bat does the
rem  same, because a detached start leaves the engine running after this file
rem  returns. On battery nothing is touched: 100% drains the pack, and the engine
rem  is not usable at that clock anyway.
rem
rem  Why it matters (README-gfx1100.md, "check the power plan first"): 2129 ops of
rem  a 400K decode run on libavx -- the CPU -- and kv_resolve alone is 16.6% of it,
rem  one thread that follows the core clock. Measured here, 400K chat decode:
rem  balanced 100.82 tok/s median against high performance 260.68, 2.47x, a margin
rem  no kernel change in this repository has matched. The scheme itself is switched
rem  too, since its PCIe and disk power settings matter beside the CPU floor.
rem ---------------------------------------------------------------------------
set "AC=0"
set "PWRMSG=battery, CPU throttle untouched"
for /f "usebackq delims=" %%a in (`powershell -NoProfile -Command "$b=Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue; if ($b -and ($b.BatteryStatus -eq 1 -or $b.BatteryStatus -eq 4 -or $b.BatteryStatus -eq 5)) { 'dc' } else { 'ac' }"`) do set "ACSTATE=%%a"
if /i "!ACSTATE!"=="ac" (
  set "AC=1"
  powercfg /setactive SCHEME_MIN >nul 2>&1
  powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMIN 100 >nul 2>&1
  powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMAX 100 >nul 2>&1
  powercfg /setactive SCHEME_CURRENT >nul 2>&1
  set "PWRMSG=AC, CPU pinned to 100%%-100%%, high performance"
)

echo ============================================================================
echo  Radiance + Qwen4-35B-A3B Uncensored IQ4R-V4
echo ============================================================================
echo   engine   : %ENGINE%
echo   config   : %CFG%
echo   port     : %PORT%
echo   iGPU     : hidden ^(HIP_VISIBLE_DEVICES=0^)
echo   power    : !PWRMSG!
echo   log      : %LOG%
echo ============================================================================
echo.
echo Starting... the first load takes about 13 s (40 GB container from D:,
echo   of which ~11 s is the ngram table's disk read).
echo.

rem ---------------------------------------------------------------------------
rem  Start, following RustingStrata's launcher: hand the engine straight to
rem  `start`, with no cmd wrapper, so it gets its own console and returns at once.
rem
rem  The three earlier attempts and why each failed:
rem
rem    "start /b cmd /c ..."        the child stays in this console's job object
rem                                 and dies the moment the script returns.
rem    Start-Process -Redirect...   blocks until the process exits, because the
rem                                 redirection must close first.
rem    start "t" /min cmd /c "..>"  returns at once, but leaves a minimised cmd
rem                                 window titled "radiance-qwen4" on screen.
rem
rem  The cost of this form is that the engine's stdout has nowhere to go: it has
rem  no --log-file option, so there is no startup log to read afterwards. What
rem  replaces it:
rem
rem    - the server's own state, which is richer than the log line:
rem        curl http://127.0.0.1:8099/v1/models     (state, VRAM, load seconds)
rem        curl http://127.0.0.1:8099/diagnostics  (every option, every finding)
rem    - %LOG%, a short record this script writes itself: when it started, the
rem      pid, the model, the VRAM and the load time, plus the reason on failure.
rem
rem  To get the engine's own output for a debugging session, run the engine by
rem  hand in a console instead of through this script:
rem    set HIP_VISIBLE_DEVICES=0
rem    "%ENGINE%" --config "%CFG%"
rem
rem  NOTE: the engine takes no settings on the command line -- only --config.
rem  Passing --reasoning-effort there makes it print "radiance takes its settings
rem  from a YAML file" and exit. The effort is written into the YAML by this
rem  script instead (see the effort block above).
rem
rem  ONE MORE THING, learned the hard way: the engine must not INHERIT this
rem  script's handles. Every form of `start` passes the caller's handles down, so
rem  when someone runs `start-radiance-qwen4.bat > out.txt` -- a benchmark harness
rem  does exactly that -- the engine keeps out.txt open for as long as it serves,
rem  and the caller's redirect does not complete until the server stops. `>nul`
rem  inside does not help: it changes the child's stdout, but the inherited handle
rem  is still in the process's handle table.
rem
rem  Measured: a sweep whose work finished in 32 s took 612 s to return, because
rem  the harness waited 580 s for a handle the server was holding.
rem
rem  PowerShell's Start-Process creates the process without inheriting handles
rem  (CreateProcess with bInheritHandles false), which detaches it properly.
rem  -WindowStyle Hidden keeps the console out of sight. Note it must NOT be given
rem  -RedirectStandardOutput/-RedirectStandardError: those make the call wait for
rem  the child to exit, which is the trap the earlier attempt fell into.
rem ---------------------------------------------------------------------------
del "%PIDFILE%" 2>nul

rem  Foreground: the engine IS this process, so its log streams into this window
rem  and Ctrl+C stops it. The benchmark scripts ask for `detach` instead, since
rem  they redirect this output -- see the note above about inherited handles.
if defined FG (
  echo [fg] running in this window -- Ctrl+C stops the server.
  echo.
  rem The pid file still names the engine, so status/stop keep working.
  rem %ENGINE% runs under this cmd, so its pid is the child cmd finds; write
  rem nothing here and let stop-radiance-qwen4.bat fall back to its tasklist scan.
  set "HIP_VISIBLE_DEVICES=0"
  "%ENGINE%" --config "%CFG%"
  set "RC=!ERRORLEVEL!"
  echo.
  echo [fg] the engine exited with code !RC!.
  call :restore_power
  del "%PIDFILE%" 2>nul
  rem Keep a double-clicked window open so the message above can be read.
  echo.
  pause
  endlocal
  exit /b !RC!
)

for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command ^
  "$env:HIP_VISIBLE_DEVICES='0'; $p = Start-Process -FilePath '%ENGINE%' -ArgumentList '--config','\"%CFG%\"' -WindowStyle Hidden -PassThru; $p.Id"`) do set "NEWPID=%%p"

if not defined NEWPID (
  echo [error] could not start the engine.
  call :restore_power
  exit /b 1
)
> "%PIDFILE%" echo %NEWPID%
echo [ok] radiance.exe started, PID %NEWPID% (no console window)

rem ---------------------------------------------------------------------------
rem  Wait for /v1/models to answer. 180 s covers a cold 40 GB load plus margin.
rem ---------------------------------------------------------------------------
echo Waiting for the model to finish loading...
set "WAITED=0"
:waitapi
powershell -NoProfile -Command "Start-Sleep -Seconds 3"
set /a WAITED+=3

rem The process can die during a load (OOM, bad config). Say so at once rather
rem than let the 180 s timeout hide it.
tasklist /fi "pid eq %NEWPID%" 2>nul | findstr /i "radiance.exe" >nul
if errorlevel 1 (
  echo.
  echo [error] radiance.exe exited during startup.
  echo         It ran without a console, so it left no output. Reproduce it in the
  echo         foreground to see why:
  echo           set HIP_VISIBLE_DEVICES=0
  echo           "%ENGINE%" --config "%CFG%"
  call :restore_power
  del "%PIDFILE%" 2>nul
  exit /b 1
)

powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:%PORT%/v1/models' -UseBasicParsing -TimeoutSec 5; exit 0 } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 goto ready
if %WAITED% GEQ 180 (
  echo.
  echo [error] the API did not answer within 180 s.
  echo         The process is still alive but not serving. Check its state:
  echo           curl http://127.0.0.1:%PORT%/v1/models
  echo         Or reproduce it in the foreground:
  echo           set HIP_VISIBLE_DEVICES=0
  echo           "%ENGINE%" --config "%CFG%"
  call :restore_power
  exit /b 1
)
goto waitapi

:ready
echo.
echo ============================================================================
echo  Ready:  http://127.0.0.1:%PORT%/v1
echo ============================================================================

rem Write the record this script keeps in place of the engine's console output.
powershell -NoProfile -Command ^
  "$lines = @(); $lines += ('started   ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')); $lines += ('pid       ' + %NEWPID%); $lines += ('config    ' + '%CFG%'); try { $d = ((Invoke-WebRequest -Uri 'http://127.0.0.1:%PORT%/v1/models' -UseBasicParsing -TimeoutSec 5).Content | ConvertFrom-Json).data[0]; $lines += ('model     ' + $d.id); $lines += ('context   ' + $d.max_model_len + ' tokens'); $lines += ('VRAM      ' + [math]::Round($d.vram_bytes_per_card/1GB,2) + ' GiB'); $lines += ('loaded    ' + [math]::Round($d.load_seconds,1) + ' s'); Write-Host ('  model   : ' + $d.id); Write-Host ('  context : ' + $d.max_model_len + ' tokens'); Write-Host ('  VRAM    : ' + [math]::Round($d.vram_bytes_per_card/1GB,2) + ' GiB'); Write-Host ('  loaded  : ' + [math]::Round($d.load_seconds,1) + ' s'); Write-Host ('  thinking: ' + '%REASONING_EFFORT%') } catch { }; $lines | Set-Content -LiteralPath '%LOG%' -Encoding UTF8"

echo.
echo  Stop with:  stop-radiance-qwen4.bat
echo  Record:     %LOG%
echo  State:      curl http://127.0.0.1:%PORT%/v1/models
echo  Details:    curl http://127.0.0.1:%PORT%/diagnostics
echo.
endlocal
rem No pause here: only the detached path reaches this point, and it is the one
rem scripts use -- a keypress prompt would hang them. The foreground branch
rem above keeps its own window open.
exit /b 0
rem ---------------------------------------------------------------------------
rem  Put the processor's minimum back to 5% so an idle machine clocks down. The
rem  maximum stays at 100%: that is what the high-performance scheme carries
rem  anyway, and only the floor was pinned for the server's sake. Called from
rem  every exit path, and mirrored in stop-radiance-qwen4.bat for the detached
rem  start, where this file returns while the engine keeps running.
rem ---------------------------------------------------------------------------
:restore_power
if "!AC!"=="1" (
  powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMIN 5 >nul 2>&1
  powercfg /setactive SCHEME_CURRENT >nul 2>&1
  echo [power] CPU minimum restored to 5%%
)
exit /b 0
