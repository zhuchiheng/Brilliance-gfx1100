#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: serve.ps1's card probe and tools\stop-server.ps1 start a radiance that carries the
  internet zone mark from a hidden PowerShell without stalling (issue #22). No card is used and the
  HIP runtime is never loaded.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt):
    powershell -File win\tests\zone_mark_launch_test.ps1
  A package unpacked with Explorer from a downloaded ZIP has every file marked as from the internet
  (a Zone.Identifier stream, ZoneId=3). Both scripts start radiance through the shell (Start-Process
  with no redirection), and the shell's zone check opens "Open File - Security Warning" for such a
  file. In a PowerShell started hidden, as the validation kit starts serve.ps1 (Start-Process
  -WindowStyle Hidden, output to files), that dialog is created hidden too and the script waits on it
  forever: in issue #22 serve.ps1 printed its settings line and nothing more, and radiance never ran.

  Here the stand-ins (.cmd files, which the shell's zone check covers as it does an .exe) carry that
  mark, and each script runs in a hidden PowerShell with its output redirected to files:
    the probe   serve.ps1 -Bus 3 with BRILLIANCE_SERVE_TEST_HIP_PROBE naming a marked stand-in that
                answers as radiance --list-cards: the launch gets past the cards
    the stop    stop-server.ps1 -Exe naming a marked stand-in for radiance --send-ctrl-break, aimed at
                a process that ends by itself: the script finishes
  A run that has not finished within its limit is a failure. Its PowerShell (a script host waiting on
  a hidden dialog, with no GPU and no HIP runtime loaded) is ended here so that ctest returns. -Root
  points the test at another tree's win\ folder, to show the stall on a launcher without the fix.
  Exit 0 when every check holds, 77 when the file system keeps no zone mark, 1 otherwise.
#>
param([string]$Root = (Join-Path $PSScriptRoot '..'))
$ErrorActionPreference = 'Stop'
$serve = (Resolve-Path (Join-Path $Root 'serve.ps1')).Path
$stopper = (Resolve-Path (Join-Path $Root 'tools\stop-server.ps1')).Path
$psExe = Join-Path $PSHOME 'powershell.exe'
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
function Mark([string]$file) {
  Set-Content -LiteralPath $file -Stream Zone.Identifier -Value "[ZoneTransfer]`r`nZoneId=3`r`nHostUrl=https://github.com/`r`n"
}

# A script in a hidden PowerShell, its output to files, as the validation kit's Invoke-Step runs it.
# The environment is this process's (Start-Process with redirection starts it directly, not through
# the shell). Returns its output, exit code and seconds, or Stuck when it did not finish in $limitS.
function Run-Hidden([string[]]$a, [hashtable]$envSet, [int]$limitS, [string]$name) {
  $saved = @{}
  foreach ($k in $envSet.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $envSet[$k]) }
  $log = Join-Path $tmp "$name.log"
  $quoted = @($a | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } })
  $sw = [Diagnostics.Stopwatch]::StartNew()
  try {
    $p = Start-Process -FilePath $psExe -ArgumentList (@('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File') + $quoted) `
         -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.stderr"
    $null = $p.Handle
  } finally {
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  }
  $stuck = -not $p.WaitForExit($limitS * 1000)
  if ($stuck) {
    # A script host waiting on a hidden dialog (no GPU, no HIP runtime: the stand-ins are .cmd files
    # that never started). Ended so the test returns; its stand-in children are listed for the report.
    $kids = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" -ErrorAction SilentlyContinue | ForEach-Object { "$($_.Name) $($_.ProcessId)" })
    Write-Host "  ${name}: still running after $limitS s (powershell $($p.Id); children: $($kids -join ', ')); ending that script host"
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    $null = $p.WaitForExit(10000)
  }
  $out = ''
  foreach ($f in $log, "$log.stderr") { if (Test-Path -LiteralPath $f) { $out += [IO.File]::ReadAllText($f) + ' ' } }
  return [pscustomobject]@{ Out = ($out -replace '\s+', ' '); Rc = $(if ($stuck) { $null } else { $p.ExitCode }); S = $sw.Elapsed.TotalSeconds; Stuck = $stuck }
}
function Has([string]$text, [string]$part) { return $text.Contains($part) }

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("brl-zone-mark-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
$probeTemp = Join-Path $tmp 'temp'
New-Item -ItemType Directory $probeTemp | Out-Null
$target = $null
try {
  # The zone mark needs NTFS streams; a temp folder elsewhere cannot carry it.
  $probe = Join-Path $tmp 'answers.cmd'
  [IO.File]::WriteAllText($probe, (@(
    '@echo off',
    'if not "%~1"=="--list-cards" exit /b 2',
    '> "%~3.part" echo count 1',
    '>> "%~3.part" echo device 0 0000:03:00.0 0',
    'move /y "%~3.part" "%~3" >nul',
    'exit /b 0') -join "`r`n") + "`r`n")
  try { Mark $probe } catch { Write-Host "zone_mark_launch_test: skipped, $tmp keeps no Zone.Identifier stream ($($_.Exception.Message))"; exit 77 }
  $marked = @(Get-Item -LiteralPath $probe -Stream * | Where-Object Stream -eq 'Zone.Identifier').Count -eq 1
  Check $marked "the stand-in probe carries the internet zone mark"

  $yaml = Join-Path $tmp 'probe.yaml'
  [IO.File]::WriteAllText($yaml, "server:`n  host: 127.0.0.1`n  port: 18379`nmodels:`n  a:`n    model: C:/nonexistent/a.rad`n")
  $stub = Join-Path $tmp 'radiance.cmd'
  [IO.File]::WriteAllText($stub, "@echo mask=%HIP_VISIBLE_DEVICES%`r`n@exit /b 0`r`n")

  # ======================================================================= the probe
  $envSet = @{ BRILLIANCE_SERVE_TEST_HIP_PROBE = $probe; BRILLIANCE_SERVE_TEST_DEVICES = $null; HIP_VISIBLE_DEVICES = $null
               BRILLIANCE_SERVE_HIP_TIMEOUT_S = '60'; SEE_MASK_NOZONECHECKS = $null; BRILLIANCE_NO_UPDATE_CHECK = '1'
               BRILLIANCE_SERVER_HOST = $null; BRILLIANCE_SERVER_PORT = $null; BRILLIANCE_SERVER_API_KEY = $null
               TEMP = $probeTemp; TMP = $probeTemp }
  $r = Run-Hidden @($serve, $yaml, '-Exe', $stub, '-Bus', '3', '-NoPrompt') $envSet 120 'serve'
  Write-Host "  the probe: serve.ps1 $(if ($r.Stuck) { 'stalled' } else { "returned after $([math]::Round($r.S, 1)) s, exit $($r.Rc)" })"
  Check (-not $r.Stuck) "serve.ps1 in a hidden PowerShell gets past a marked probe (issue #22):`n$($r.Out)"
  Check ($r.Rc -eq 0 -and (Has $r.Out 'mask=0') -and ($r.Out -match 'selected PCI bus 3 \(0x03\), HIP ordinal 0')) "-Bus 3 maps through the marked probe's answer:`n$($r.Out)"
  Check (-not (Has $r.Out 'SEE_MASK_NOZONECHECKS')) "the zone setting is not passed on to radiance's environment:`n$($r.Out)"

  # ======================================================================= the stop
  $sender = Join-Path $tmp 'sender.cmd'
  # radiance --send-ctrl-break: with no process id it exits 1 (usage), which is how stop-server.ps1
  # recognises a radiance that takes it; with one it reports the Ctrl-Break sent (0).
  [IO.File]::WriteAllText($sender, "@echo off`r`nif `"%~2`"==`"`" exit /b 1`r`nexit /b 0`r`n")
  Mark $sender
  # The process to stop ends by itself after about 15 s (it is told nothing: the stand-in sends no
  # Ctrl-Break), so stop-server.ps1 sees it leave. It must still be running when stop-server.ps1
  # starts, which comes after a hidden powershell.exe start: one already gone is "not running" and
  # never sent to (3 s were not always enough beside other work). -WaitS 60 covers its life.
  $target = Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\cmd.exe') -ArgumentList '/d /c ping -n 16 127.0.0.1 >nul' -WindowStyle Hidden -PassThru
  $r = Run-Hidden @($stopper, '-ProcessId', "$($target.Id)", '-Exe', $sender, '-WaitS', '60') @{ SEE_MASK_NOZONECHECKS = $null } 120 'stop'
  Write-Host "  the stop: stop-server.ps1 $(if ($r.Stuck) { 'stalled' } else { "returned after $([math]::Round($r.S, 1)) s, exit $($r.Rc)" })"
  Check (-not $r.Stuck) "stop-server.ps1 in a hidden PowerShell gets past a marked radiance (issue #22):`n$($r.Out)"
  Check ($r.Rc -eq 0 -and (Has $r.Out "stop: Ctrl-Break to $($target.Id)'s console")) "stop-server.ps1 sends through the marked radiance and sees the process leave:`n$($r.Out)"
} finally {
  if ($target) { $null = $target.WaitForExit(30000) }
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host "zone_mark_launch_test: $($script:checks - $script:failed) of $($script:checks) checks hold"
if ($script:failed) { exit 1 }
exit 0
