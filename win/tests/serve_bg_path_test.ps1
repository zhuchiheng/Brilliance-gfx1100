#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: win\tools\serve-bg.ps1 refuses a bin, profile or log path that holds '!' or '%' before it
  starts anything (cmd /v:on would expand it and the server would not start). No card is used.
.DESCRIPTION
  A CPU stand-in is copied to <folder>\bin\radiance.exe: Windows' whoami.exe, which would exit at once
  if it were ever started. Each case checks the exit code 2, the plain refusal line (the one
  win\dashboard\load_failures.py maps for the Desktop), that no log was written and that no radiance.exe
  ran from the folder. A folder without '!' or '%' and with no radiance.exe is the control: serve-bg gets
  past the check there, cmd finds nothing to run, and serve-bg reports that radiance did not start (exit
  1, not the refusal). Nothing named radiance.exe ever runs.
  Exit 0 when every check holds, 1 otherwise.
.EXAMPLE
  powershell -File win\tests\serve_bg_path_test.ps1
#>
$ErrorActionPreference = 'Stop'
$bg = (Resolve-Path (Join-Path $PSScriptRoot '..\tools\serve-bg.ps1')).Path
$base = if ($env:RAD_TEST_TMPDIR) { $env:RAD_TEST_TMPDIR } else { [IO.Path]::GetTempPath() }
$root = Join-Path $base ("serve-bg-path-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
function New-Package([string]$name) {
  $dir = Join-Path $root $name
  New-Item -ItemType Directory -Force -Path (Join-Path $dir 'bin'), (Join-Path $dir 'profiles') | Out-Null
  Copy-Item -LiteralPath "$env:SystemRoot\System32\whoami.exe" -Destination (Join-Path $dir 'bin\radiance.exe')
  [IO.File]::WriteAllText((Join-Path $dir 'profiles\p.yaml'), "model: none`n")
  return $dir
}
function Invoke-Bg([string]$dir, [string]$log) {
  $shell = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
  $ErrorActionPreference = 'Continue'
  $out = & $shell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $bg -Bin (Join-Path $dir 'bin') `
    -Config (Join-Path $dir 'profiles\p.yaml') -Log $log 2>&1 | ForEach-Object { "$_" }
  $code = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  return @{ Code = $code; Out = ($out -join "`n") }
}
try {
  $refusal = "serve-bg: stopped: Brilliance can't start from a folder whose path contains ! or %"
  foreach ($name in 'Brilliance!', 'Brilliance%TEMP%', 'Bril%liance') {
    $dir = New-Package $name
    $log = Join-Path $dir 'logs\serve.log'
    $r = Invoke-Bg $dir $log
    Check ($r.Code -eq 2) "${name}: exit 2 (got $($r.Code); $($r.Out))"
    Check ($r.Out -like "*$refusal*Move or rename the folder.*") "${name}: the refusal line ($($r.Out))"
    Check (-not (Test-Path -LiteralPath $log)) "${name}: no log written"
    Check (-not (Test-Path -LiteralPath (Join-Path $dir 'logs'))) "${name}: no log folder made"
    $ran = @(Get-CimInstance Win32_Process -Filter "Name='radiance.exe'" -ErrorAction SilentlyContinue |
      Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($dir, [StringComparison]::OrdinalIgnoreCase) })
    Check ($ran.Count -eq 0) "${name}: no radiance.exe started"
  }
  # A plain package folder, with only the log path holding '!': refused the same way.
  $plain = New-Package 'Brilliance'
  $r = Invoke-Bg $plain (Join-Path $root 'logs!\serve.log')
  Check ($r.Code -eq 2 -and $r.Out -like "*$refusal*") "log path with '!': refused ($($r.Code); $($r.Out))"
  # The control: no '!' or '%' anywhere, so the check passes and serve-bg goes on to its start; with the
  # stand-in removed, cmd has nothing to run and serve-bg says radiance did not start.
  Remove-Item -LiteralPath (Join-Path $plain 'bin\radiance.exe')
  $log = Join-Path $plain 'logs\serve.log'
  $r = Invoke-Bg $plain $log
  Check ($r.Code -ne 2 -and $r.Out -notlike "*$refusal*") "plain folder: not refused ($($r.Code); $($r.Out))"
  Check ($r.Out -like '*radiance did not start*') "plain folder: serve-bg went on to the start ($($r.Out))"
  Check (Test-Path -LiteralPath $log) "plain folder: the start's log was written"
} finally {
  # Give the control's cmd a moment to append its exit line before the folder goes.
  Start-Sleep -Milliseconds 500
  Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue
}
if ($script:failed) { Write-Host "serve_bg_path_test: $($script:failed) of $($script:checks) checks failed"; exit 1 }
Write-Host "serve_bg_path_test: all $($script:checks) checks passed"
exit 0
