#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: run a build tree's ctest suite in a build shell and keep the whole log.
.DESCRIPTION
  Git for Windows' sh and the tools the shell-script tests call go first on PATH for tests only.
  The log is written through cmd's redirection so it can be read while the suite runs.

  With -Regex (a targeted run, such as the scheduler's host-target-test of harness_test) it prints
  each named test's outcome and ctest's record of the run (win\tools\ctest-evidence.ps1): the whole
  log when it is short, else ctest's own lines without the tests' output, so "100% tests passed"
  and any skip, no-test or failure line always reach the job log, wherever label timing puts them.
  It returns ctest's exit code, or 1 if ctest said 0 but this run wrote no log or an exact name
  such as ^harness_test$ did not produce exactly one matching result. A log this
  run did not write, missing or left by an earlier run, is reported as such, never as evidence.
  Without -Regex (a whole suite) it prints the log's last 3 lines and exits 0, as before.
.EXAMPLE
  powershell -File win\tools\test-log.ps1 -Build build-win\host -Log out\ctest-1.log
.EXAMPLE
  powershell -File win\tools\test-log.ps1 -Build build-win\host -Log out\h.log -Regex '^harness_test$'
#>
param(
  [Parameter(Mandatory)][string]$Build,
  [Parameter(Mandatory)][string]$Log,
  [int]$Jobs = [Math]::Max(1, [Environment]::ProcessorCount / 2),
  [string]$Regex = '',
  [int]$Timeout = 0
)
$ErrorActionPreference = 'Continue'
. (Join-Path (Split-Path -Parent $PSScriptRoot) 'env.ps1') | Out-Null
# Git for Windows' sh and its tools FIRST on PATH while the tests run: the shell-script tests call
# find, sort and sha256sum, and System32's find.exe and sort.exe answer to those names otherwise.
# Nothing a test links goes through PATH (the toolchain is named by full path), so its link.exe
# (coreutils ln) shadowing MSVC's is harmless here, unlike in a build shell.
$gitUsr = Join-Path $env:ProgramFiles 'Git\usr\bin'
if (Test-Path (Join-Path $gitUsr 'sh.exe')) { $env:PATH = "$gitUsr;" + (($env:PATH -split ';' | Where-Object { $_ -and $_ -ne $gitUsr }) -join ';') }
New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null
$sel = $(if ($Regex) { "-R `"$Regex`"" } else { '' })
$to = $(if ($Timeout -gt 0) { "--timeout $Timeout" } else { '' })
# A targeted run notes the old log's write time: if cmd cannot replace the log (held open by a reader
# without write sharing, say), the earlier run's log is left as it was and must not count as this run's.
$prior = $null
if ($Regex -and (Test-Path -LiteralPath $Log -PathType Leaf)) { $prior = (Get-Item -LiteralPath $Log).LastWriteTimeUtc }
$t = Get-Date
cmd.exe /c "ctest --test-dir `"$Build`" -j $Jobs --output-on-failure $sel $to > `"$Log`" 2>&1"
$rc = $LASTEXITCODE
"ctest exit $rc; {0:N0} s" -f ((Get-Date) - $t).TotalSeconds
if ($Regex) {
  . (Join-Path $PSScriptRoot 'ctest-evidence.ps1')
  $evidence = Get-CTestEvidence -Path $Log -Since $t -PreviousWrite $prior -Regex $Regex
  $evidence.Lines
  exit $(if ($rc -ne 0) { $rc } elseif (-not $evidence.Fresh -or -not $evidence.MatchesTarget) { 1 } else { 0 })
}
Get-Content $Log -Tail 3
