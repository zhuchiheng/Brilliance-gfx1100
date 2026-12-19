#Requires -Version 5.1
<#
  win\tools\test-log.ps1 -Regex (the targeted test runner) and its evidence reader
  win\tools\ctest-evidence.ps1, against fixture ctest logs under RAD_TEST_TMPDIR (else the system temp
  folder). No build tree and no real ctest: the end-to-end cases run test-log.ps1 from a copy beside a
  stub win\env.ps1, with a stub ctest.cmd first on PATH that prints a fixture and exits with a given
  code. The checks mirror the scheduler's criteria for a targeted job. A 3-line tail can lose
  "100% tests passed" when label timings follow the result.
  Prints ok/FAIL per check; exit 0 when every check passed, 1 otherwise. ctest runs it as
  test_log_test (win\tests\CMakeLists.txt) under Windows PowerShell 5.1.
#>
param([string]$Tools = '')
$ErrorActionPreference = 'Continue'
Set-StrictMode -Version 2.0
if (-not $Tools) { $Tools = Join-Path (Split-Path -Parent $PSScriptRoot) 'tools' }
. (Join-Path $Tools 'ctest-evidence.ps1')

$script:fails = 0
function Check([string]$what, [bool]$cond, [string]$detail = '') {
  if ($cond) { Write-Output "  ok    $what" }
  else { $script:fails++; Write-Output "  FAIL  $what$(if ($detail) { ": $detail" })" }
}

$base = $env:RAD_TEST_TMPDIR
if (-not $base) { $base = [IO.Path]::GetTempPath() }
$dir = Join-Path $base ('brl-test-log-test-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $dir -Force | Out-Null
Write-Output "PowerShell $($PSVersionTable.PSVersion); fixtures in $dir"

# The scheduler's host-target-test checks (2026-12-14), case-sensitive as in
# Python's re: a job is done only on exit 0, every must line present and no must-not line.
$MustMatch = @('^ctest exit 0;', '^100% tests passed(, 0 tests failed)? out of 1\s*$')
$MustNot = @('(?i)no tests were found', '(?i)did not run', '(?i)\bskipped\b', '(?i)\bnot run\b', '(?i)\*\*\*failed')
function Verdict([string[]]$lines, [int]$exit) {
  if ($exit -ne 0) { return 'failed' }
  foreach ($p in $MustMatch) { if (-not @($lines | Where-Object { [regex]::IsMatch($_, $p) }).Count) { return 'failed' } }
  foreach ($p in $MustNot) { if (@($lines | Where-Object { [regex]::IsMatch($_, $p) }).Count) { return 'failed' } }
  'done'
}
function Has([string[]]$lines, [string]$pattern) { [bool]@($lines | Where-Object { [regex]::IsMatch($_, $pattern) }).Count }
function Show([string[]]$lines) { ($lines | Select-Object -First 14) -join ' | ' }

$n = 0
function Fixture([string]$text, [string]$nl = "`n") {
  $script:n++
  $path = Join-Path $dir "case$script:n.log"
  [IO.File]::WriteAllText($path, ($text -replace "`n", $nl), [Text.Encoding]::ASCII)
  $path
}

# Labeled CTest output from the original failure, with the checkout path shortened.
$d235 = @'
Test project C:/b/build-win/host
    Start 177: harness_test
1/1 Test #177: harness_test .....................   Passed    2.03 sec

100% tests passed out of 1

Label Time Summary:
fast    =   2.03 sec*proc (1 test)
unit    =   2.03 sec*proc (1 test)

Total Test time (real) =   2.47 sec

'@
$ran = "Test project C:/b/build-win/host`n    Start 177: harness_test`n"
$labels = "Label Time Summary:`nfast    =   0.05 sec*proc (1 test)`nunit    =   0.05 sec*proc (1 test)`n`n"
$skipped = $ran + "1/1 Test #177: harness_test .....................***Skipped   0.05 sec`n`n" +
  "100% tests passed out of 1`n`n" + $labels + "Total Test time (real) =   0.09 sec`n`n" +
  "The following tests did not run:`n`t177 - harness_test (Skipped)`n"
$notRun = $ran + "Could not find executable C:/b/build-win/host/tests/harness_test.exe`nLooked in the following places:`n" +
  "C:/b/build-win/host/tests/harness_test.exe`nUnable to find executable: C:/b/build-win/host/tests/harness_test.exe`n" +
  "1/1 Test #177: harness_test .....................***Not Run   0.00 sec`n`n0% tests passed, 1 tests failed out of 1`n`n" +
  $labels + "Total Test time (real) =   0.04 sec`n`nThe following tests FAILED:`n`t177 - harness_test (Not Run)`n" +
  "Errors while running CTest`n"
$noise = (1..5000 | ForEach-Object { "harness: case $_ wrote some output that only a failure shows" }) -join "`n"
$failed = $ran + "1/1 Test #177: harness_test .....................***Failed    3.10 sec`n" + $noise + "`n`n" +
  "0% tests passed, 1 tests failed out of 1`n`n" + $labels + "Total Test time (real) =   3.15 sec`n`n" +
  "The following tests FAILED:`n`t177 - harness_test (Failed)`nErrors while running CTest`n"
$noTests = "Test project C:/b/build-win/host`nNo tests were found!!!`n"
$older = $ran + "1/1 Test #177: harness_test .....................   Passed    0.41 sec`n`n" +
  "100% tests passed, 0 tests failed out of 1`n`nTotal Test time (real) =   0.45 sec`n"
$two = $ran + "    Start 178: harness_test_b`n1/2 Test #177: harness_test .....................   Passed    0.41 sec`n" +
  "2/2 Test #178: harness_test_b ...................   Passed    0.40 sec`n`n100% tests passed out of 2`n`n" +
  "Total Test time (real) =   0.45 sec`n"
# A pass with many labels: longer than the whole-log limit, so only ctest's own lines are shown.
$manyLabels = (1..60 | ForEach-Object { "label$_ =   2.03 sec*proc (1 test)" }) -join "`n"
$longPass = $ran + "1/1 Test #177: harness_test .....................   Passed    2.03 sec`n`n100% tests passed out of 1`n`n" +
  "Label Time Summary:`n" + $manyLabels + "`n`nTotal Test time (real) =   2.47 sec`n"

Write-Output '-- Get-CTestEvidence on fixture logs'
function Evidence([string]$text, [string]$nl = "`n") { Get-CTestEvidence -Path (Fixture $text $nl) -Regex '^harness_test$' }

$e = Evidence $d235
$out = @('ctest exit 0; 2 s') + $e.Lines
Check "d235's labelled pass: fresh, named outcome, 100% line" ($e.Fresh -and (Has $e.Lines '^test-log: harness_test Passed \(2\.03 sec\)$') -and (Has $e.Lines '^100% tests passed out of 1$')) (Show $e.Lines)
Check "d235's labelled pass: the scheduler accepts it" ((Verdict $out 0) -eq 'done') (Show $out)
$tail3 = @('ctest exit 0; 2 s') + @(($d235 -split "`n") | Select-Object -Last 4 | Select-Object -First 3)
Check "d235's log through the old 3-line tail: rejected (the bug)" ((Verdict $tail3 0) -eq 'failed') (Show $tail3)
$e = Evidence $d235 "`r`n"
Check 'the same log with CRLF line ends: accepted' ((Verdict (@('ctest exit 0; 2 s') + $e.Lines) 0) -eq 'done') (Show $e.Lines)

$e = Evidence $longPass
Check 'a long labelled pass: 100% line kept, label lines left out' ((Has $e.Lines '^100% tests passed out of 1$') -and -not (Has $e.Lines '^label\d+ ') -and (Has $e.Lines "ctest's own lines")) (Show $e.Lines)
Check 'a long labelled pass: accepted' ((Verdict (@('ctest exit 0; 2 s') + $e.Lines) 0) -eq 'done') (Show $e.Lines)
$e = Evidence $older
Check 'older ctest ("0 tests failed out of 1"): accepted' ((Verdict (@('ctest exit 0; 1 s') + $e.Lines) 0) -eq 'done') (Show $e.Lines)

$e = Evidence $skipped
Check 'skipped (77): named Skipped, the did-not-run list shown' ((Has $e.Lines '^test-log: harness_test Skipped ') -and (Has $e.Lines '^The following tests did not run:') -and (Has $e.Lines '177 - harness_test \(Skipped\)')) (Show $e.Lines)
Check 'skipped (77): rejected though ctest said 100%' ((Verdict (@('ctest exit 0; 1 s') + $e.Lines) 0) -eq 'failed') (Show $e.Lines)
$e = Evidence $notRun
Check 'not run (no executable): named Not Run, ctest errors shown' ((Has $e.Lines '^test-log: harness_test Not Run ') -and (Has $e.Lines '^Unable to find executable') -and (Has $e.Lines '^0% tests passed')) (Show $e.Lines)
$e = Evidence $failed
$noiseShown = @($e.Lines | Where-Object { $_ -like 'harness: case *' }).Count
Check 'failed with 5000 output lines: named Failed, 0% line and FAILED list kept' ((Has $e.Lines '^test-log: harness_test Failed \(3\.10 sec\)$') -and (Has $e.Lines '^0% tests passed') -and (Has $e.Lines '177 - harness_test \(Failed\)') -and (Has $e.Lines '^Errors while running CTest')) (Show $e.Lines)
Check "failed with 5000 output lines: no test output, $($e.Lines.Count) lines in all" ($noiseShown -eq 0 -and $e.Lines.Count -le 70) "$noiseShown output lines, $($e.Lines.Count) in all"
Check 'failed: rejected' ((Verdict (@('ctest exit 8; 3 s') + $e.Lines) 8) -eq 'failed')
$e = Evidence $noTests
Check 'no test matched: "No tests were found" and no outcome said' ((Has $e.Lines '^No tests were found') -and (Has $e.Lines '^test-log: no test outcome in the ctest log for -R \^harness_test\$$')) (Show $e.Lines)
Check 'no test matched: rejected' ((Verdict (@('ctest exit 0; 1 s') + $e.Lines) 0) -eq 'failed')
$e = Evidence $two
Check 'two tests matched: both named, rejected (out of 2)' ((Has $e.Lines '^test-log: harness_test_b Passed') -and (Verdict (@('ctest exit 0; 1 s') + $e.Lines) 0) -eq 'failed') (Show $e.Lines)

$e = Get-CTestEvidence -Path (Join-Path $dir 'no-such.log') -Regex '^harness_test$'
Check 'a missing log: not fresh, said so, rejected' (-not $e.Fresh -and (Has $e.Lines '^test-log: no ctest log at ') -and (Verdict (@('ctest exit 0; 1 s') + $e.Lines) 0) -eq 'failed') (Show $e.Lines)
$old = Fixture $d235
(Get-Item -LiteralPath $old).LastWriteTime = (Get-Date).AddHours(-1)
$e = Get-CTestEvidence -Path $old -Since (Get-Date) -Regex '^harness_test$'
Check "a log older than the run: not fresh, its pass not shown" (-not $e.Fresh -and (Has $e.Lines 'predates this run') -and -not (Has $e.Lines '100% tests passed')) (Show $e.Lines)
$same = Fixture $d235
$e = Get-CTestEvidence -Path $same -Since (Get-Date).AddMinutes(-1) -PreviousWrite (Get-Item -LiteralPath $same).LastWriteTimeUtc -Regex '^harness_test$'
Check "a log the run did not rewrite: not fresh, its pass not shown" (-not $e.Fresh -and (Has $e.Lines 'did not rewrite') -and -not (Has $e.Lines '100% tests passed')) (Show $e.Lines)
$e = Evidence ''
Check 'an empty log: fresh, no outcome, rejected' ($e.Fresh -and (Has $e.Lines '^test-log: no test outcome') -and (Verdict (@('ctest exit 0; 1 s') + $e.Lines) 0) -eq 'failed') (Show $e.Lines)
$e = Evidence ((1..80 | ForEach-Object { "x$_" }) -join "`n")
Check 'a long log with no ctest line: its last 10 lines' ((Has $e.Lines 'none of ctest') -and (Has $e.Lines '^x80$') -and -not (Has $e.Lines '^x70$')) (Show $e.Lines)
$e = Evidence ($d235 + ('y' * 100000) + "`n")
Check 'a 100000-character line is clipped' (@($e.Lines | Where-Object { $_.Length -gt 410 }).Count -eq 0 -and (Has $e.Lines '^y+ \.\.\.$')) "$(($e.Lines | Measure-Object Length -Maximum).Maximum) chars"

Write-Output '-- test-log.ps1 end to end, with a stub ctest'
$tree = Join-Path $dir 'tree'
New-Item -ItemType Directory -Path (Join-Path $tree 'win\tools') -Force | Out-Null
foreach ($f in 'test-log.ps1', 'ctest-evidence.ps1') { Copy-Item -LiteralPath (Join-Path $Tools $f) -Destination (Join-Path $tree "win\tools\$f") }
Set-Content -LiteralPath (Join-Path $tree 'win\env.ps1') -Value '# stub: no toolchain' -Encoding ASCII
$stub = Join-Path $dir 'stub'
New-Item -ItemType Directory -Path $stub -Force | Out-Null
Set-Content -LiteralPath (Join-Path $stub 'ctest.cmd') -Encoding ASCII -Value @(
  '@echo off', 'echo %*> "%BRL_TL_ARGS%"', 'if defined BRL_TL_OUT type "%BRL_TL_OUT%"', 'exit %BRL_TL_RC%')
$script = Join-Path $tree 'win\tools\test-log.ps1'
$savedPath = $env:PATH
function Run([string]$fixture, [int]$rc, [string]$log, [string[]]$more = @('-Regex', '^harness_test$')) {
  $env:BRL_TL_OUT = $fixture; $env:BRL_TL_RC = "$rc"; $env:BRL_TL_ARGS = Join-Path $dir 'args.txt'
  $env:PATH = "$stub;$savedPath"
  try {
    $o = & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $script -Build 'build-win\host' -Log $log @more -Jobs 16 2>$null
    [pscustomobject]@{ Exit = $LASTEXITCODE; Out = @($o | ForEach-Object { "$_" }) }
  } finally { $env:PATH = $savedPath }
}

$r = Run (Fixture $d235) 0 (Join-Path $dir 'logs\e1.log')
$args1 = Get-Content -LiteralPath (Join-Path $dir 'args.txt') -Raw
Check "d235's pass: exit 0, accepted, ctest given -R and -j 16" ($r.Exit -eq 0 -and (Verdict $r.Out $r.Exit) -eq 'done' -and $args1 -match '-R "\^harness_test\$"' -and $args1 -match '-j 16 ') "exit $($r.Exit); args $args1; $(Show $r.Out)"
Check "d235's pass: exit line first, then the named outcome" ($r.Out.Count -gt 2 -and $r.Out[0] -match '^ctest exit 0; \d+ s$' -and $r.Out[1] -eq 'test-log: harness_test Passed (2.03 sec)') (Show $r.Out)
$r = Run (Fixture $skipped) 0 (Join-Path $dir 'logs\e2.log')
Check 'skipped (77): rejected, Skipped named' ((Verdict $r.Out $r.Exit) -eq 'failed' -and (Has $r.Out '^test-log: harness_test Skipped')) (Show $r.Out)
$r = Run (Fixture $failed) 8 (Join-Path $dir 'logs\e3.log')
Check "failed: ctest's exit 8 is the script's, no test output" ($r.Exit -eq 8 -and (Has $r.Out '^ctest exit 8;') -and -not (Has $r.Out '^harness: case') -and (Verdict $r.Out $r.Exit) -eq 'failed') "exit $($r.Exit); $(Show $r.Out)"
$r = Run (Fixture $notRun) 8 (Join-Path $dir 'logs\e4.log')
Check 'not run: exit 8, Not Run named' ($r.Exit -eq 8 -and (Has $r.Out '^test-log: harness_test Not Run')) "exit $($r.Exit); $(Show $r.Out)"
$r = Run (Fixture $noTests) 0 (Join-Path $dir 'logs\e5.log')
Check 'no test matched: rejected' ((Verdict $r.Out $r.Exit) -eq 'failed' -and (Has $r.Out '^No tests were found')) (Show $r.Out)
$r = Run (Fixture "100% tests passed out of 1") 0 (Join-Path $dir 'logs\summary.log')
Check 'summary alone does not identify the test' ($r.Exit -eq 1 -and (Has $r.Out '^test-log: expected exactly one result'))
$r = Run (Fixture ($d235.Replace('harness_test','another_test'))) 0 (Join-Path $dir 'logs\wrong.log')
Check 'an unrelated named pass is rejected' ($r.Exit -eq 1 -and (Has $r.Out '^test-log: expected exactly one result'))

# A log held open without write sharing: cmd cannot replace it, so the earlier run's pass stays on disk.
$held = Join-Path $dir 'logs\e6.log'
Copy-Item -LiteralPath (Fixture $d235) -Destination $held
$lock = [IO.File]::Open($held, 'Open', 'Read', 'Read')
try { $r = Run (Fixture $d235) 0 $held } finally { $lock.Dispose() }
# A busy host can take longer than the two-second freshness tolerance to start
# the child. Both stale-log branches are tested independently above.
Check "an earlier run's log cmd could not replace: not shown, exit non-zero" ($r.Exit -ne 0 -and (Has $r.Out '^test-log: (this run did not rewrite the ctest log at |the ctest log at .+ predates this run )') -and -not (Has $r.Out '100% tests passed') -and (Verdict $r.Out $r.Exit) -eq 'failed') "exit $($r.Exit); $(Show $r.Out)"
# A log folder that cannot exist (a file of that name): no log at all.
$blocker = Join-Path $dir 'blocker'
Set-Content -LiteralPath $blocker -Value 'x' -Encoding ASCII
$r = Run (Fixture $d235) 0 (Join-Path $blocker 'e7.log')
Check 'no log written: said so, exit non-zero, rejected' ($r.Exit -ne 0 -and (Has $r.Out '^test-log: no ctest log at ') -and (Verdict $r.Out $r.Exit) -eq 'failed') "exit $($r.Exit); $(Show $r.Out)"

# The suite form (no -Regex) is unchanged: the exit line and the log's last 3 lines, exit 0 whatever ctest did.
$r = Run (Fixture $d235) 0 (Join-Path $dir 'logs\e8.log') @()
$want = @('unit    =   2.03 sec*proc (1 test)', '', 'Total Test time (real) =   2.47 sec')
Check 'suite form: the exit line and the last 3 lines, as before' ($r.Exit -eq 0 -and $r.Out.Count -eq 4 -and $r.Out[0] -match '^ctest exit 0; \d+ s$' -and (($r.Out[1..3] -join '|') -eq ($want -join '|'))) "exit $($r.Exit); $(Show $r.Out)"
$args8 = Get-Content -LiteralPath (Join-Path $dir 'args.txt') -Raw
Check 'suite form: no -R passed to ctest' ($args8 -notmatch '-R ') $args8
$r = Run (Fixture $failed) 8 (Join-Path $dir 'logs\e9.log') @()
Check 'suite form: exit 0 though ctest failed, as before' ($r.Exit -eq 0 -and $r.Out.Count -eq 4 -and $r.Out[0] -match '^ctest exit 8;') "exit $($r.Exit); $(Show $r.Out)"

Remove-Item -Recurse -Force $dir -ErrorAction SilentlyContinue
if ($script:fails) { Write-Output "test_log_test: $script:fails failed"; exit 1 }
Write-Output 'test_log_test: all passed'
exit 0
