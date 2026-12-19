#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: the evidence a targeted ctest run leaves in its log, for win\tools\test-log.ps1 -Regex.
.DESCRIPTION
  Get-CTestEvidence reads a ctest log and returns @{ Fresh; MatchesTarget; Lines }. Lines are each
  test's named outcome ("test-log: harness_test Passed (2.03 sec)") and then ctest's own record of the
  run: the whole log when it is short, otherwise only ctest's lines (the project, Start and outcome
  lines, "N% tests passed", "No tests were found", the "did not run" and "FAILED" lists, the total
  time and ctest's errors), without the tests' own --output-on-failure text, at most -MaxEvidence
  lines of -MaxWidth characters. Label timing is left out of the long form only: it is what pushed
  "100% tests passed" out of a 3-line tail.
  A log that is missing, unreadable, or not written by this run (older than -Since, or with the same
  write time as -PreviousWrite, as when cmd's redirection failed and left an earlier run's log) is
  not evidence: Fresh is false and Lines says why, without the old content.
  win\tests\test_log_test.ps1 checks it against fixture logs under Windows PowerShell 5.1.
#>

$script:CTestOutcome = '^\s*\d+/\d+\s+Test\s+#\d+:\s+(\S+)\s+\.*\s*(\S.*?)\s+(\d+(?:\.\d+)?\s+sec)\s*$'
$script:CTestListHead = '^The following tests (did not run|FAILED):'
$script:CTestListItem = '^\s+\d+ - \S.*\(.+\)\s*$'
$script:CTestLines = @(
  '^Test project ',
  '^\s*Start\s+\d+: ',
  $script:CTestOutcome,
  '^\s*\d+% tests passed',
  '(?i)^\s*No tests were found',
  $script:CTestListHead,
  '^Total Test time',
  '^Errors while running CTest',
  '(?i)No test configuration file found',
  '(?i)^\s*(Unable to find executable|Could not find executable|Test not available)',
  '(?i)is not recognized as an internal or external command'
)

function Get-CTestEvidence {
  param(
    [Parameter(Mandatory)][string]$Path,
    [datetime]$Since = [datetime]::MinValue,
    $PreviousWrite = $null,
    [string]$Regex = '',
    [int]$WholeLines = 40,
    [int]$MaxEvidence = 60,
    [int]$MaxWidth = 400
  )
  $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
  $no = { param($why) [pscustomobject]@{ Fresh = $false; MatchesTarget = $false; Lines = @("test-log: $why; no ctest evidence") } }
  if (-not (Test-Path -LiteralPath $full -PathType Leaf)) { return & $no "no ctest log at $full" }
  $item = Get-Item -LiteralPath $full
  $written = $item.LastWriteTimeUtc
  if ($Since -ne [datetime]::MinValue -and $written -lt $Since.ToUniversalTime().AddSeconds(-2)) {
    return & $no ("the ctest log at $full predates this run (written {0:u})" -f $written)
  }
  if ($null -ne $PreviousWrite -and $written -eq ([datetime]$PreviousWrite).ToUniversalTime()) {
    return & $no "this run did not rewrite the ctest log at $full (its write time is unchanged)"
  }
  $clip = { param($s) if ($s.Length -gt $MaxWidth) { $s.Substring(0, $MaxWidth) + ' ...' } else { $s } }
  $head = New-Object System.Collections.Generic.List[string]
  $keep = New-Object System.Collections.Generic.List[string]
  $tail = New-Object System.Collections.Generic.Queue[string]
  $outcomes = New-Object System.Collections.Generic.List[string]
  # An exact test selector needs that test's own result. A percentage alone cannot identify it.
  $exact = [regex]::Match($Regex, '^\^([A-Za-z0-9_-]+)\$$')
  $matching = 0
  $total = 0; $dropped = 0; $inList = $false
  $front = [Math]::Max(1, [int]($MaxEvidence / 4)); $back = [Math]::Max(1, $MaxEvidence - $front)
  try {
    foreach ($line in [IO.File]::ReadLines($full, [Text.Encoding]::Default)) {
      $total++
      if ($head.Count -lt $WholeLines) { $head.Add((& $clip $line)) }
      $is = $false
      if ($inList -and $line -match $script:CTestListItem) { $is = $true }
      else {
        $inList = $false
        foreach ($p in $script:CTestLines) { if ($line -match $p) { $is = $true; break } }
        if ($line -match $script:CTestListHead) { $inList = $true }
      }
      if ($line -match $script:CTestOutcome) {
        if ($exact.Success -and $Matches[1] -ceq $exact.Groups[1].Value) { $matching++ }
        $outcomes.Add((& $clip ('test-log: {0} {1} ({2})' -f $Matches[1], $Matches[2].TrimStart('*').Trim(), $Matches[3])))
      }
      if (-not $is) { continue }
      $line = & $clip $line
      if ($keep.Count -lt $front) { $keep.Add($line) }
      else {
        $tail.Enqueue($line)
        if ($tail.Count -gt $back) { [void]$tail.Dequeue(); $dropped++ }
      }
    }
  } catch {
    return & $no "cannot read the ctest log at ${full}: $($_.Exception.Message)"
  }
  $lines = New-Object System.Collections.Generic.List[string]
  foreach ($o in $outcomes) { $lines.Add($o) }
  if ($Regex -and $outcomes.Count -eq 0) { $lines.Add("test-log: no test outcome in the ctest log for -R $Regex") }
  if ($total -le $WholeLines) {
    $lines.Add("test-log: the ctest log, $total lines:")
    foreach ($l in $head) { $lines.Add($l) }
  } elseif ($keep.Count -eq 0 -and $tail.Count -eq 0) {
    # Nothing ctest would print: say so and show the end, so a failure that never reached ctest has a trace.
    $lines.Add("test-log: the ctest log has $total lines and none of ctest's own; its last 10:")
    foreach ($l in (Get-Content -LiteralPath $full -Tail 10)) { $lines.Add((& $clip $l)) }
  } else {
    $lines.Add("test-log: the ctest log has $total lines; ctest's own lines, without the tests' output:")
    foreach ($l in $keep) { $lines.Add($l) }
    if ($dropped) { $lines.Add("test-log: ... $dropped more ctest lines left out (see the log) ...") }
    foreach ($l in $tail) { $lines.Add($l) }
  }
  $matchesTarget = -not $exact.Success -or ($matching -eq 1 -and $outcomes.Count -eq 1)
  if (-not $matchesTarget) { $lines.Add("test-log: expected exactly one result for -R $Regex") }
  [pscustomobject]@{ Fresh = $true; MatchesTarget = $matchesTarget; Lines = $lines.ToArray() }
}
