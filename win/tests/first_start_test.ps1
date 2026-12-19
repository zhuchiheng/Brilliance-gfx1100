#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: the first start of an unpacked copy (win\libexec\settings.ps1, "the first start") -- which
  start is a first start, the marker written only after ready, the note said once after the silence and
  only on a first start, never in a machine-readable output, and the decision the Desktop app reads.
.DESCRIPTION
  ctest runs it (win\tests\CMakeLists.txt); no build, no card, no server:
    powershell -File win\tests\first_start_test.ps1
  The decisions are driven with screens and a clock of the test's own. When this PowerShell has a
  console of its own (a line written into its buffer reads back), the watch also runs for real in its
  runspace against that console with a 2 s silence; otherwise that part says it was skipped. Writes
  under RAD_TEST_TMPDIR (else the system temp folder). Exit 0 when every check holds.
#>
$ErrorActionPreference = 'Stop'
$win = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
. (Join-Path $win 'libexec\settings.ps1')
$script:failed = 0
$script:checks = 0
function Check([bool]$ok, [string]$what) {
  $script:checks++
  if (-not $ok) { $script:failed++; Write-Host "  FAIL $what" }
}
$utf8 = New-Object Text.UTF8Encoding($false)
function WriteText([string]$p, [string]$t) { [void][IO.Directory]::CreateDirectory((Split-Path -Parent $p)); [IO.File]::WriteAllText($p, $t, $utf8) }

$base = $env:RAD_TEST_TMPDIR
if (-not $base) { $base = [IO.Path]::GetTempPath() }
$tmp = Join-Path $base ("brl-first-start-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory $tmp | Out-Null
try {
  # ======================================================================= which copy, which start
  $pkg = Join-Path $tmp 'pkg here'
  $user = Join-Path $pkg 'user'
  Check ((Get-BrlCopyId $pkg) -eq '') 'no MANIFEST.json (a checkout): no copy'
  Check (-not (Get-BrlFirstStart $pkg $user).First) 'a checkout is never on its first start'
  WriteText "$pkg\MANIFEST.json" '{"brilliance":"2026.12.14","files":{}}'
  Check ((Get-BrlCopyId $pkg) -eq '') 'a MANIFEST.json without its source commit: no copy'
  WriteText "$pkg\MANIFEST.json" 'not json'
  Check ((Get-BrlCopyId $pkg) -eq '') 'a damaged MANIFEST.json: no copy, no error'
  WriteText "$pkg\MANIFEST.json" '{"brilliance":"2026.12.14","source_commit":"abc123","source_dirty":false,"variant":"cpu"}'
  Check ((Get-BrlCopyId $pkg) -eq '2026.12.14+abc123 cpu') "a variant is part of the copy: $(Get-BrlCopyId $pkg)"
  WriteText "$pkg\MANIFEST.json" '{"brilliance":"2026.12.14","source_commit":"abc123","source_dirty":false}'
  $copy = '2026.12.14+abc123'
  Check ((Get-BrlCopyId $pkg) -eq $copy) "the copy is the version and the source commit: $(Get-BrlCopyId $pkg)"

  $fs = Get-BrlFirstStart $pkg $user
  Check ($fs.First -and $fs.Copy -eq $copy -and $fs.Marker -eq (Join-Path $user 'first-start.txt')) "no marker: the first start ($($fs | ConvertTo-Json -Compress))"
  Check (-not (Test-Path -LiteralPath $fs.Marker)) 'deciding writes nothing: the marker waits for ready'
  WriteText $fs.Marker "2026.12.13+fff000`n"
  Check (Get-BrlFirstStart $pkg $user).First "a marker naming another copy (the previous release): this copy's first start"

  # ======================================================================= the marker, after ready only
  Check (-not (Write-BrlFirstStartDone ([pscustomobject]@{ First = $false; Copy = $copy; Marker = $fs.Marker }))) 'a later start writes no marker'
  Check (([IO.File]::ReadAllText($fs.Marker)) -eq "2026.12.13+fff000`n") 'the marker is left as it was'
  Check (Write-BrlFirstStartDone $fs) 'ready on a first start: the marker is written'
  $bytes = [IO.File]::ReadAllBytes($fs.Marker)
  Check ($bytes[0] -ne 0xEF -and [Text.Encoding]::ASCII.GetString($bytes) -eq "$copy`n") "the marker names the copy, no byte-order mark: $([Text.Encoding]::ASCII.GetString($bytes))"
  $later = Get-BrlFirstStart $pkg $user
  Check (-not $later.First) 'after the marker: a later start is not a first start'
  [IO.File]::WriteAllText($fs.Marker, "$copy`r`n", (New-Object Text.UTF8Encoding($true)))
  Check (-not (Get-BrlFirstStart $pkg $user).First) 'a marker with a byte-order mark and CRLF (edited by hand) still counts'
  $fresh = Join-Path $tmp 'fresh\user'
  Check (Write-BrlFirstStartDone (Get-BrlFirstStart $pkg $fresh)) 'the marker makes its user folder'
  Check (Test-Path -LiteralPath (Join-Path $fresh 'first-start.txt')) 'the marker is in that user folder'

  # ======================================================================= who watches
  Check (Test-BrlFirstStartWatch $true $true 'ConsoleHost' $false) 'a first start in a console a person reads is watched'
  Check (-not (Test-BrlFirstStartWatch $later.First $true 'ConsoleHost' $false)) 'a later start is never watched: no note however long it is silent'
  Check (-not (Test-BrlFirstStartWatch $true $true 'ConsoleHost' $true)) 'a redirected output (a pipe, a file, 2>&1 | Tee) gets no note'
  Check (-not (Test-BrlFirstStartWatch $true $false 'ConsoleHost' $false)) 'a start that is not in the foreground (-Background, a log) gets no note'
  Check (-not (Test-BrlFirstStartWatch $true $true 'ServerRemoteHost' $false)) 'another host (no console buffer of its own) gets no note'
  Check (-not (Test-BrlFirstStartWatch $true $true 'Default Host' $false)) 'a hosted runspace (a service, a script host) gets no note'

  # ======================================================================= the watch
  $launch = 'serve: C:\pkg here\bin\radiance.exe --config C:\pkg here\profiles\a.yaml'
  $pad = ' ' * 40
  $head = "0,3|PS> .\serve.ps1 a$pad$launch$pad"
  $w = New-BrlFirstStartWatch 20 $launch
  $said = @()
  $said += Step-BrlFirstStartWatch $w "$head" 0.5
  $said += Step-BrlFirstStartWatch $w "${head}I radiance: brilliance 2026.12.14$pad" 1.5
  $said += Step-BrlFirstStartWatch $w "${head}I radiance: brilliance 2026.12.14$pad" 21.0
  Check (($said -join ',') -eq ',,') "19.5 s of silence: no note yet ($($said -join ','))"
  Check ((Step-BrlFirstStartWatch $w "${head}I radiance: brilliance 2026.12.14$pad" 21.5) -eq 'say') 'a first start with 20 s of silence: the note'
  Check ((Step-BrlFirstStartWatch $w "${head}I radiance: brilliance 2026.12.14$pad" 60.0) -eq '') 'the note is said once'
  Check ((Step-BrlFirstStartWatch $w "${head}I radiance: model a: declared$pad" 140.0) -eq '') 'new lines: nothing to say'
  Check ((Step-BrlFirstStartWatch $w "${head}I radiance: model a: declared$pad" 300.0) -eq '') 'a second silence: still only once'
  Check ((Step-BrlFirstStartWatch $w "${head}I server: listening on http://127.0.0.1:8000 (8 threads, up to 64)$pad" 301.0) -eq 'ready') 'the server listens: ready'
  Check ((Step-BrlFirstStartWatch $w "${head}I server: listening on http://127.0.0.1:8000$pad" 900.0) -eq '') 'after ready, the watch is over (an idle server is silent)'

  $w = New-BrlFirstStartWatch 20 $launch
  $old = "0,9|I server: listening on http://127.0.0.1:8000 (8 threads)${pad}^C$pad$launch$pad"
  Check ((Step-BrlFirstStartWatch $w $old 0.5) -eq '') "an earlier server's listening line above the launch line is not this start's"
  Check ((Step-BrlFirstStartWatch $w $old 30.0) -eq 'say') 'and this start, silent, still gets the note'
  Check ((Step-BrlFirstStartWatch $w "$old I server: listening on http://127.0.0.1:8000$pad" 31.0) -eq 'ready') "this start's own listening line, below the launch line, is ready"
  $w = New-BrlFirstStartWatch 20 $launch
  [void](Step-BrlFirstStartWatch $w "$head" 0.5)
  Check ((Step-BrlFirstStartWatch $w "0,29|I radiance: line 400 of a long report$pad I server: listening on http://127.0.0.1:8000$pad" 9.0) -eq 'ready') 'the launch line scrolled away: every line on the screen is this start''s'
  $w = New-BrlFirstStartWatch 20 $launch
  Check ((Step-BrlFirstStartWatch $w "0,9|I server: listening on http://127.0.0.1:8000$pad" 0.5) -eq '') 'no launch line at the first look: an old listening line is never taken for ready'
  Check ((Step-BrlFirstStartWatch $w "0,9|I server: listening on http://127.0.0.1:8000$pad" 25.0) -eq 'say') 'that start can still say the note'
  Check ((Step-BrlFirstStartWatch $w "0,10|I server: listening on http://127.0.0.1:8000$pad I server: listening on http://127.0.0.1:8000$pad" 26.0) -eq '') 'but never records ready (no marker) without its launch line'

  # ======================================================================= the Desktop app's decision
  $run = Join-Path $tmp 'dashboard\0123456789abcdef'
  New-Item -ItemType Directory $run | Out-Null
  $state = Join-Path $run 'first-start.json'
  WriteText $state '{"schema":1,"first_start":true,"copy":"x","marker":"y","quiet_s":1,"note":"stale"}'
  Check (Write-BrlFirstStartState $state $later) 'a -Background start writes its decision'
  $d = ConvertFrom-Json ([IO.File]::ReadAllText($state))
  Check ($d.schema -eq 1 -and $d.first_start -eq $false -and $d.copy -eq $copy -and $d.marker -eq $later.Marker -and
         $d.quiet_s -eq $BrlFirstStartQuietS -and $d.note -eq $BrlFirstStartNote) "a stale file is replaced, never read: $([IO.File]::ReadAllText($state))"
  Check ([IO.File]::ReadAllBytes($state)[0] -ne 0xEF) 'the decision has no byte-order mark'
  Remove-Item -LiteralPath $fs.Marker
  Check (Write-BrlFirstStartState $state (Get-BrlFirstStart $pkg $user)) 'a first start writes its decision'
  Check ((ConvertFrom-Json ([IO.File]::ReadAllText($state))).first_start -eq $true) 'the decision says first start'
  Check (-not (Write-BrlFirstStartState (Join-Path $run 'other.json') $fs)) 'only a file named first-start.json is written'
  Check (-not (Write-BrlFirstStartState (Join-Path $tmp 'missing\first-start.json') $fs)) 'only in a folder that exists'
  Check (-not (Write-BrlFirstStartState '' $fs)) 'no file named: nothing written'
  Check (-not (Test-Path -LiteralPath $fs.Marker)) 'the decision never writes the marker (ready does)'
  Check ($BrlFirstStartNote -eq 'Windows Security is checking the new files. This happens once after unpacking and can take a few minutes.') "the wording: $BrlFirstStartNote"
  Check ($BrlFirstStartQuietS -eq 20) "the silence before the note: $BrlFirstStartQuietS s"

  # ======================================================================= the engine's 120 s report
  # radiance's startup report after 120 s of silence (core\util\stallwatch.cpp) is softened only when it
  # runs with BRILLIANCE_FIRST_START=1; util_test (a_first_start_startup_report_names_windows_security_and_
  # asks_for_no_report, a_later_start_and_other_phases_keep_the_report_as_it_was) runs both wordings.
  $e = Get-BrlFirstStartEnv $true $true
  Check ($e.Count -eq 1 -and $e['BRILLIANCE_FIRST_START'] -eq '1') 'a first start whose ready is recorded: radiance runs with BRILLIANCE_FIRST_START=1'
  $e = Get-BrlFirstStartEnv $later.First $true
  Check ($e.ContainsKey('BRILLIANCE_FIRST_START') -and $null -eq $e['BRILLIANCE_FIRST_START']) 'a later start: the variable is removed for radiance (the old report, and no value left in the shell applies)'
  $e = Get-BrlFirstStartEnv $true $false
  Check ($null -eq $e['BRILLIANCE_FIRST_START']) 'a first start whose ready is never recorded (-Background from a console, a redirected output): the old report'
  $serve = [IO.File]::ReadAllText((Join-Path $win 'serve.ps1'))
  Check (([regex]::Matches($serve, '(?m)^\s*Set-RunEnv \$firstEnv\s*$')).Count -eq 2) 'serve.ps1 starts radiance with the decision, in the foreground and with -Background'
  Check ($serve.Contains('$firstEnv = Get-BrlFirstStartEnv $firstStart.First ($null -ne $firstWatch)') -and
         $serve.Contains('$firstEnv = Get-BrlFirstStartEnv $firstStart.First (Write-BrlFirstStartState $env:BRILLIANCE_FIRST_START_STATE $firstStart)')) 'recorded: the console watch runs, or the Desktop app has its decision'
  $sw = Join-Path $win '..\core\util\stallwatch.cpp'
  if (Test-Path -LiteralPath $sw) {
    $c = [IO.File]::ReadAllText($sw) -replace '"\s*\r?\n\s*"', ''
    $soft = 'since the line above. Windows Security is still checking the new files: this is the first start after unpacking, and it can take a few more minutes.\n  The thread doing the %s is %s%s"'
    $old = 'since the line above. The thread doing the %s is %s%s\n  A report of a %s that stops here should include these lines."'
    $i = $c.IndexOf('getenv("BRILLIANCE_FIRST_START")')
    Check ($i -ge 0 -and $c.IndexOf('phase == "startup"', $i) -gt $i) 'the engine reads BRILLIANCE_FIRST_START, for the startup report only'
    $j = $c.IndexOf($soft)
    Check ($j -gt $i -and $c.Substring($i, $j - $i) -notmatch 'should include') "a first start past 120 s: the softened line, with no request for a report"
    Check ($c.IndexOf($old) -gt $j) 'every later start: the old line, word for word'
  } else {
    Write-Host 'first_start_test: no core\util\stallwatch.cpp beside this tree; the engine wording checks are skipped'
  }

  # ======================================================================= the watch in its runspace
  # A line written into the console's buffer at the cursor, as radiance's output would land there.
  function ConsoleLine([string]$line) {
    $raw = $Host.UI.RawUI
    $c = $raw.CursorPosition
    $raw.SetBufferContents($c, $raw.NewBufferCellArray([string[]]@($line), [ConsoleColor]::Gray, [ConsoleColor]::Black))
    $raw.CursorPosition = New-Object Management.Automation.Host.Coordinates 0, ($c.Y + 1)
  }
  $console = $false
  try {
    ConsoleLine 'first_start_test: the console buffer'
    $console = (Read-BrlConsoleTail $Host.UI.RawUI).Contains('first_start_test: the console buffer')
  } catch { $console = $false }
  if (-not $console) {
    Write-Host 'first_start_test: no console buffer to read here; the runspace part is skipped'
  } else {
    $marker2 = Join-Path $tmp 'console\user\first-start.txt'
    $fs2 = [pscustomobject]@{ First = $true; Copy = $copy; Marker = $marker2 }
    $tag = [Guid]::NewGuid().ToString('N').Substring(0, 8)
    $launch2 = "serve: first-start-test $tag --config x.yaml"
    ConsoleLine $launch2
    $savedQuiet = $BrlFirstStartQuietS
    $BrlFirstStartQuietS = 2
    $out = New-Object IO.StringWriter
    $savedOut = [Console]::Out
    [Console]::SetOut($out)
    $watch = Start-BrlFirstStartWatch $fs2 $Host.UI.RawUI $launch2
    try {
      Check ($null -ne $watch) 'the watch starts in a runspace'
      $deadline = (Get-Date).AddSeconds(15)
      while ((Get-Date) -lt $deadline -and -not $out.ToString().Contains($BrlFirstStartNote)) { Start-Sleep -Milliseconds 250 }
      Check ($out.ToString().Contains("serve: $BrlFirstStartNote")) "the runspace says the note after the silence: [$($out.ToString())]"
      Check (-not (Test-Path -LiteralPath $marker2)) 'no marker before the server listens'
      ConsoleLine "I server: listening on http://127.0.0.1:65530 (first_start_test $tag)"
      $deadline = (Get-Date).AddSeconds(15)
      while ((Get-Date) -lt $deadline -and -not (Test-Path -LiteralPath $marker2)) { Start-Sleep -Milliseconds 250 }
      Check ((Test-Path -LiteralPath $marker2) -and ([IO.File]::ReadAllText($marker2)) -eq "$copy`n") 'the runspace writes the marker once the server listens'
      $n = ([regex]::Matches($out.ToString(), [regex]::Escape($BrlFirstStartNote))).Count
      Check ($n -eq 1) "the note was said once ($n)"
    } finally {
      Stop-BrlFirstStartWatch $watch
      [Console]::SetOut($savedOut)
      $BrlFirstStartQuietS = $savedQuiet
    }
  }
} finally {
  Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
Write-Host "first_start_test: $($script:checks - $script:failed) of $($script:checks) checks passed"
if ($script:failed) { exit 1 }
exit 0
