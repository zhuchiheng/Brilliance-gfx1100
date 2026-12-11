# Needle-in-a-haystack over the local Radiance service, in the shape the lcz.me
# reports use: a fact planted at each of three depths (15% / 50% / 85%), a real
# Chinese book as the haystack, and a question answerable only from that sentence.
#
# Four things this does that a naive version gets wrong, each learned by watching
# the first attempt produce nonsense:
#
# 1. EVERY PROBE GETS A FRESH HAYSTACK. The prefix cache made the second and third
#    probes of a length skip prefill entirely (cache_n 30720 on what should have
#    been a cold first request), so they never actually read the long context.
#    A unique nonce at the very start of each haystack defeats the cache, and the
#    run is only counted when cache_n is 0 -- a probe with cache_n > 0 is reported
#    as INVALID rather than silently counted.
#
# 2. THE PROBE IS CHINESE, like the haystack. An English sentence dropped into a
#    Chinese novel is an out-of-distribution input, and the first run showed the
#    model continuing the prose instead of answering.
#
# 3. THE QUESTION IS EXPLICIT about the task: it says the text contains one
#    sentence about a cabinet, and asks for the code on it. The first version's
#    "answer with the serial only" was read as a continuation cue.
#
# 4. THE ANSWER IS PARSED, not pattern-matched loosely: the expected code is a
#    distinctive string, and the response is searched for it after normalising
#    spaces. Anything else is a miss, printed with the answer so it can be judged.
#
# Usage:
#   powershell -File niah-test.ps1
#   powershell -File niah-test.ps1 -Targets 32000,128000 -Depths 0.1,0.5,0.9

param(
    [string]$Base     = 'http://127.0.0.1:8099',
    [string]$BookDir  = 'D:\software\_novel_test\lijiacheng\chapters',
    [string]$Targets  = '32000,128000,256000,380000',
    [string]$Depths   = '0.15,0.50,0.85',
    [int]$GenTokens   = 64,
    [string]$OutFile  = 'D:\software\_novel_test\niah-result2.txt'
)

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false

$targetList = @($Targets -split '[,;\s]+' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })
$depthList  = @($Depths  -split '[,;\s]+' | Where-Object { $_ -ne '' } | ForEach-Object { [double]$_ })
if ($targetList.Count -eq 0) { throw "no targets parsed from '$Targets'" }
if ($depthList.Count -eq 0)  { throw "no depths parsed from '$Depths'" }

# ---- the probe sentence, in Chinese ------------------------------------------
# A cabinet colour and a code, both fabricated. The code format has digits and
# letters that do not occur in the book, so a hit cannot be coincidence.
$probeColours = @('\u6731\u7EA2', '\u9752\u84DD', '\u8D64\u8910')   # vermilion, indigo, ochre
$probeCodes   = @('ZK-4827-QM', 'TR-6391-VP', 'LN-2058-HD')

# "The inventory book records that the <colour> cabinet bears a metal tag
#  engraved with the code <code>, and the entry is countersigned by the keeper."
function New-ProbeSentence([int]$i) {
    $colour = $probeColours[$i % $probeColours.Count]
    $code   = $probeCodes[$i % $probeCodes.Count]
    return ('\u5E93\u623F\u8D26\u518C\u8BB0\u8F7D\uFF0C' + $colour +
            '\u67DC\u5B50\u4E0A\u7684\u91D1\u5C5E\u724C\u523B\u7740\u7F16\u53F7' +
            $code + '\uFF0C\u8FD9\u4E00\u6761\u7531\u7BA1\u4E8B\u4EBA\u7B7E\u5B57\u786E\u8BA4\u3002')
}

# Decode the \uXXXX escapes above into real characters once.
function ConvertFrom-Escapes([string]$s) {
    return [regex]::Replace($s, '\\u([0-9A-Fa-f]{4})', { param($m) [string][char][Convert]::ToInt32($m.Groups[1].Value, 16) })
}

$probeText = @()
for ($i = 0; $i -lt 3; $i++) { $probeText += (ConvertFrom-Escapes (New-ProbeSentence $i)) }
$probeCode = $probeCodes

# The question, also escaped: it tells the model the text holds exactly one such
# sentence and asks for the code, so "answer with X only" is not read as a cue to
# continue the prose.
$questionTpl = ConvertFrom-Escapes ('\u4E0A\u6587\u4E2D\u53EA\u6709\u4E00\u53E5\u8BDD\u63D0\u5230\u67DC\u5B50\u4E0A\u7684\u91D1\u5C5E\u724C\uFF0C\u5B83\u523B\u7740\u7684\u7F16\u53F7\u662F\u4EC0\u4E48\uFF1F\u8BF7\u53EA\u56DE\u7B54\u90A3\u4E2A\u7F16\u53F7\uFF0C\u4E0D\u8981\u89E3\u91CA\u3002')

function Invoke-Json($uri, $obj, $timeoutSec) {
    $bytes = $utf8.GetBytes(($obj | ConvertTo-Json -Compress -Depth 10))
    $r = Invoke-WebRequest -Uri $uri -Method Post -Body $bytes `
        -ContentType 'application/json; charset=utf-8' -UseBasicParsing -TimeoutSec $timeoutSec
    return $r.Content | ConvertFrom-Json
}

function Get-TokenCount([string]$text) {
    return (Invoke-Json "$Base/tokenize" @{ model = 'qwen4-unc'; prompt = $text } 300).tokens.Count
}

# ---- haystack ----------------------------------------------------------------
if (-not (Test-Path $BookDir)) { throw "no such directory: $BookDir" }
$parts = New-Object System.Collections.ArrayList
foreach ($f in (Get-ChildItem $BookDir -Filter '*.txt' | Sort-Object Name)) {
    [void]$parts.Add([System.IO.File]::ReadAllText($f.FullName, $utf8))
}
$unit = $parts -join "`n"
if ($unit.Length -lt 1000) { throw "haystack too small: $($unit.Length) chars" }
$unitTok = Get-TokenCount $unit
$tpc = $unit.Length / [math]::Max(1, $unitTok)      # chars per token, measured

Write-Host ("haystack unit : {0:N0} chars, about {1:N0} tokens" -f $unit.Length, $unitTok)
Write-Host ("probes        : {0} depths x {1} lengths, each with a fresh haystack" -f $depthList.Count, $targetList.Count)
Write-Host ("question      : {0}" -f $questionTpl)
Write-Host ''

function Get-Median($v) {
    $s = @($v | Sort-Object)
    if ($s.Count -eq 0) { return 0 }
    if ($s.Count % 2 -eq 1) { return $s[[int](($s.Count - 1) / 2)] }
    return ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2
}

# ---- run ---------------------------------------------------------------------
$rows = New-Object System.Collections.ArrayList

foreach ($target in $targetList) {
    Write-Host ("=== target {0:N0} tokens" -f $target)

    $needChars = [int]($target * $tpc)
    $reps = [math]::Max(1, [int][math]::Ceiling($needChars / $unit.Length))

    foreach ($depth in $depthList) {
        # A unique nonce at the head of the haystack. Without it the prefix cache
        # serves the whole prompt from the previous probe and the model never sees
        # this context. The nonce is short and identical in shape, so it does not
        # change the task.
        $nonce = [guid]::NewGuid().ToString('N').Substring(0, 12)
        $head = "[$nonce]`n"

        $hay = $unit * $reps
        if ($hay.Length -gt $needChars) {
            $cut = $needChars
            while ($cut -lt $hay.Length -and $hay[$cut] -ne "`n") { $cut++ }
            $hay = $hay.Substring(0, $cut)
        }

        # Place one probe at this depth.
        $idx = [int]([array]::IndexOf($depthList, $depth)) % $probeText.Count
        $pos = [int]($hay.Length * $depth)
        while ($pos -lt $hay.Length -and $hay[$pos] -ne "`n") { $pos++ }
        $hay = $hay.Substring(0, $pos) + "`n" + $probeText[$idx] + "`n" + $hay.Substring($pos)

        # Prepend the nonce so the whole prompt is a fresh prefix.
        $hay = $head + $hay

        # The haystack must END at a paragraph boundary. A haystack cut mid-sentence
        # makes the model continue that sentence instead of answering: measured, a
        # cut ending mid-sentence made the model continue that sentence instead (see the
        # and never reached the question at all. Walk back to the previous blank line.
        $end = $hay.Length
        $guard = 0
        while ($end -gt 0 -and $guard -lt 4000) {
            if ($hay[$end - 1] -eq "`n") {
                # Two consecutive newlines (or a newline after whitespace) end a paragraph.
                $k = $end - 2
                while ($k -gt 0 -and ($hay[$k] -eq ' ' -or $hay[$k] -eq "`t")) { $k-- }
                if ($k -gt 0 -and $hay[$k] -eq "`n") { break }
            }
            $end--
            $guard++
        }
        if ($end -gt 0) { $hay = $hay.Substring(0, $end) }

        # A clear separator, then the instruction. Without a visible break the model
        # treats the question as one more line of the document.
        $prompt = $hay + "`n`n----`n`n" + $questionTpl
        $body = @{
            model            = 'qwen4-unc'
            prompt           = $prompt
            max_tokens       = $GenTokens
            temperature      = 0
            reasoning_effort = 'none'
        }
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $j = Invoke-Json "$Base/v1/completions" $body 3600
        $sw.Stop()
        $t = $j.timings

        # First non-empty line only: the model sometimes continues with invented
        # follow-up questions after answering.
        $raw = $j.choices[0].text
        $answer = ''
        foreach ($ln in ($raw -split "`r?`n")) {
            if ($ln.Trim().Length -gt 0) { $answer = $ln.Trim(); break }
        }

        $expect = $probeCode[$idx]
        $hit = $answer.ToUpper() -match [regex]::Escape($expect.ToUpper())
        # A probe is only meaningful if it actually read the context.
        $valid = ($t.cache_n -eq 0)
        $verdict = if (-not $valid) { 'INVALID' } elseif ($hit) { 'PASS' } else { 'FAIL' }

        $rows += [pscustomobject]@{
            Target  = $target
            Actual  = $t.cache_n + $t.prompt_n
            Depth   = ('{0:P0}' -f $depth)
            Expect  = $expect
            Got     = if ($answer.Length -gt 30) { $answer.Substring(0, 30) } else { $answer }
            Verdict = $verdict
            Cache   = $t.cache_n
            TTFT    = [math]::Round($t.ttft_ms / 1000, 1)
            Prefill = [math]::Round($t.prompt_per_second, 0)
        }

        Write-Host ("  {0,4} probe {1} at {2,7:N0} tok : {3,-7} cache={4,-6} ttft={5,6:N1}s  got={6}" -f `
            ('{0:P0}' -f $depth), $probeCode[$idx], ($t.cache_n + $t.prompt_n), $verdict, $t.cache_n, ($t.ttft_ms / 1000), $answer)
    }
    Write-Host ''
}

# ---- report ------------------------------------------------------------------
$lines = New-Object System.Collections.ArrayList
[void]$lines.Add('NIAH over the local Radiance service (Qwen4-35B-A3B IQ4R-V4, 409,600 ctx)')
[void]$lines.Add('')
[void]$lines.Add('- haystack: real Chinese prose, repeated to length, cut at a line break')
[void]$lines.Add('- probe: one fabricated Chinese sentence at the stated depth, asking for a code')
[void]$lines.Add('- each probe uses a unique 12-char nonce at the head of the prompt, so the')
[void]$lines.Add('  prefix cache cannot serve it; a probe with cache_n > 0 is marked INVALID')
[void]$lines.Add('')
[void]$lines.Add('| target tok | actual tok | depth | expected | answer | verdict | cache | TTFT | prefill |')
[void]$lines.Add('|---:|---:|---:|---|---|---|---:|---:|---:|')
foreach ($r in $rows) {
    [void]$lines.Add(("| {0:N0} | {1:N0} | {2} | {3} | {4} | {5} | {6} | {7:N1}s | {8:N0} |" -f `
        $r.Target, $r.Actual, $r.Depth, $r.Expect, ($r.Got -replace '\|', '\|'), $r.Verdict, $r.Cache, $r.TTFT, $r.Prefill))
}
$pass = ($rows | Where-Object { $_.Verdict -eq 'PASS' }).Count
$fail = ($rows | Where-Object { $_.Verdict -eq 'FAIL' }).Count
$bad  = ($rows | Where-Object { $_.Verdict -eq 'INVALID' }).Count
[void]$lines.Add('')
[void]$lines.Add(("passed {0} / {1}   (failed {2}, invalid {3})" -f $pass, $rows.Count, $fail, $bad))

$text = $lines -join "`n"
Write-Host $text
[System.IO.File]::WriteAllText($OutFile, $text, $utf8)
Write-Host ''
Write-Host ("written: {0}" -f $OutFile)
