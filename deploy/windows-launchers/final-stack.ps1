# FINAL STACK curve: i4r KV + xp shim + draft-hybrid + f16 snapshots, one pass.
# Sizes 16K..400K; haystacks from distinct material (formal md + biography + C++,
# never repeated); fresh nonce per call; every run must show cache_n=0; 1 warm call
# discarded + median of 3 (Floor index -- the correct median this time); engine
# timings; RAM sampled per size with a 4 GB abort guard.

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false
$Base = 'http://127.0.0.1:8099'
$Log  = 'D:\software\_novel_test\final-stack.log'

function Log($m) { if (-not $m) { $m = ' ' }; $l = ('{0}  {1}' -f (Get-Date -Format 'HH:mm:ss'), $m); Write-Output $l; Add-Content $Log $l -Encoding ASCII }
function Med($a) { $s = @($a | Sort-Object); if (-not $s.Count) { return 0 }; $s[[int][math]::Floor(($s.Count - 1) / 2)] }
function Invoke-Post($uri, $obj, $to) {
    $bytes = $utf8.GetBytes(($obj | ConvertTo-Json -Compress -Depth 10))
    (Invoke-WebRequest -Uri $uri -Method Post -Body $bytes -ContentType 'application/json; charset=utf-8' -UseBasicParsing -TimeoutSec $to).Content | ConvertFrom-Json
}

$script:keepaliveTouched = $false
$script:rows = @()

Set-Content $Log "=== final-stack start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding ASCII

try {
    try { schtasks /change /tn RadianceKeepAlive /disable 2>&1 | Out-Null; $script:keepaliveTouched = $true } catch {}

    # liveness -- GET ( /v1/models is GET-only; POST 405 was what killed run #1 )
    $state = ((Invoke-WebRequest "$Base/v1/models" -UseBasicParsing -TimeoutSec 10).Content | ConvertFrom-Json).data[0].state
    Log ("engine state: {0}" -f $state)
    if ($state -ne 'resident') { throw "engine not resident: $state" }

    # corpus
    $md = [System.IO.File]::ReadAllText('C:\Users\X\.dsh\profiles\desktop\node_modules\dsh-vibe-math\prompt-corpus-v2\formal-verify-v2.md', $utf8)
    $parts = @()
    foreach ($f in (Get-ChildItem 'D:\software\_novel_test\lijiacheng\chapters' -Filter '*.txt' | Sort-Object Name)) {
        $parts += [System.IO.File]::ReadAllText($f.FullName, $utf8)
    }
    $book = $parts -join "`n"
    $cpp  = [System.IO.File]::ReadAllText('D:\software\_brilliance_probe\libr3d\r3d_rows.cpp', $utf8)
    function CptOf([string]$text) {
        $start = [int]($text.Length * 0.4)
        $slice = $text.Substring($start, [math]::Min(20000, $text.Length - $start))
        $n = (Invoke-Post "$Base/tokenize" @{ model='qwen4-unc'; prompt=$slice } 300).tokens.Count
        return $slice.Length / [math]::Max(1, $n)
    }
    $sections = @(
        @{ T=$md;    C=(CptOf $md)   },
        @{ T=$book;  C=(CptOf $book) },
        @{ T=$cpp;   C=(CptOf $cpp)  }
    )
    foreach ($s in $sections) { Log ("section chars/token {0:N2} len {1:N0}" -f $s.C, $s.T.Length) }

    function Hay([int]$target) {
        $sb = New-Object System.Text.StringBuilder
        $want = $target
        foreach ($sec in $sections) {
            $secTok = $sec.T.Length / $sec.C
            if ($secTok -ge $want) {
                $take = [int]($want * $sec.C)
                [void]$sb.Append($sec.T.Substring(0, [math]::Min($take, $sec.T.Length)))
                $want = 0; break
            }
            [void]$sb.Append($sec.T); $want -= [int]$secTok
        }
        $h = $sb.ToString()
        $cut = $h.LastIndexOf("`n"); if ($cut -gt 0) { $h = $h.Substring(0, $cut) }
        return $h
    }

    $avail = (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue
    Log ("pre-test Available RAM: {0:N1} GB" -f ($avail/1024))
    if ($avail -lt 5120) { throw "RAM guard: only $([math]::Round($avail/1024,1)) GB" }

    foreach ($target in @(16000, 64000, 128000, 256000, 384000, 400000)) {
        $hay = Hay $target
        Log ("--- target {0:N0} (chars {1:N0})" -f $target, $hay.Length)
        $tt=@(); $pf=@(); $de=@(); $act=0; $valid=0
        for ($i = 0; $i -le 3; $i++) {
            $nonce = [guid]::NewGuid().ToString('N').Substring(0,12)
            $j = Invoke-Post "$Base/v1/completions" @{ model='qwen4-unc'; prompt="[$nonce]`n$hay"; max_tokens=256; temperature=0; ignore_eos=$true; reasoning_effort='none' } 1800
            $t = $j.timings
            if ($i -eq 0) { Log ("  warm: ttft {0:N1}s" -f ($t.ttft_ms/1000)); continue }
            if ($t.cache_n -ne 0) { Log ("  run{1}: INVALID cache={0}" -f $t.cache_n, $i); continue }
            $tt += [double]($t.ttft_ms/1000); $pf += [double]$t.prompt_per_second; $de += [double]$t.predicted_per_second
            $act = $t.cache_n + $t.prompt_n; $valid++
            Log ("  run{1}: ttft {0:N1}s" -f ($t.ttft_ms/1000), $i)
        }
        $r = [pscustomobject]@{ Tok=$act; TTFT=[math]::Round((Med $tt),1); PF=[math]::Round((Med $pf),0); DEC=[math]::Round((Med $de),1); N=$valid }
        $script:rows += $r
        $ram = (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue/1024
        Log ("  {0,7:N0} tok | TTFT {1,6:N1}s | prefill {2,6:N0} | decode {3,6:N1} | n={4} | RAM {5:N1}GB" -f $r.Tok, $r.TTFT, $r.PF, $r.DEC, $r.N, $ram)
        if ($ram -lt 4) { Log 'RAM below 4 GB -- aborting ladder'; break }
    }

    $st = (Invoke-WebRequest "$Base/stats" -UseBasicParsing -TimeoutSec 20).Content | ConvertFrom-Json
    $pos = ($st.draft_positions | ForEach-Object { [math]::Round($_.rate*100) }) -join '/'
    Log ("draft positions acc: {0}  ceiling: {1}" -f $pos, $st.draft_ceiling)
    Log '=== SUMMARY (afternoon serial-i8 ref: 256K 87.4/2,720/174)'
    $script:rows | Format-Table -AutoSize | Out-String -Width 140 | ForEach-Object { $_ -split "`r?`n" | ForEach-Object { Log $_ } }
    Log 'FINAL-STACK DONE'
}
catch {
    Log ('FATAL: ' + $_.Exception.Message)
    foreach ($tr in (($_.ScriptStackTrace -split "`n") | Select-Object -First 3)) { Log ('  at ' + $tr.Trim()) }
}
finally {
    if ($script:keepaliveTouched) { try { schtasks /change /tn RadianceKeepAlive /enable 2>&1 | Out-Null } catch {} }
}
