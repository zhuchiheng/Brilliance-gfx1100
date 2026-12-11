# Split a long Chinese novel into chapter files plus an index, so an agent can
# retrieve the relevant chapters instead of feeding the whole book into the prompt.
#
# Why: this engine's context is 409,600 tokens and Chinese costs about 0.71
# tokens per character, so roughly 580,000 characters fit. A million-character
# book is ~712K tokens and is refused with HTTP 400 context_length_exceeded.
# Even a book that fits costs 70-80 s of prefill per question and decodes at
# ~38 tok/s at that size. Chapters of 20-50K tokens keep every request in the
# fast range (150+ tok/s) and let several be handled in parallel.
#
# Encoding of the SOURCE book: these Calibre exports are GB18030, not UTF-8, so
# the encoding is detected rather than assumed.
#
# Encoding of THIS SCRIPT: pure ASCII, on purpose. Windows PowerShell 5.1 reads a
# .ps1 with no BOM using the system ANSI code page -- 936 (GBK) on a Chinese
# install -- so Chinese literals in a UTF-8 no-BOM script arrive mangled and the
# chapter regex silently matches nothing. Every CJK character below is therefore
# written as a \uXXXX escape inside a single-quoted PowerShell string, which the
# regex engine resolves at match time and no code page can break.
#
# Usage:
#   powershell -File split-novel.ps1 -Path "D:\books\...\book.txt" -OutDir "D:\work\book"
#   powershell -File split-novel.ps1 -Path <book.txt> -OutDir <dir> -MaxChapterChars 60000

param(
    [Parameter(Mandatory)][string]$Path,
    [Parameter(Mandatory)][string]$OutDir,
    # Chapters longer than this are split further, so one chapter cannot blow the
    # context budget on its own. 60,000 chars is ~43K tokens at the measured ratio.
    [int]$MaxChapterChars = 60000,
    [switch]$KeepTiny
)

$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false

# ---- chapter heading patterns, all ASCII source ------------------------------
# Escapes used below, spelled out so the file stays pure ASCII:
#   chapter  \u7B2C  \u7AE0      roll/part  \u56DE \u8282 \u5377 \u7BC7
#   numerals \u96F6 \u4E00 \u4E8C \u4E09 \u56DB \u4E94 \u516D \u4E03 \u516B \u4E5D
#            \u5341 \u767E \u5343 \u4E07 \u3007  0-9
#   stops    \u3002 \uFF01 \uFF1F  (full-width period, !, ?)
# a body sentence that merely contains the characters for "chapter 12" matches,
# and on the sample book that produced 1418 "chapters" out of 95 real headings --
# the rest were prose. The tail allows the usual " title (part 3)" padding but
# stops at sentence punctuation, so a sentence is never taken for a heading.
# Escapes for the sentence stops are \u3002 \uFF01 \uFF1F.
$RE_CHAPTER_CN = '^\u7B2C[\u96F6\u4E00\u4E8C\u4E09\u56DB\u4E94\u516D\u4E03\u516B\u4E5D\u5341\u767E\u5343\u4E07\u30070-9]{1,12}[\u7AE0\u56DE\u8282\u5377\u7BC7][^\u3002\uFF01\uFF1F]{0,50}$'
$RE_CHAPTER_EN = '^Chapter\s+[0-9IVXLC]{1,8}[^.!?]{0,50}$'
# No "1. Title" rule on purpose: a numbered list inside the body ("1. HSBC
# 292.72 billion HKD") matches it, and on the sample book that turned 95 real
# headings into 151 -- the extra 56 were table rows. A book whose chapters are
# genuinely numbered that way needs a different cue, not a looser pattern.

# ---- read with the right encoding -------------------------------------------
function Read-TextAuto([string]$file) {
    $bytes = [System.IO.File]::ReadAllBytes($file)
    if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) {
        return @{ Text = [System.Text.Encoding]::UTF8.GetString($bytes, 3, $bytes.Length - 3); Encoding = 'UTF-8 BOM' }
    }
    if ($bytes.Length -ge 2 -and $bytes[0] -eq 0xFF -and $bytes[1] -eq 0xFE) {
        return @{ Text = [System.Text.Encoding]::Unicode.GetString($bytes, 2, $bytes.Length - 2); Encoding = 'UTF-16 LE' }
    }
    # A valid UTF-8 file decodes without replacement characters; a GB18030 one
    # usually does not.
    $asUtf8 = [System.Text.Encoding]::UTF8.GetString($bytes)
    if ($asUtf8.IndexOf([char]0xFFFD) -lt 0) { return @{ Text = $asUtf8; Encoding = 'UTF-8' } }
    $gb = [System.Text.Encoding]::GetEncoding('GB18030')
    return @{ Text = $gb.GetString($bytes); Encoding = 'GB18030' }
}

# Strip ASCII whitespace and U+3000 IDEOGRAPHIC SPACE from both ends.
function Get-Trimmed([string]$s) {
    $t = $s.Trim()
    while ($t.Length -gt 0 -and [int][char]$t[0] -eq 0x3000) { $t = $t.Substring(1) }
    while ($t.Length -gt 0 -and [int][char]$t[$t.Length - 1] -eq 0x3000) { $t = $t.Substring(0, $t.Length - 1) }
    return $t.Trim()
}

function Test-ChapterLine {
    param([string]$text)
    $t = Get-Trimmed $text
    if ($t.Length -eq 0) { return $false }
    # A heading is short; body text that merely mentions a chapter number is not.
    if ($t.Length -gt 80) { return $false }
    if ($t -match $RE_CHAPTER_CN) { return $true }
    if ($t -match $RE_CHAPTER_EN) { return $true }
    return $false
}

# ---- main --------------------------------------------------------------------
if (-not (Test-Path $Path)) { throw "no such file: $Path" }
$read = Read-TextAuto $Path
$text = $read.Text

$text = $text -replace "`r`n", "`n" -replace "`r", "`n"
$lines = $text -split "`n"

Write-Host ("file      : {0}" -f (Split-Path $Path -Leaf))
Write-Host ("encoding  : {0}" -f $read.Encoding)
Write-Host ("chars     : {0:N0}" -f $text.Length)
Write-Host ("lines     : {0:N0}" -f $lines.Count)

# Group lines into chapters.
$chapters = New-Object System.Collections.ArrayList
$curTitle = '(front matter)'
$curLines = New-Object System.Collections.ArrayList
foreach ($ln in $lines) {
    if (Test-ChapterLine $ln) {
        if ($curLines.Count -gt 0) {
            [void]$chapters.Add([pscustomobject]@{ Title = $curTitle; Body = ($curLines -join "`n") })
        }
        $curTitle = Get-Trimmed $ln
        $curLines = New-Object System.Collections.ArrayList
    } else {
        [void]$curLines.Add($ln)
    }
}
if ($curLines.Count -gt 0) {
    [void]$chapters.Add([pscustomobject]@{ Title = $curTitle; Body = ($curLines -join "`n") })
}

Write-Host ("chapters  : {0}" -f $chapters.Count)

if ($chapters.Count -le 1) {
    Write-Warning 'no chapter headings matched; falling back to fixed-size parts'
    $chapters = New-Object System.Collections.ArrayList
    $part = 0
    for ($i = 0; $i -lt $text.Length; $i += $MaxChapterChars) {
        $part++
        $len = [math]::Min($MaxChapterChars, $text.Length - $i)
        [void]$chapters.Add([pscustomobject]@{
            Title = ("part {0:000}" -f $part)
            Body  = $text.Substring($i, $len)
        })
    }
}

# ---- write chapter files -----------------------------------------------------
if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Path $OutDir -Force | Out-Null }
$chapDir = Join-Path $OutDir 'chapters'
if (-not (Test-Path $chapDir)) { New-Item -ItemType Directory -Path $chapDir -Force | Out-Null }

$index = New-Object System.Collections.ArrayList
$seq = 0
foreach ($ch in $chapters) {
    $body = $ch.Body.Trim()
    if (-not $KeepTiny -and $body.Length -lt 200) { continue }

    # A chapter over the cap becomes several files, split on paragraph boundaries
    # so no sentence is cut in half.
    $pieces = New-Object System.Collections.ArrayList
    if ($body.Length -le $MaxChapterChars) {
        [void]$pieces.Add($body)
    } else {
        $buf = ''
        foreach ($p in ($body -split "`n")) {
            if (($buf.Length + $p.Length + 1) -gt $MaxChapterChars -and $buf.Length -gt 0) {
                [void]$pieces.Add($buf.Trim())
                $buf = ''
            }
            $buf += $p + "`n"
        }
        if ($buf.Trim().Length -gt 0) { [void]$pieces.Add($buf.Trim()) }
    }

    for ($k = 0; $k -lt $pieces.Count; $k++) {
        $seq++
        $suffix = if ($pieces.Count -gt 1) { "-{0}" -f ($k + 1) } else { '' }
        $name = '{0:000}{1}.txt' -f $seq, $suffix
        $file = Join-Path $chapDir $name
        [System.IO.File]::WriteAllText($file, $pieces[$k], $utf8)
        [void]$index.Add([pscustomobject]@{
            Seq    = $seq
            File   = "chapters/$name"
            Title  = $ch.Title
            Part   = if ($pieces.Count -gt 1) { "$($k + 1)/$($pieces.Count)" } else { '' }
            Chars  = $pieces[$k].Length
            EstTok = [math]::Round($pieces[$k].Length * 0.71)
        })
    }
}

# ---- index -------------------------------------------------------------------
$totalChars = ($index | Measure-Object -Property Chars -Sum).Sum
$totalTok = ($index | Measure-Object -Property EstTok -Sum).Sum

$csv = Join-Path $OutDir 'index.csv'
$index | Export-Csv -Path $csv -NoTypeInformation -Encoding UTF8

$md = New-Object System.Collections.ArrayList
[void]$md.Add("# $(Split-Path $Path -Leaf)")
[void]$md.Add('')
[void]$md.Add(("- source encoding: {0}" -f $read.Encoding))
[void]$md.Add(("- chapters: {0}" -f $index.Count))
[void]$md.Add(("- characters: {0:N0} (about {1:N0} tokens at 0.71 tokens/char)" -f $totalChars, $totalTok))
if ($totalTok -gt 409600) {
    [void]$md.Add(("- the whole book is OVER this engine's 409,600-token context; read it in chapters"))
} else {
    [void]$md.Add(("- the whole book fits this engine's 409,600-token context, but chapters are still faster"))
}
[void]$md.Add('')
[void]$md.Add('| # | file | title | chars | ~tokens | opening |')
[void]$md.Add('|---:|---|---|---:|---:|---|')
foreach ($e in $index) {
    $full = Join-Path $OutDir $e.File
    $opening = ''
    if (Test-Path $full) {
        $head = [System.IO.File]::ReadAllText($full, $utf8)
        $opening = ($head -replace "`r?`n", ' ').Trim()
        if ($opening.Length -gt 40) { $opening = $opening.Substring(0, 40) }
        $opening = $opening -replace '\|', '\|'
    }
    $title = $e.Title -replace '\|', '\|'
    [void]$md.Add(("| {0} | {1} | {2} | {3:N0} | {4:N0} | {5} |" -f $e.Seq, $e.File, $title, $e.Chars, $e.EstTok, $opening))
}
[System.IO.File]::WriteAllText((Join-Path $OutDir 'INDEX.md'), ($md -join "`n"), $utf8)

Write-Host ''
Write-Host ("written   : {0} chapter files" -f $index.Count)
Write-Host ("total     : {0:N0} chars, about {1:N0} tokens" -f $totalChars, $totalTok)
Write-Host ("index     : {0}" -f (Join-Path $OutDir 'INDEX.md'))
Write-Host ("            {0}" -f $csv)
