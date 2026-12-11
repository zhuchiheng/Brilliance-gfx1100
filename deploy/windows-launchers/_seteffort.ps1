# Set the reasoning effort in the Radiance YAML.
#
# The engine reads settings only from this file, so the effort has to live here
# rather than on the command line. It is a model-level key (next to min-p and the
# other sampler defaults), so it belongs under the model's block.
#
# Written as a standalone script and invoked with -File rather than inlined into
# the .bat: the YAML carries UTF-8 Chinese comments, and a nested PowerShell
# one-liner inside cmd mangles them. Reading and writing with an explicit
# UTF-8 encoding round-trips the file untouched.
param(
    [Parameter(Mandatory)][string]$Cfg,
    [Parameter(Mandatory)][string]$Effort
)

$e = $Effort.ToLowerInvariant()
$utf8 = New-Object System.Text.UTF8Encoding $false
$text = [System.IO.File]::ReadAllText($Cfg, $utf8)

# Normalise line endings so the split below is predictable.
$lines = [System.Collections.Generic.List[string]]($text -split "`r?`n")

# The model block is the line "  <name>:" under "models:". Find the first key at
# that indent whose children are the model's own settings.
$modelIdx = -1
$modelIndent = 0
for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match '^(\s{1,4})([A-Za-z0-9_.-]+):\s*$' -and $lines[$i] -notmatch '^\s*(models|server|memory|kv|reasoning)\s*:') {
        # A block whose next non-blank, non-comment line is indented deeper and
        # that sits after "models:" is the model entry.
        $modelIdx = $i
        $modelIndent = $matches[1].Length
        break
    }
}

if ($modelIdx -lt 0) {
    Write-Error "could not find the model block in $Cfg"
    exit 1
}

$childIndent = ' ' * ($modelIndent + 2)

# Replace an existing key anywhere in the file, else insert under the model.
$replaced = $false
for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match '^(\s+)reasoning-effort:\s') {
        $lines[$i] = $matches[1] + 'reasoning-effort: ' + $e
        $replaced = $true
        break
    }
}
if (-not $replaced) {
    $lines.Insert($modelIdx + 1, $childIndent + 'reasoning-effort: ' + $e)
}

[System.IO.File]::WriteAllText($Cfg, ($lines -join "`r`n"), $utf8)
Write-Host "reasoning-effort: $e"
