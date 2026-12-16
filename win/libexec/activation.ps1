function Select-BrlActivation([string[]]$Lines, $Catalog, [bool]$Cpu) {
  $stock = $Catalog | Where-Object project -eq 'radiance' | Select-Object -First 1
  $shadows = @($Catalog | Where-Object type -eq 'shadow-architecture')
  $selected = @(
    if ($Lines -match '^\s*looper-(mode|adapter|passes)\s*:') { $shadows }
    $overlays = @($Catalog | Where-Object type -eq 'private-overlay')
    $extensions = @($Catalog | Where-Object {
      -not $Cpu -and $_.type -eq 'dll' -and $_.kind -eq 'kernels' -and
      $_.install_home -ne $stock.install_home -and $_.project -notin $shadows.project
    })
    foreach ($row in ($overlays + $extensions)) {
      $kernel = [IO.Path]::GetFileNameWithoutExtension($row.files)
      if ($Lines -match ('^\s*kernels\s*:[^#]*\b' + [regex]::Escape($kernel) + '\b')) { $row }
    }
  )
  $kernels = @(
    if (-not $Cpu) {
      foreach ($line in $Lines) {
        if ($line -match '^  kernels\s*:\s*([^#]+)') {
          $Matches[1] -split ',' | ForEach-Object { $_.Trim().Trim('"', "'") } | Where-Object { $_ }
          break
        }
      }
    }
  )
  [pscustomobject]@{ Stock = $stock; Prepend = $selected; Kernels = $kernels; Cpu = $Cpu }
}

function Assert-BrlCpuKernels($Stock, $Bin, $Inherited) {
  $homes = @($Inherited, (Join-Path $Bin "..\share\$($Stock.install_home)"), (Join-Path $Bin "..\$($Stock.build_home)")) | Where-Object { $_ }
  $kdir = $homes | ForEach-Object { Join-Path $_ 'kernels' } | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
  if ($kdir) {
    $missing = @('libavx.dll', 'libref.dll' | Where-Object { -not (Test-Path -LiteralPath (Join-Path $kdir $_)) })
    if ($missing.Count) { throw "-Cpu serves with the CPU kernels, and $kdir has no $($missing -join ' or ')" }
  }
}

function Get-BrlKernelStem([string]$Name) {
  $stem = [IO.Path]::GetFileName($Name.Trim()) -replace '(?i)\.(dll|so)$', ''
  if ($stem.Length -gt 3 -and $stem.StartsWith('lib')) { $stem = $stem.Substring(3) }
  $stem.ToLowerInvariant()
}

function Resolve-BrlActivation($Selection, $Bin, $Inherited, $Profile, [bool]$Preview) {
  $stock = $Selection.Stock
  $homes = @(
    if ($Inherited) { $Inherited -split ';' | Where-Object { $_ } }
    else {
      @('..\share\brilliance', "..\$($stock.build_home)", "..\share\$($stock.install_home)") |
        ForEach-Object { Join-Path $Bin $_ } | Where-Object { Test-Path -LiteralPath $_ -PathType Container } |
        Select-Object -First 1 | ForEach-Object { (Resolve-Path -LiteralPath $_).Path }
    }
  )
  $labels = @{ ernie55 = 'ERNIE-5.5'; qwen4 = 'RadianceQwen4'; opencast = 'RadianceOpenCast' }
  $reason = $null
  foreach ($row in $Selection.Prepend) {
    $marker = "$($row.kind)\$($row.files)"
    $installed = "share\$($row.install_home)"
    $found = @((Join-Path $Bin "..\$installed"), (Join-Path $Bin "..\$($row.build_home)")) |
      Where-Object { Test-Path -LiteralPath (Join-Path $_ $marker) } | Select-Object -First 1
    $shadow = $row.type -eq 'shadow-architecture'
    $kernel = [IO.Path]::GetFileNameWithoutExtension($row.files)
    if (-not $found) {
      $location = "($installed beside bin\, with $marker)"
      if ($shadow) { throw "profile $Profile sets looper options, and this Brilliance has no Looper plugin home $location; see docs\LOOP.md" }
      if ($Selection.Cpu) { continue }
      $label = $labels[$row.project]
      if (-not $label) { $label = $row.project }
      $why = "profile $Profile names $kernel in kernels:, and this Brilliance has no $label plugin home $location"
      if (-not $Preview) { throw $why }
      Write-Warning "$why; a start would stop here"
      continue
    }
    $path = (Resolve-Path -LiteralPath $found).Path
    $homes = @($path) + @($homes | Where-Object { $_ -ne $path })
    $reason = if ($shadow) { 'the profile''s looper options (docs\LOOP.md)' }
              else { "the profile's kernels: list names $kernel (plugin\$($row.project))" }
  }
  $result = [pscustomobject]@{ Homes = $homes; Reason = $reason }
  if (-not $Selection.Kernels.Count -or -not $homes.Count) { return $result }
  if (@($homes | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Container) }).Count) { return $result }
  $kernelDirs = @($homes | ForEach-Object { [IO.Path]::Combine($_, 'kernels') } | Where-Object { Test-Path -LiteralPath $_ -PathType Container })
  if (-not $kernelDirs.Count) { return $result }
  $have = @{}
  foreach ($dir in $kernelDirs) {
    foreach ($file in Get-ChildItem -LiteralPath $dir -Filter '*.dll' -File) {
      $have[(Get-BrlKernelStem $file.Name)] = $true
    }
  }
  foreach ($name in $Selection.Kernels) {
    if ($have.ContainsKey((Get-BrlKernelStem $name))) { continue }
    $why = "profile $Profile needs the kernel plugin $name ($name.dll in its kernels: list), which is not in this Brilliance's plugin homes ($($kernelDirs -join '; ')). Extract the whole Brilliance ZIP again into a new folder; security software may have removed the file"
    if (-not $Preview) { throw $why }
    Write-Warning "$why; a start would stop here"
  }
  $result
}
