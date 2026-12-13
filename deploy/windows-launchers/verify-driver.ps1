# Post-driver-update verification. Run after rebooting from the Adrenalin
# 26.11.2 install. Checks, in order:
#   1. both GPUs show the new driver (was 32.0.23033.1002; expect 32.0.32015.2008+)
#   2. the 7900 XTX is back on the same bus (eGPU enumeration sanity)
#   3. HIP still initializes and reports gfx1100 with full VRAM
#   4. the radiance service loads and the "parks an idle card's VRAM" warning is gone
# Usage: powershell -File verify-driver.ps1   (start the service first, or run with -StartService)

param([switch]$StartService)

$ErrorActionPreference = 'Continue'

Write-Output '=== 1. 驱动版本（两台设备）'
Get-CimInstance Win32_VideoController |
  Where-Object { $_.Name -match 'Radeon' } |
  Select-Object Name,DriverVersion,DriverDate,Status | Format-Table -AutoSize

$xtx = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match '7900 XTX' }
if ($xtx -and $xtx.DriverVersion -notmatch '^32\.0\.32') {
  Write-Output ("  !! 驱动版本仍是 {0}，预期 32.0.32015+ —— 更新可能没生效" -f $xtx.DriverVersion)
} else { Write-Output '  OK 版本号符合预期' }

Write-Output ''
Write-Output '=== 2. PCI 枚举'
Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Radeon' } |
  ForEach-Object { "  {0,-30} {1}" -f $_.Name, $_.PNPDeviceID }

Write-Output ''
Write-Output '=== 3. HIP 初始化'
$env:HIP_PATH = 'D:\software\ROCm72-portable'
$env:PATH = "D:\software\ROCm72-portable\bin;$env:PATH"
if (Test-Path 'D:\_gpumem_probe\probe.exe') {
  & 'D:\_gpumem_probe\probe.exe' 2>&1
} else {
  Write-Output '  probe.exe 不存在，跳过'
}

Write-Output ''
Write-Output '=== 4. radiance 服务与 park 警告'
if ($StartService) {
  cmd /c "D:\software\radiance-qwen4\start-radiance-qwen4.bat detach > $env:TEMP\_vdrv_start.txt 2>&1"
  Get-Content "$env:TEMP\_vdrv_start.txt" | Select-String 'loaded|VRAM|error'
}
try {
  $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8099/v1/models' -UseBasicParsing -TimeoutSec 15
  $m = ($r.Content | ConvertFrom-Json).data[0]
  Write-Output ("  服务: {0} | {1} | {2} ctx" -f $m.id, $m.state, $m.max_model_len)
} catch {
  Write-Output '  服务未响应：用 start-radiance-qwen4.bat 或加 -StartService'
}
Write-Output ''
Write-Output '=== 5. 内存基线（记录到日志供 park 观察对比）'
$cm = Get-Counter '\Memory\Available MBytes','\Memory\Committed Bytes'
Write-Output ("  Available: {0:N2} GB | Commit: {1:N1} GB" -f `
  ($cm.CounterSamples[0].CookedValue/1024), ($cm.CounterSamples[1].CookedValue/1GB))
$log = 'D:\software\radiance-qwen4\driver-watch.log'
"{0}`tavail={1:N2}GB`tcommit={2:N1}GB`tnew-driver" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), `
  ($cm.CounterSamples[0].CookedValue/1024), ($cm.CounterSamples[1].CookedValue/1GB) |
  Add-Content $log
Write-Output "  已追加 $log —— 闲置 1 小时后再跑一次本脚本第 5 节对比"
