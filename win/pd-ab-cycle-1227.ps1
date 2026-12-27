# pd-ab-cycle-1227.ps1 -- one-shot: stop engine -> rebuild libr3d.dll -> run the
# moe_w4nl_probe pd sweep -> restart engine -> verify. The kernel compiles clean
# already (rehearsed); only the link/write needs the engine down (DLL lock).
# Usage: pwsh -NoProfile -File pd-ab-cycle-1227.ps1
$ErrorActionPreference = 'Continue'
. E:\software\_brilliance_probe\win\env.ps1

$dll   = 'E:\software\_brilliance_probe\build-win\hip\radiance_home\kernels\libr3d.dll'
$probe = 'E:\software\_brilliance_probe\deploy\windows-launchers\probe\moe_w4nl_probe.exe'
$stopbat = 'E:\software\radiance-qwen4\stop-radiance-qwen4.bat'
$log   = 'E:\software\_brilliance_probe\deploy\windows-launchers\probe\pd-sweep-1227.log'

Write-Host '=== STAGE 1: stop engine ==='
& $stopbat 2>&1 | Select-Object -Last 6
for ($i = 0; $i -lt 24; $i++) {
    Start-Sleep -Milliseconds 500
    if (-not (Get-Process radiance -ErrorAction SilentlyContinue)) { break }
}
Start-Sleep -Seconds 1
$still = Get-Process radiance -ErrorAction SilentlyContinue
Write-Host ("engine stopped: " + ($null -eq $still))

Write-Host '=== STAGE 2: backup + rebuild libr3d.dll ==='
Copy-Item $dll "$dll.pre-pd" -Force
Push-Location E:\software\_brilliance_probe\build-win\hip
& ninja -j 4 radiance_home/kernels/libr3d.dll 2>&1 | Select-Object -Last 6
$nk = $LASTEXITCODE
Pop-Location
if ($nk -ne 0) {
    Write-Host "REBUILD FAILED rc=$nk -- restoring backup DLL"
    Copy-Item "$dll.pre-pd" $dll -Force
} else {
    Write-Host 'REBUILD OK'
}

Write-Host '=== STAGE 3: probe pd sweep (iqr arm) ==='
Push-Location (Split-Path $probe)
& $probe $dll iqr 2>&1 | Tee-Object -FilePath $log
Pop-Location

Write-Host '=== STAGE 4: restart engine (schtasks detach) ==='
$tr = 'cmd.exe /c "E:\software\radiance-qwen4\start-radiance-qwen4.bat" 8099 low detach'
schtasks /create /tn rad-restart-1227 /tr $tr /sc once /st 00:00 /f | Out-Null
schtasks /run  /tn rad-restart-1227 | Out-Null
$ready = $false
for ($i = 0; $i -lt 70; $i++) {
    Start-Sleep -Seconds 3
    try {
        $r = Invoke-WebRequest 'http://127.0.0.1:8099/v1/models' -UseBasicParsing -TimeoutSec 5
        if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch {}
}
schtasks /delete /tn rad-restart-1227 /f | Out-Null
Write-Host ("engine ready: " + $ready)
$p = Get-Process radiance -ErrorAction SilentlyContinue
if ($p) { Write-Host ("new engine PID " + $p.Id) }
Write-Host '=== DONE ==='