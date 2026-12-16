#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: the 0.4.5 name of the RDNA4 consumer-card validation kit. Runs tools\validate-rdna4.ps1
  with the same arguments (-Model, -Qwen4Model, -Bus, -Port, -Out, -StepTimeoutMin,
  -IgnoreOtherProcesses) and exits with its status. docs\VALIDATE-RDNA4.md describes the kit.
#>
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'validate-rdna4.ps1') @args
exit $LASTEXITCODE
