# Unregister memloom scheduled task
param(
    [string]$TaskName = "MemloomTick"
)

$ErrorActionPreference = "Stop"

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -eq $existing) {
    Write-Output "TASK_NOT_FOUND: $TaskName"
    exit 0
}

Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
Write-Output "UNREGISTERED_TASK: $TaskName"
