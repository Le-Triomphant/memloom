# Register interactive 10-minute short-lived maintenance task for memloom
# Pure ASCII for full PS 5.1 + pwsh 7 compatibility.
param(
    [string]$TaskName = "MemloomTick",
    [string]$RootDir = "",
    [int]$IntervalMinutes = 10
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RootDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:MEMLOOM_HOME)) {
        $RootDir = $env:MEMLOOM_HOME
    } elseif (-not [string]::IsNullOrWhiteSpace($env:AGENT_MEMORY_HOME)) {
        $RootDir = $env:AGENT_MEMORY_HOME
    } else {
        $RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    }
}

$Pythonw = Join-Path $RootDir ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $Pythonw)) {
    $Pythonw = Join-Path $RootDir ".venv\Scripts\python.exe"
}
if (-not (Test-Path $Pythonw)) {
    throw "Python executable not found under $RootDir\.venv\Scripts"
}

$VbsLauncher = Join-Path $RootDir "scripts\run_tick_hidden.vbs"
$VbsContent = @"
' Hidden launcher for memloom maintenance tick (avoids console popup from pythonw trampoline)
Option Explicit
Dim shell, rc
Set shell = CreateObject("WScript.Shell")
shell.CurrentDirectory = "$RootDir"
rc = shell.Run("""$Pythonw"" -m agent_memory.tick --root ""$RootDir""", 0, True)
WScript.Quit rc
"@
Set-Content -Path $VbsLauncher -Value $VbsContent -Encoding ASCII

$Wscript = Join-Path $env:SystemRoot "System32\wscript.exe"
$Action = New-ScheduledTaskAction `
    -Execute $Wscript `
    -Argument "//B //Nologo `"$VbsLauncher`"" `
    -WorkingDirectory $RootDir

$Trigger = New-ScheduledTaskTrigger `
    -Once `
    -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes) `
    -RepetitionDuration (New-TimeSpan -Days 3650)

$Principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Limited

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 5) `
    -Hidden

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Principal $Principal `
    -Settings $Settings `
    -Description "memloom 10-min interactive idle/backfill tick (zero resident RAM)" `
    -Force | Out-Null

Write-Output "REGISTERED_TASK: $TaskName ($Pythonw every ${IntervalMinutes}m, Interactive session)"
