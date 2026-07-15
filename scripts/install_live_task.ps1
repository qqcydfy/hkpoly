param(
    [string]$TaskName = "HKO-Max-Temp-Live-Collector",
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$EnvironmentName = "lcc"
)

$ErrorActionPreference = "Stop"
$condaExe = $env:CONDA_EXE
if (-not $condaExe -or -not (Test-Path -LiteralPath $condaExe)) {
    $condaCommand = Get-Command conda.exe -ErrorAction Stop
    $condaExe = $condaCommand.Source
}
$pythonOutput = & $condaExe run -n $EnvironmentName python -c "import sys; print(sys.executable)"
$python = $pythonOutput | Where-Object { $_ -match '\.exe$' } | Select-Object -Last 1
if (-not $python -or -not (Test-Path -LiteralPath $python)) {
    throw "Unable to resolve Python executable for Conda environment '$EnvironmentName'."
}

$arguments = @(
    "-m", "hko_max_temp", "live-collect",
    "--live-dir", (Join-Path $ProjectRoot "outputs\live"),
    "--model-dir", (Join-Path $ProjectRoot "outputs\models"),
    "--config", (Join-Path $ProjectRoot "live_config.toml")
) | ForEach-Object {
    if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
}

$action = New-ScheduledTaskAction `
    -Execute $python `
    -Argument ($arguments -join " ") `
    -WorkingDirectory $ProjectRoot
$trigger = New-ScheduledTaskTrigger -Daily -At 11:25AM
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Collect HKO observations and lock four daily maximum-temperature shadow predictions." `
    -Force | Out-Null

Write-Host "Installed scheduled task: $TaskName"
Write-Host "Python: $python"
Write-Host "Project: $ProjectRoot"
