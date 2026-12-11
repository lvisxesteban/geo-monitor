<#
.SYNOPSIS
    Registra, actualiza o elimina la tarea programada diaria en Windows Task Scheduler
    para el Monitor Geodésico Norte Grande (`scripts/update_daily.py`).

.EXAMPLE
    # Registrar o actualizar (todos los días a las 07:30 hora local)
    powershell -ExecutionPolicy Bypass -File scripts/register_daily_task.ps1

.EXAMPLE
    # Cambiar hora de ejecución
    powershell -ExecutionPolicy Bypass -File scripts/register_daily_task.ps1 -Time "08:00"

.EXAMPLE
    # Eliminar tarea programada
    powershell -ExecutionPolicy Bypass -File scripts/register_daily_task.ps1 -Unregister
#>

[CmdletBinding()]
param(
    [string]$TaskName = "GeoMonitor-DailyUpdate",
    [string]$Time = "07:30",
    [switch]$WithMolchan,
    [switch]$Unregister
)

$ErrorActionPreference = "Stop"

if ($Unregister) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($null -ne $existing) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "[OK] Tarea programada '$TaskName' eliminada." -ForegroundColor Yellow
    } else {
        Write-Host "[INFO] La tarea '$TaskName' no existe." -ForegroundColor Cyan
    }
    exit 0
}

# Resolver raíz del repositorio y ejecutable uv
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$UvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($null -eq $UvCmd) {
    throw "No se encontró 'uv' en el PATH. Instálalo o agrega su carpeta al PATH de usuario."
}
$UvPath = $UvCmd.Source

$ArgList = "run python scripts/update_daily.py --force-refresh"
if ($WithMolchan) {
    $ArgList += " --with-molchan"
}

$Action = New-ScheduledTaskAction `
    -Execute $UvPath `
    -Argument $ArgList `
    -WorkingDirectory $RepoRoot

$Trigger = New-ScheduledTaskTrigger -Daily -At $Time

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Actualización diaria automatizada del Monitor Geodésico Norte Grande (DuckDB + Caché Streamlit)." `
    -Force | Out-Null

Write-Host ""
Write-Host "[OK] Tarea programada '$TaskName' registrada/actualizada." -ForegroundColor Green
Write-Host "  Hora local   : $Time (diaria)"
Write-Host "  Directorio   : $RepoRoot"
Write-Host "  Comando      : $UvPath $ArgList"
Write-Host ""
Write-Host "Comandos útiles:" -ForegroundColor Cyan
Write-Host "  Probar ahora : Start-ScheduledTask -TaskName '$TaskName'"
Write-Host "  Ver estado   : Get-ScheduledTaskInfo -TaskName '$TaskName'"
Write-Host "  Eliminar     : powershell -ExecutionPolicy Bypass -File scripts/register_daily_task.ps1 -Unregister"