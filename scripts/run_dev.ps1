#requires -Version 5.1
<#
.SYNOPSIS
    Start the POSEKIOSK kiosk for development: windowed preview, project data folder, developer options.

.DESCRIPTION
    Finds the venv relative to this script (no activation needed) and starts, in this console:

      -Mode supervisor  python -m posekiosk.supervisor --data-dir <var> --no-maintenance-screen, with the app child
                        replaced by "-m posekiosk.app --preview [WxH]" (unless -Fullscreen)
      -Mode direct      python -m posekiosk.engine in its own console window, then python -m posekiosk.app --preview here;
                        both get the same private pipe address and key; the engine is stopped when the app exits
      -Mode app         python -m posekiosk.app --sim <scenario> --preview: no camera, no engine (-Sim, default tour)
      -Mode auto        supervisor when posekiosk\supervisor\__main__.py exists, otherwise direct (default)

    POSEKIOSK_DATA_DIR defaults to <project>\var (development data, never C:\ProgramData\POSEKIOSK).
    The interpreter signature is checked and reported but, unlike run_kiosk.ps1, only warned about.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_dev.ps1
.EXAMPLE
    scripts\run_dev.ps1 -Mode app -Sim duel
.EXAMPLE
    scripts\run_dev.ps1 -Mode direct -Camera e-CAM -VerboseLog -DryRun
#>
[CmdletBinding()]
param(
    [ValidateSet('auto', 'supervisor', 'direct', 'app')][string]$Mode = 'auto',
    [string]$Sim = 'tour',
    [string]$Preview = '',
    [switch]$Fullscreen,
    [string]$DataDir,
    [string]$Camera,
    [ValidateSet('', 'lite', 'full', 'heavy')][string]$Variant = '',
    [switch]$VerboseLog,
    [string[]]$AppArgs = @(),
    [string[]]$EngineArgs = @(),
    [switch]$DryRun
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not $DataDir) { $DataDir = Join-Path $root 'var' }

function Join-Arguments([string[]]$Arguments) {
    $out = @()
    foreach ($a in $Arguments) {
        if ($null -eq $a) { continue }
        if ($a -eq '') { $out += '""' } elseif ($a -notmatch '[\s"]') { $out += $a } else { $out += '"' + ($a -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"' }
    }
    return ($out -join ' ')
}

function ConvertTo-JsonList([string[]]$Items) {
    return '[' + ((@($Items) | ForEach-Object { '"' + ($_ -replace '\\', '\\' -replace '"', '\"') + '"' }) -join ',') + ']'
}

if (-not (Test-Path -LiteralPath $python)) { Write-Host "No venv interpreter at $python"; exit 20 }
$sig = Get-AuthenticodeSignature -LiteralPath $python
$signed = ($sig.Status -eq 'Valid' -and $sig.SignerCertificate -and $sig.SignerCertificate.Subject -match 'Python Software Foundation')
if (-not $signed) { Write-Warning "$python is not PSF-signed ($($sig.Status)); Smart App Control may block it. See PROJECT_CONTEXT section 2." }

if ($Mode -eq 'auto') {
    $Mode = if (Test-Path -LiteralPath (Join-Path $root 'posekiosk\supervisor\__main__.py')) { 'supervisor' } else { 'direct' }
}

$env:POSEKIOSK_DATA_DIR = $DataDir
$env:POSEKIOSK_DATA_ROOT = $DataDir
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue

$appArgv = @('-m', 'posekiosk.app')
if (-not $Fullscreen) { $appArgv += '--preview'; if ($Preview) { $appArgv += $Preview } }
if ($VerboseLog) { $appArgv += @('--log-level', 'DEBUG') }
$appArgv += @($AppArgs | Where-Object { $_ })

$engineArgv = @('-m', 'posekiosk.engine')
if ($Camera) { $engineArgv += @('--camera', $Camera) }
if ($Variant) { $engineArgv += @('--variant', $Variant) }
if ($VerboseLog) { $engineArgv += '--verbose' }
$engineArgv += @($EngineArgs | Where-Object { $_ })

function Start-Python([string[]]$Argv, [switch]$NewWindow) {
    $argString = Join-Arguments (@('-X', 'faulthandler') + $Argv)
    Write-Host ("> `"{0}`" {1}" -f $python, $argString)
    if ($DryRun) { return $null }
    if ($NewWindow) { return Start-Process -FilePath $python -ArgumentList $argString -WorkingDirectory $root -PassThru }
    return Start-Process -FilePath $python -ArgumentList $argString -WorkingDirectory $root -NoNewWindow -PassThru
}

Write-Host "POSEKIOSK development run - mode $Mode, data $DataDir, interpreter signed: $signed"
$code = 0
switch ($Mode) {
    'app' {
        $argv = @('-m', 'posekiosk.app', '--sim', $Sim) + @($appArgv | Select-Object -Skip 2)
        $p = Start-Python $argv
        if ($p) { $null = $p.Handle; $p.WaitForExit(); $code = $p.ExitCode }
    }
    'supervisor' {
        $argv = @('-m', 'posekiosk.supervisor', '--data-dir', $DataDir, '--no-maintenance-screen', '--child', ('app=' + (ConvertTo-JsonList $appArgv)))
        if ($Camera -or $Variant -or $VerboseLog -or $EngineArgs) { $argv += @('--child', ('engine=' + (ConvertTo-JsonList $engineArgv))) }
        $p = Start-Python $argv
        if ($p) { $null = $p.Handle; $p.WaitForExit(); $code = $p.ExitCode }
    }
    'direct' {
        $address = '\\.\pipe\posekiosk-dev-' + $PID
        $key = -join ((1..16) | ForEach-Object { '{0:x2}' -f (Get-Random -Maximum 256) })
        $env:POSEKIOSK_IPC_ADDR = $address; $env:POSEKIOSK_IPC_KEY = $key
        $env:POSEKIOSK_ENGINE_ADDRESS = $address; $env:POSEKIOSK_ENGINE_AUTHKEY = $key
        $engine = Start-Python (@($engineArgv) + @('--address', $address, '--authkey', $key, '--data-dir', $DataDir)) -NewWindow
        $p = Start-Python (@($appArgv) + @('--engine', $address, '--data-dir', $DataDir))
        if ($p) { $null = $p.Handle; $p.WaitForExit(); $code = $p.ExitCode }
        if ($engine -and -not $engine.HasExited) {
            Write-Host 'stopping the engine'
            try { Stop-Process -Id $engine.Id -Force -ErrorAction Stop } catch { }
        }
    }
}
if ($DryRun) { Write-Host 'DRY RUN: nothing started.' }
exit $code
