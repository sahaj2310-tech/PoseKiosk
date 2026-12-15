#requires -Version 5.1
<#
.SYNOPSIS
    Start and keep running the POSEKIOSK kiosk supervisor ("python -m posekiosk.supervisor") - kiosk mode.

.DESCRIPTION
    Used by the \POSEKIOSK\KioskSupervisor scheduled task (at kiosk logon + every minute) and, in Tier 3, as the kiosk
    user's shell. It:
      * finds the install root and the venv relative to this script (no venv activation, no PATH reliance);
      * checks the interpreter: venv launcher and base interpreter should be Authenticode-signed by the Python
        Software Foundation (Smart App Control admits them by signature, offline). A failed check is LOGGED and the
        kiosk starts anyway (deploy_env.ps1 and kiosk_apply.ps1 pre-flight already refuse unsigned interpreters;
        a false negative here, e.g. an offline chain check, must not keep an event kiosk dark). -RequireSignature
        makes it fatal (exit 20);
      * sets POSEKIOSK_DATA_DIR / POSEKIOSK_DATA_ROOT (default C:\ProgramData\POSEKIOSK), PYTHONNOUSERSITE, PYTHONUTF8 and clears
        PYTHONHOME / PYTHONPATH;
      * exits quietly when a supervisor already runs in this session (the every-minute trigger then costs nothing);
      * runs pythonw.exe -m posekiosk.supervisor (python.exe -X faulthandler with -Console) and waits. pythonw.exe gets
        no -X faulthandler: started without standard handles its sys.stderr is None and CPython then refuses to start
        (exit 1 at once); the supervisor writes its own fault dumps to log\supervisor.crash.log. On exit code 0 (an administrator stopped the
        kiosk) it signs out with -OnStop SignOut (escape hatch: hold Shift at the next sign-in) - but only when the
        supervisor ran at least 30 s: a supervisor that stops at once would otherwise drive an auto-logon /
        sign-out loop; on 3 (already running) it exits, on anything else it restarts with back-off 2, 5, 15, 60, 300 s;
      * logs its own decisions to <data dir>\log\run_kiosk.log (rotated at 1 MB).

    Exit codes: 0 stopped / already running, 20 interpreter missing (or not signed with -RequireSignature), 21 supervisor module missing,
    the supervisor's exit code with -NoRestart.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\run_kiosk.ps1 -DryRun
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\run_kiosk.ps1 -Console -NoRestart
#>
[CmdletBinding()]
param(
    [string]$InstallRoot,
    [string]$DataDir,
    [ValidateSet('SignOut', 'Exit')][string]$OnStop = 'Exit',
    [switch]$Console,
    [switch]$NoRestart,
    [switch]$SkipSignatureCheck,
    [switch]$RequireSignature,
    [switch]$DryRun,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$SupervisorArgs
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

if (-not $InstallRoot) { $InstallRoot = Split-Path -Parent $PSScriptRoot }
$InstallRoot = $InstallRoot.TrimEnd('\')
if (-not $DataDir) { $DataDir = $env:POSEKIOSK_DATA_DIR }
if (-not $DataDir) { $DataDir = Join-Path $env:ProgramData 'POSEKIOSK' }
$logDir = Join-Path $DataDir 'log'
$logFile = Join-Path $logDir 'run_kiosk.log'
$signer = 'Python Software Foundation'

function Write-KioskLog([string]$Message) {
    $line = '{0} [{1}] {2}' -f (Get-Date).ToString('s'), $PID, $Message
    if ($DryRun) { Write-Host $line; return }   # a dry run writes nothing
    if ($Console) { Write-Host $line }
    try {
        if (-not (Test-Path -LiteralPath $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
        if ((Test-Path -LiteralPath $logFile) -and (Get-Item -LiteralPath $logFile).Length -gt 1MB) {
            Move-Item -LiteralPath $logFile -Destination ($logFile + '.1') -Force
        }
        [System.IO.File]::AppendAllText($logFile, $line + "`r`n", [System.Text.Encoding]::UTF8)
    } catch { }
}

function Test-PsfSigned([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    try { $s = Get-AuthenticodeSignature -LiteralPath $Path -ErrorAction Stop } catch { return $false }
    return ($s.Status -eq 'Valid' -and $s.SignerCertificate -and $s.SignerCertificate.Subject -match $signer)
}

function Join-Arguments([string[]]$Arguments) {
    $out = @()
    foreach ($a in $Arguments) {
        if ($null -eq $a) { continue }
        if ($a -eq '') { $out += '""' } elseif ($a -notmatch '[\s"]') { $out += $a } else { $out += '"' + ($a -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"' }
    }
    return ($out -join ' ')
}

# ---------------------------------------------------------------------------------------------- interpreter
$venv = Join-Path $InstallRoot '.venv'
$exeName = if ($Console) { 'python.exe' } else { 'pythonw.exe' }
$python = Join-Path $venv ("Scripts\" + $exeName)
if (-not (Test-Path -LiteralPath $python)) { Write-KioskLog "FATAL interpreter not found: $python (run deploy_env.ps1)"; exit 20 }
$baseHome = $null
$cfg = Join-Path $venv 'pyvenv.cfg'
if (Test-Path -LiteralPath $cfg) {
    foreach ($line in [System.IO.File]::ReadAllLines($cfg)) { if ($line -match '^\s*home\s*=\s*(.+?)\s*$') { $baseHome = $Matches[1] } }
}
if (-not $SkipSignatureCheck) {
    $checks = @($python)
    if ($baseHome) { $checks += (Join-Path $baseHome $exeName) }
    foreach ($p in $checks) {
        if (Test-PsfSigned $p) { continue }
        if ($RequireSignature) { Write-KioskLog "FATAL interpreter not Authenticode-signed by the $signer`: $p (Smart App Control may block it; rebuild with deploy_env.ps1)"; exit 20 }
        Write-KioskLog "WARNING interpreter signature not confirmed as $signer`: $p - starting anyway (if Smart App Control blocks it, kiosk_status.ps1 shows event 3077)"
    }
}
$minStopUptime = 30
$supervisorMain = Join-Path $InstallRoot 'posekiosk\supervisor\__main__.py'
$supervisorPresent = Test-Path -LiteralPath $supervisorMain
if (-not $supervisorPresent -and -not $DryRun) {
    Write-KioskLog "FATAL $supervisorMain is missing: the supervisor is not installed"
    exit 21
}

# ---------------------------------------------------------------------------------------------- environment
$env:POSEKIOSK_DATA_DIR = $DataDir
$env:POSEKIOSK_DATA_ROOT = $DataDir
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
# No -X faulthandler for pythonw.exe: without standard handles sys.stderr is None and the interpreter exits with 1
# before running anything (found 2026-12-14). The supervisor's own fault log (log\supervisor.crash.log) covers it.
$pyFlags = if ($Console) { @('-X', 'faulthandler') } else { @() }
$argv = $pyFlags + @('-m', 'posekiosk.supervisor', '--data-dir', $DataDir) + @($SupervisorArgs | Where-Object { $_ })
$argString = Join-Arguments $argv

if ($DryRun) {
    Write-Host "install root : $InstallRoot"
    Write-Host "interpreter  : $python (base $baseHome) - PSF signature checked: $(-not $SkipSignatureCheck)"
    Write-Host "data dir     : $DataDir (POSEKIOSK_DATA_DIR, POSEKIOSK_DATA_ROOT)"
    Write-Host "command      : `"$python`" $argString"
    Write-Host "working dir  : $InstallRoot"
    Write-Host "on stop (0)  : $OnStop; restarts: $(-not $NoRestart)"
    Write-Host "supervisor   : $supervisorMain present: $supervisorPresent"
    Write-Host 'DRY RUN: nothing started.'
    if (-not $supervisorPresent) { exit 21 }
    exit 0
}

function Test-SupervisorRunning {
    $session = (Get-Process -Id $PID).SessionId
    try {
        $procs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -ErrorAction Stop)
    } catch { return $false }
    foreach ($p in $procs) {
        if ($p.ProcessId -eq $PID) { continue }
        if ([string]$p.CommandLine -match '-m\s+posekiosk\.supervisor' -and $p.SessionId -eq $session) { return $true }
    }
    return $false
}

if (Test-SupervisorRunning) { exit 0 }

# ---------------------------------------------------------------------------------------------- run loop
$backoff = @(2, 5, 15, 60, 300)
$crashes = New-Object System.Collections.Generic.List[datetime]
while ($true) {
    Write-KioskLog "start `"$python`" $argString (data $DataDir)"
    $startedAt = Get-Date
    if ($Console) { $p = Start-Process -FilePath $python -ArgumentList $argString -WorkingDirectory $InstallRoot -NoNewWindow -PassThru }
    else { $p = Start-Process -FilePath $python -ArgumentList $argString -WorkingDirectory $InstallRoot -PassThru }
    $null = $p.Handle   # keep the handle so ExitCode is available after the wait
    $p.WaitForExit()
    $code = $p.ExitCode
    $ranFor = [int]((Get-Date) - $startedAt).TotalSeconds
    Write-KioskLog "supervisor exited with $code after $ranFor s"
    if ($code -eq 0) {
        if ($OnStop -eq 'SignOut' -and $ranFor -lt $minStopUptime) {
            Write-KioskLog "stop after only $ranFor s: NOT signing out (with auto-logon an immediate stop would loop sign-out / sign-in); exiting"
        } elseif ($OnStop -eq 'SignOut') {
            Write-KioskLog 'stop requested by an administrator: signing out (hold Shift at the next sign-in to reach the administrator)'
            & (Join-Path $env:SystemRoot 'System32\shutdown.exe') /l
        }
        exit 0
    }
    if ($code -eq 3) { Write-KioskLog 'another supervisor already runs for this data root'; exit 0 }
    if ($NoRestart) { exit $code }
    $now = Get-Date
    $crashes.Add($now)
    while ($crashes.Count -gt 0 -and ($now - $crashes[0]).TotalMinutes -gt 30) { $crashes.RemoveAt(0) }
    if ($ranFor -gt 600) { $crashes.Clear(); $crashes.Add($now) }
    $wait = $backoff[[Math]::Min($crashes.Count, $backoff.Count) - 1]
    Write-KioskLog "restarting in $wait s (crash $($crashes.Count) in the last 30 min)"
    Start-Sleep -Seconds $wait
}
