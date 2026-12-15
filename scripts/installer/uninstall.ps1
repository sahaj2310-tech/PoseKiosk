#requires -Version 5.1
<#
.SYNOPSIS
    POSEKIOSK 제거 / POSEKIOSK uninstaller. Started by UNINSTALL.cmd (elevated).

.DESCRIPTION
    Removes the installation folder (default C:\POSEKIOSK) and the shortcuts INSTALL.cmd created (the installing
    administrator's desktop and the all-users Start menu folder "POSEKIOSK").
    Keeps, unless asked:
      * C:\ProgramData\POSEKIOSK - settings, calibration, exercises, records, logs (-RemoveData deletes it, after typing
        the confirmation sentence);
    Never touches: Python 3.13 (remove it in Settings > Apps if wanted), C:\ProgramData\POSEKIOSK-Install (install logs),
    the protected vault C:\POSEKIOSK-Vault, the kiosk lock-down journal C:\ProgramData\POSEKIOSK-Provisioning.

    Refused while the kiosk lock-down is applied (a kiosk journal exists): undo it first with
    C:\POSEKIOSK\scripts\kiosk_undo.ps1 -Apply - removing C:\POSEKIOSK would also remove that undo tool and leave the kiosk
    task pointing at a missing script. -Force overrides (not recommended).

    Exit codes: 0 removed, 1 failed, 3 refused, 4 not elevated, 5 confirmation did not match.
#>
[CmdletBinding()]
param(
    [string]$Target = 'C:\POSEKIOSK',
    [string]$DataDir = (Join-Path $env:ProgramData 'POSEKIOSK'),
    [switch]$RemoveData,
    [string]$ConfirmationText,
    [string]$DesktopDir,
    [string]$StartMenuDir,
    [switch]$Force,
    [switch]$SkipElevationCheck
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$Target = $Target.TrimEnd('\')

function Say([string]$Ko, [string]$En) { Write-Host $Ko; if ($En) { Write-Host ('    ' + $En) } }
function Test-Elevated { return (New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator) }
function Remove-Tree([string]$Path) {
    <# Remove-Item, then rd /s /q with the \\?\ prefix: Windows PowerShell 5.1 cannot delete paths over 260 characters
       (the deepest PySide6 file is 196 characters below the install root, inside a .venv.old-<time>). #>
    try { Remove-Item -LiteralPath $Path -Recurse -Force -ErrorAction Stop; return }
    catch { $first = $_.Exception.Message }
    $full = [IO.Path]::GetFullPath($Path)
    $p = Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\cmd.exe') -ArgumentList ('/d /c rd /s /q "\\?\' + $full + '" 2>nul') -Wait -NoNewWindow -PassThru
    if (Test-Path -LiteralPath $Path) { throw "$first (rd /s /q exit $($p.ExitCode))" }
}

Write-Host 'POSEKIOSK 제거 / POSEKIOSK uninstall'
Write-Host ("target {0}; data {1} ({2})" -f $Target, $DataDir, $(if ($RemoveData) { 'WILL BE DELETED' } else { 'kept' }))
if (-not $SkipElevationCheck -and -not (Test-Elevated)) { Say '관리자 권한이 필요합니다. UNINSTALL.cmd 를 실행하세요.' 'needs elevation: run UNINSTALL.cmd.'; exit 4 }
if ($Target -notmatch '^[A-Za-z]:\\.+' -or $Target -match '^[A-Za-z]:\\(Windows|Program Files|Program Files \(x86\)|Users|ProgramData)$') { Write-Host "refusing to remove $Target"; exit 3 }

$journal = Join-Path $env:ProgramData 'POSEKIOSK-Provisioning\journal.json'
$active = 0
if (Test-Path -LiteralPath $journal) {
    # kiosk_undo.ps1 keeps the journal and marks restored entries 'undone': only entries still in effect count
    try {
        $j = [IO.File]::ReadAllText($journal, [Text.Encoding]::UTF8) | ConvertFrom-Json
        $active = @(@($j.entries) | Where-Object { $_ -and [string]$_.state -ne 'undone' }).Count
    } catch { $active = -1 }   # unreadable: assume the lock-down is in effect
    Write-Host ("kiosk lock-down journal {0}: {1}" -f $journal, $(if ($active -lt 0) { 'unreadable' } else { "$active entr(y/ies) still in effect" }))
}
if ($active -ne 0 -and -not $Force) {
    $undo = "powershell -NoProfile -ExecutionPolicy Bypass -File $Target\scripts\kiosk_undo.ps1 -Apply"
    Say "키오스크 잠금 기록($journal)이 있습니다. 먼저 관리자 PowerShell 에서 $undo 로 되돌린 뒤 다시 실행하세요." "A kiosk lock-down journal exists ($journal). Undo the lock-down first (elevated PowerShell): $undo - then run UNINSTALL.cmd again. (-Force overrides.)"
    exit 3
}
$running = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($Target + '\', [StringComparison]::OrdinalIgnoreCase) })
if ($running.Count) {
    foreach ($r in $running) { Write-Host ("  running: pid {0} {1}" -f $r.ProcessId, $r.CommandLine) }
    Say 'POSEKIOSK 이 실행 중입니다. 키오스크를 끝낸 뒤 다시 실행하세요.' 'POSEKIOSK is running: stop the kiosk first.'
    exit 3
}
if ($RemoveData) {
    $phrase = "DELETE POSEKIOSK DATA ON $env:COMPUTERNAME"
    if (-not $ConfirmationText) {
        Say "모든 키오스크 데이터(설정, 보정, 기록)를 지웁니다. 확인하려면 다음 문장을 입력하세요: $phrase" "All kiosk data (settings, calibration, records) will be deleted. Type: $phrase"
        try { $ConfirmationText = Read-Host '>' } catch { $ConfirmationText = '' }
    }
    if ($ConfirmationText -cne $phrase) { Say '문장이 일치하지 않습니다. 아무것도 지우지 않았습니다.' 'Confirmation did not match; nothing was removed.'; exit 5 }
}

$failed = $false
if (-not $DesktopDir) { $DesktopDir = [Environment]::GetFolderPath('Desktop') }
if (-not $StartMenuDir) { $StartMenuDir = Join-Path ([Environment]::GetFolderPath('CommonPrograms')) 'POSEKIOSK' }
foreach ($n in @('POSEKIOSK 실행 (Run POSEKIOSK).lnk', 'POSEKIOSK 키오스크 (창 모드).lnk', 'POSEKIOSK 키오스크 (전체 화면).lnk', 'POSEKIOSK 시뮬레이터.lnk')) {
    $p = Join-Path $DesktopDir $n
    if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force; Write-Host "  removed $p" }
}
if (Test-Path -LiteralPath $StartMenuDir) { Remove-Item -LiteralPath $StartMenuDir -Recurse -Force; Write-Host "  removed $StartMenuDir" }

if (Test-Path -LiteralPath $Target) {
    try {
        # files OpenVINO or Windows left read-only would stop Remove-Item otherwise
        Get-ChildItem -LiteralPath $Target -Recurse -Force -File -ErrorAction SilentlyContinue | Where-Object { $_.IsReadOnly } | ForEach-Object { $_.IsReadOnly = $false }
        Remove-Tree $Target
        Write-Host "  removed $Target"
    } catch { $failed = $true; Write-Host "  FAILED to remove $Target : $($_.Exception.Message)" }
} else { Write-Host "  $Target not present" }

if ($RemoveData -and (Test-Path -LiteralPath $DataDir)) {
    $item = Get-Item -LiteralPath $DataDir -Force
    if (([int]$item.Attributes -band [int][IO.FileAttributes]::ReparsePoint) -ne 0) { Write-Host "  $DataDir is a junction/link: not followed, removing the link only"; $item.Delete() }
    else {
        try { Remove-Tree $DataDir; Write-Host "  removed $DataDir" }
        catch { $failed = $true; Write-Host "  FAILED to remove $DataDir : $($_.Exception.Message)" }
    }
} elseif (Test-Path -LiteralPath $DataDir) { Write-Host "  kept $DataDir (kiosk data)" }

Write-Host ''
Say 'Python 3.13 은 그대로 둡니다 (설정 > 앱 에서 제거 가능). 설치 기록: C:\ProgramData\POSEKIOSK-Install' 'Python 3.13 is left installed (remove it in Settings > Apps if wanted). Install logs: C:\ProgramData\POSEKIOSK-Install'
if ($failed) { exit 1 }
exit 0
