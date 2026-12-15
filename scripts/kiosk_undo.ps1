#requires -Version 5.1
<#
.SYNOPSIS
    Undo the POSEKIOSK Windows kiosk provisioning from its journal - DRY RUN unless -Apply and the typed confirmation.

.DESCRIPTION
    Reads the journal written by kiosk_apply.ps1 (default C:\ProgramData\POSEKIOSK-Provisioning\journal.json) and restores
    every recorded change newest-first: the previous registry value (or deletes it when it did not exist, and removes
    empty keys that apply created), power indices, hibernation, Defender scan preferences, scheduled tasks (removed,
    or the previous XML re-registered), the kiosk account (removed if apply created it), folder ACLs (journaled SDDL)
    and the undo launcher file. Manual steps (Sysinternals Autologon) are printed.

    Idempotent: restored entries are marked 'undone' and skipped next time; running it twice is harmless.
    Use -Only <action id> to undo single actions. Run it from the administrator account (Shift at sign-in skips the
    kiosk auto-logon) in an elevated PowerShell, or with the 'POSEKIOSK kiosk undo.cmd' launcher on the admin desktop.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_undo.ps1
    Shows what would be restored.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_undo.ps1 -Apply
#>
[CmdletBinding()]
param(
    [switch]$Apply,
    [string]$ConfirmationText,
    [string[]]$Only,
    [string]$ConfigPath,
    [string]$JournalPath,
    [string]$InstallRoot,
    [ValidateSet('both', 'ko', 'en')][string]$Lang = 'both'
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'kiosk_common.psm1') -Force -DisableNameChecking

$Only = @($Only | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })
try { $config = Read-PosekioskConfig $ConfigPath }
catch { Write-Host "CONFIG ERROR: $($_.Exception.Message)"; exit 2 }

$ctx = New-PosekioskContext -Config $config -InstallRoot $InstallRoot -JournalPath $JournalPath -Apply:$Apply -AllowHiveMount:$Apply -Lang $Lang
$mode = if ($Apply) { 'UNDO' } else { 'DRY RUN (nothing will be changed)' }
Write-Host ("POSEKIOSK kiosk provisioning - {0}" -f $mode)
Write-Host ("computer {0}, user {1}\{2}, elevated {3}" -f $ctx.Computer, $env:USERDOMAIN, $env:USERNAME, $ctx.Elevated)
Write-Host ("journal {0}" -f $ctx.JournalPath)

if (-not (Test-Path -LiteralPath $ctx.JournalPath)) {
    Write-Host 'No journal found: nothing was applied with kiosk_apply.ps1 on this PC (or the journal was moved).'
    Write-Host 'Manual recovery is described in scripts\README.md ("Recover").'
    exit 0
}

$entries = @(Get-PosekioskOpenEntries $ctx $Only)
$undone = @($ctx.Journal.entries | Where-Object { $_.state -eq 'undone' }).Count
Write-Host ("{0} journal entries, {1} already undone, {2} to restore{3}" -f @($ctx.Journal.entries).Count, $undone, $entries.Count, $(if ($Only) { " (only $($Only -join ','))" } else { '' }))
if ($entries.Count -eq 0) { Write-Host 'Nothing to undo.'; exit 0 }

Write-Host ''
foreach ($e in $entries) {
    Write-Host ("  #{0,-4} {1,-30} {2}{3}" -f $e.seq, $e.action, (Format-PosekioskEntry $e), $(if ($e.state -ne 'applied') { "   [journal state: $($e.state)]" } else { '' }))
}
$manualIds = @($entries | Where-Object { $_.state -eq 'snapshot' } | ForEach-Object { $_.action } | Select-Object -Unique)

if (-not $Apply) {
    Write-Host ''
    Write-Host 'Dry run: nothing was changed.'
    foreach ($id in $manualIds) {
        $a = @($config.actions | Where-Object { $_.id -eq $id })[0]
        if ($a) { Write-Host "Manual step after the undo ($id):"; foreach ($l in (Get-PosekioskManualSteps $ctx $a 'undo_steps')) { Write-Host "  $l" } }
    }
    Write-Host ("To undo: open PowerShell as administrator and run`n  powershell -NoProfile -ExecutionPolicy Bypass -File `"{0}`" -Apply" -f $PSCommandPath)
    exit 0
}

$needsElev = @($entries | Where-Object { Test-PosekioskEntryNeedsElevation $_ })
if ($needsElev.Count -gt 0 -and -not $ctx.Elevated) {
    Write-Host 'REFUSED: restoring these entries needs an elevated PowerShell ("Run as administrator").'
    exit 4
}
$phrase = Expand-PosekioskText $ctx ([string]$config.confirmation.undo)
Write-Host ''
Write-Host ("Type exactly:  {0}" -f $phrase)
$typed = $ConfirmationText
if (-not $typed) { try { $typed = Read-Host 'Confirmation' } catch { $typed = '' } }
if ($typed -cne $phrase) { Write-Host 'Confirmation does not match. Nothing was changed.'; exit 5 }

$transcript = $false
$failed = 0
try {
    $logDir = Join-Path (Split-Path -Parent $ctx.JournalPath) 'logs'
    try {
        if (-not (Test-Path -LiteralPath $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
        Start-Transcript -Path (Join-Path $logDir ("undo_{0}.log" -f $ctx.RunId)) -Append | Out-Null
        $transcript = $true
    } catch { }
    Write-Host ''
    foreach ($e in $entries) {
        try {
            $msg = Restore-PosekioskEntry $ctx $e
            Set-PosekioskJournalState $ctx $e 'undone'
            Write-Host ("  restored  #{0,-4} {1}: {2}" -f $e.seq, $e.action, $msg)
        } catch {
            $failed++
            Write-Host ("  FAILED    #{0,-4} {1}: {2}" -f $e.seq, $e.action, $_.Exception.Message)
            try { Set-PosekioskProp $e 'note' ("undo failed: " + $_.Exception.Message); Save-PosekioskJournal $ctx } catch { }
        }
    }
    foreach ($id in $manualIds) {
        $a = @($config.actions | Where-Object { $_.id -eq $id })[0]
        if ($a) { Write-Host ''; Write-Host "MANUAL STEP ($id):"; foreach ($l in (Get-PosekioskManualSteps $ctx $a 'undo_steps')) { Write-Host "  $l" } }
    }
    Write-Host ''
    if ($failed) { Write-Host "$failed entr(y/ies) could not be restored; they stay open in the journal. Fix the cause and run kiosk_undo.ps1 again." }
    else { Write-Host 'All selected entries restored. Sign out or reboot for policies, the shell and auto-logon changes to take effect.' }
} finally {
    Dismount-PosekioskKioskHive $ctx
    if ($transcript) { try { Stop-Transcript | Out-Null } catch { } }
}
if ($failed) { exit 1 }
exit 0
