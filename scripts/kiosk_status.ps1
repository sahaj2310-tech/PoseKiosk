#requires -Version 5.1
<#
.SYNOPSIS
    Read-only health and provisioning report of the POSEKIOSK kiosk PC, as a table and as JSON.

.DESCRIPTION
    Changes nothing. Reports:
      * every provisioning action of config\kiosk_provisioning.json: applied / not applied / differs (plus deferred,
        unknown, manual step pending), with the verified / best-effort flag of the research;
      * the journal (entries applied / undone);
      * pre-flight checks (edition, build, disk, interpreter signature, administrator with password, escape hatch);
      * Smart App Control state (read only), Code Integrity block events 3077/3033 of the last -Days days;
      * the last unexpected shutdowns (Kernel-Power 41, EventLog 6008), camera presence, display modes, pending reboot.

    Kiosk-user settings live in the kiosk's own hive. They are read when the kiosk user is signed in (elevated), or
    with -MountKioskHive in an elevated PowerShell while the kiosk is signed out (a temporary reg load/unload);
    otherwise they are reported as 'deferred' / 'unknown', never guessed.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_status.ps1
.EXAMPLE
    kiosk_status.ps1 -Json > status.json
.EXAMPLE
    kiosk_status.ps1 -OutFile C:\ProgramData\POSEKIOSK\status.json
#>
[CmdletBinding()]
param(
    [int]$Days = 7,
    [switch]$Json,
    [string]$OutFile,
    [switch]$MountKioskHive,
    [string]$ConfigPath,
    [string]$InstallRoot,
    [string]$JournalPath,
    [ValidateSet('both', 'ko', 'en')][string]$Lang = 'en'
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'kiosk_common.psm1') -Force -DisableNameChecking

$config = Read-PosekioskConfig $ConfigPath
$ctx = New-PosekioskContext -Config $config -InstallRoot $InstallRoot -JournalPath $JournalPath -AllowHiveMount:$MountKioskHive -Lang $Lang

$report = [ordered]@{}
try {
    $os = Get-PosekioskOsInfo
    $report.generated = (Get-Date).ToString('o')
    $report.computer = $ctx.Computer
    $report.user = "$env:USERDOMAIN\$env:USERNAME"
    $report.elevated = $ctx.Elevated
    $report.os = [ordered]@{ caption = $os.Caption; build = $os.Build; ubr = $os.Ubr; display_version = $os.DisplayVersion; last_boot = $os.LastBoot.ToString('s') }
    $report.install_root = $ctx.InstallRoot
    $report.journal = [ordered]@{
        path    = $ctx.JournalPath
        exists  = (Test-Path -LiteralPath $ctx.JournalPath)
        entries = @($ctx.Journal.entries).Count
        open    = @($ctx.Journal.entries | Where-Object { @('pending', 'applied', 'failed', 'snapshot') -contains $_.state }).Count
        undone  = @($ctx.Journal.entries | Where-Object { $_.state -eq 'undone' }).Count
        failed  = @($ctx.Journal.entries | Where-Object { $_.state -eq 'failed' }).Count
    }

    $actionRows = @()
    foreach ($a in @($config.actions)) {
        $states = @(Get-PosekioskItemStates $ctx $a)
        $status = Get-PosekioskActionStatus $ctx $a $states
        $actionRows += [pscustomobject][ordered]@{
            id             = $a.id
            tier           = [int]$a.tier
            risk           = $a.risk
            optional       = [bool](Get-PosekioskProp $a 'optional' $false)
            rehearse_first = [bool](Get-PosekioskProp $a 'rehearse_first' $false)
            verified       = [bool]$a.verified
            status         = $status
            description    = (Get-PosekioskText $a.description $Lang)
            items          = @($states | ForEach-Object { [ordered]@{ target = $_.Target; state = $_.State; current = $_.Current; desired = $_.Desired; note = $_.Note } })
        }
    }
    $report.actions = $actionRows
    $report.preflight = @(Get-PosekioskPreflight $ctx 3 | ForEach-Object { [ordered]@{ id = $_.Id; result = $_.Result; blocks_tier = $_.BlocksTier; message = $_.Message } })

    $sac = Get-PosekioskSacState
    $report.smart_app_control = [ordered]@{ value = $sac.Value; state = $sac.State; note = 'read only - never changed by the POSEKIOSK scripts' }

    $since = (Get-Date).AddDays(-$Days)
    $ci = Get-PosekioskCiBlockEvents -Since $since
    $report.code_integrity = [ordered]@{
        days = $Days; readable = $ci.Readable; error = $ci.Error
        blocked_3077 = @($ci.Events | Where-Object { $_.Id -eq 3077 }).Count
        signing_3033 = @($ci.Events | Where-Object { $_.Id -eq 3033 }).Count
        events = @($ci.Events | Select-Object -First 50 | ForEach-Object { [ordered]@{ time = $_.Time; id = $_.Id; file = $_.File; process = $_.Process; requested_level = $_.RequestedLevel; validated_level = $_.ValidatedLevel } })
        posekiosk_files_blocked = @($ci.Events | Where-Object { $_.File -match '(?i)\\POSEKIOSK\\|\\Python313\\' } | ForEach-Object { $_.File } | Select-Object -Unique)
    }
    $report.unexpected_shutdowns = @(Get-PosekioskUnexpectedShutdowns -Since (Get-Date).AddDays(-30) | ForEach-Object { [ordered]@{ time = $_.Time; id = $_.Id; source = $_.Source; detail = $_.Detail } })
    $cams = @(Get-PosekioskCameras)
    $report.cameras = [ordered]@{
        present = @($cams | Where-Object { $_.Present } | ForEach-Object { [ordered]@{ name = $_.Name; vid_pid = $_.VidPid; status = $_.Status } })
        known_absent = @($cams | Where-Object { -not $_.Present } | ForEach-Object { [ordered]@{ name = $_.Name; vid_pid = $_.VidPid } })
    }
    $report.displays = @(Get-PosekioskDisplays | ForEach-Object { [ordered]@{ kind = $_.Kind; name = $_.Name; mode = $_.Mode; primary = $_.Primary; orientation = $_.Orientation; bounds = $_.Bounds } })
    $pr = Get-PosekioskPendingReboot
    $report.pending_reboot = [ordered]@{ pending = $pr.Pending; reasons = @($pr.Reasons) }
} finally {
    Dismount-PosekioskKioskHive $ctx
}

$jsonText = ConvertTo-Json -InputObject $report -Depth 8
if ($OutFile) {
    $dir = Split-Path -Parent $OutFile
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    [System.IO.File]::WriteAllText($OutFile, $jsonText, (New-Object System.Text.UTF8Encoding($false)))
}
if ($Json) { $jsonText; exit 0 }

# ------------------------------------------------------------------------------------------------ table output
function Write-Section([string]$Title) { Write-Host ''; Write-Host ('== ' + $Title + ' ' + ('=' * [Math]::Max(3, 90 - $Title.Length))) }
Write-Host ("POSEKIOSK kiosk status - {0} - {1} build {2}.{3} ({4}) - elevated {5}" -f $report.computer, $report.os.caption, $report.os.build, $report.os.ubr, $report.os.display_version, $report.elevated)

Write-Section 'Provisioning actions'
$report.actions | ForEach-Object {
    [pscustomobject]@{
        Tier = $_.tier; Id = $_.id; Status = $_.status
        Evidence = $(if ($_.verified) { 'verified' } else { 'best-effort' })
        Flags = (@($(if ($_.optional) { 'optional' }), $(if ($_.rehearse_first) { 'rehearse-first' })) | Where-Object { $_ }) -join ','
        Detail = (@($_.items | Where-Object { $_.state -ne 'match' } | Select-Object -First 1 | ForEach-Object { "$($_.target): $($_.current)" + $(if ($_.note) { " [$($_.note)]" } else { '' }) }) -join '')
    }
} | Format-Table -AutoSize -Wrap | Out-String -Width 220 | Write-Host
Write-Host ("Journal {0}: {1} entries, {2} open, {3} undone, {4} failed" -f $report.journal.path, $report.journal.entries, $report.journal.open, $report.journal.undone, $report.journal.failed)

Write-Section 'Pre-flight / escape hatch'
$report.preflight | ForEach-Object { [pscustomobject]@{ Result = $_.result; Check = $_.id; Message = $_.message } } | Format-Table -AutoSize -Wrap | Out-String -Width 220 | Write-Host

Write-Section 'Smart App Control and Code Integrity'
Write-Host ("Smart App Control: {0} (VerifiedAndReputablePolicyState={1}; read only)" -f $report.smart_app_control.state, $report.smart_app_control.value)
if (-not $report.code_integrity.readable) { Write-Host ("Code Integrity log not readable: {0}" -f $report.code_integrity.error) }
Write-Host ("Last {0} days: {1} x 3077 (blocked), {2} x 3033 (signing level not met)" -f $Days, $report.code_integrity.blocked_3077, $report.code_integrity.signing_3033)
$byFile = @($ci.Events | Where-Object { $_.Id -eq 3077 } | Group-Object File | Sort-Object Count -Descending | Select-Object -First 10)
foreach ($g in $byFile) {
    $last = @($g.Group | Sort-Object Time -Descending)[0]
    Write-Host ("  {0,3} x {1}  (last {2}, by {3})" -f $g.Count, $g.Name, $last.Time, $last.Process)
}
if ($report.code_integrity.posekiosk_files_blocked.Count) { Write-Host ('  POSEKIOSK / interpreter files among them: ' + ($report.code_integrity.posekiosk_files_blocked -join '; ')) }

Write-Section 'Unexpected shutdowns (30 days)'
if ($report.unexpected_shutdowns.Count -eq 0) { Write-Host '  none' }
foreach ($s in ($report.unexpected_shutdowns | Select-Object -First 10)) { Write-Host ("  {0}  {1}" -f $s.time, $s.detail) }

Write-Section 'Camera, displays, reboot'
if ($report.cameras.present.Count -eq 0) { Write-Host '  camera: NONE PRESENT' }
foreach ($c in $report.cameras.present) { Write-Host ("  camera present: {0} ({1}) {2}" -f $c.name, $c.vid_pid, $c.status) }
foreach ($c in $report.cameras.known_absent) { Write-Host ("  camera known but unplugged: {0} ({1})" -f $c.name, $c.vid_pid) }
foreach ($d in $report.displays) { Write-Host ("  {0,-8} {1} {2} {3} {4}" -f $d.kind, $d.name, $d.mode, $(if ($d.primary) { 'primary' } else { '' }), $d.orientation) }
Write-Host ("  pending reboot: {0} {1}" -f $report.pending_reboot.pending, ($report.pending_reboot.reasons -join ', '))
if ($OutFile) { Write-Host ''; Write-Host "JSON written to $OutFile" }
exit 0
