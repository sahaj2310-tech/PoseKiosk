#requires -Version 5.1
<#
.SYNOPSIS
    Apply the POSEKIOSK Windows kiosk provisioning (R6 section 12) - DRY RUN unless -Apply and the typed confirmation.

.DESCRIPTION
    Data-driven: every action, with its tier, risk, bilingual description, apply / read / undo text and evidence
    flags, is in config\kiosk_provisioning.json. The engine is kiosk_common.psm1.

    Default (no switches): dry run of Tier 1 - prints the pre-flight checks and, for every action, the current and the
    desired value. Nothing is changed and no journal is written.

    With -Apply: refuses when not elevated, when a pre-flight check blocks the selected tier, or when the operator
    does not type the confirmation phrase (APPLY POSEKIOSK KIOSK ON <COMPUTERNAME>). Before every single change the
    previous value is saved in the journal (default C:\ProgramData\POSEKIOSK-Provisioning\journal.json), so
    kiosk_undo.ps1 restores exactly. Running it again changes only what differs (idempotent).

    Tiers are cumulative: -Tier 2 = Tier 1 + Tier 2. Tier 3 actions are "rehearse first" and additionally need
    -RehearsedRecovery. Optional actions (Korean speech, processor tuning) need -IncludeOptional or -Only <id>.

    Never touched: Smart App Control, Defender real-time protection, BitLocker (rejected by the engine).

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_apply.ps1
    Dry run of Tier 1.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_apply.ps1 -Tier 2 -Apply
    Apply Tiers 1 and 2 after typing the confirmation phrase (elevated PowerShell).

.EXAMPLE
    kiosk_apply.ps1 -Tier 2 -Only kiosk_account,kiosk_supervisor_task -Apply
#>
[CmdletBinding()]
param(
    [ValidateSet(1, 2, 3)][int]$Tier = 1,
    [string[]]$Only,
    [string[]]$Skip,
    [switch]$Apply,
    [string]$ConfirmationText,
    [switch]$IncludeOptional,
    [switch]$RehearsedRecovery,
    [switch]$MountKioskHive,
    [string]$ConfigPath,
    [string]$InstallRoot,
    [string]$DataRoot,
    [string]$JournalPath,
    [ValidateSet('both', 'ko', 'en')][string]$Lang = 'both',
    [Security.SecureString]$KioskPassword,
    [switch]$PassThru
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'kiosk_common.psm1') -Force -DisableNameChecking

function Write-Section([string]$Title) { Write-Host ''; Write-Host ('== ' + $Title + ' ' + ('=' * [Math]::Max(3, 90 - $Title.Length))) }

# Comma-separated ids also work when called through powershell.exe -File (where arrays arrive as one string).
$Only = @($Only | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })
$Skip = @($Skip | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })

try { $config = Read-PosekioskConfig $ConfigPath }
catch { Write-Host "CONFIG ERROR: $($_.Exception.Message)"; exit 2 }

# In a dry run Tier 3 is shown without the rehearsal switch (it is still refused for -Apply).
$sel = Select-PosekioskActions -Config $config -Tier $Tier -Only $Only -Skip $Skip -IncludeOptional:$IncludeOptional -RehearsedRecovery:($RehearsedRecovery -or -not $Apply)
if ($sel.Errors.Count -gt 0) {
    foreach ($e in $sel.Errors) { Write-Host "SELECTION ERROR: $e" }
    exit 2
}
$actions = @($sel.Actions)

$mount = $MountKioskHive -or $Apply
$ctx = New-PosekioskContext -Config $config -InstallRoot $InstallRoot -DataRoot $DataRoot -JournalPath $JournalPath -Apply:$Apply -AllowHiveMount:$mount -Lang $Lang
if ($KioskPassword) { $ctx.KioskPassword = $KioskPassword }
$maxTier = 0
foreach ($a in $actions) { if ([int]$a.tier -gt $maxTier) { $maxTier = [int]$a.tier } }

$mode = if ($Apply) { 'APPLY' } else { 'DRY RUN (nothing will be changed)' }
Write-Host ("POSEKIOSK kiosk provisioning - {0}" -f $mode)
Write-Host ("computer {0}, user {1}\{2}, elevated {3}" -f $ctx.Computer, $env:USERDOMAIN, $env:USERNAME, $ctx.Elevated)
Write-Host ("config {0}" -f $config._path)
Write-Host ("install root {0}, data root {1}, journal {2}" -f $ctx.InstallRoot, $ctx.DataRoot, $ctx.JournalPath)
Write-Host ("selection: Tier <= {0}{1}{2}{3} -> {4} action(s)" -f $Tier, $(if ($Only) { ", only $($Only -join ',')" } else { '' }), $(if ($Skip) { ", skip $($Skip -join ',')" } else { '' }), $(if ($IncludeOptional) { ', incl. optional' } else { '' }), $actions.Count)

$exitCode = 0
$transcript = $false
try {
    Write-Section 'Pre-flight'
    $checks = @(Get-PosekioskPreflight $ctx $maxTier)
    foreach ($c in $checks) { Write-Host ("  [{0,-4}] {1,-22} {2}" -f $c.Result, $c.Id, $c.Message) }
    $blocking = @(Get-PosekioskBlockingChecks $checks $maxTier)

    Write-Section 'Plan'
    $plan = @()
    foreach ($a in $actions) {
        $states = @(Get-PosekioskItemStates $ctx $a)
        $status = Get-PosekioskActionStatus $ctx $a $states
        $flag = if ([bool]$a.verified) { 'verified' } else { 'BEST-EFFORT (unverified)' }
        $extra = @()
        if ([bool](Get-PosekioskProp $a 'rehearse_first' $false)) { $extra += 'REHEARSE FIRST' }
        if ([bool](Get-PosekioskProp $a 'optional' $false)) { $extra += 'optional' }
        Write-Host ''
        Write-Host ("[T{0} {1,-6}] {2,-32} now: {3}   ({4}{5})" -f $a.tier, $a.risk, $a.id, $status, $flag, $(if ($extra) { '; ' + ($extra -join '; ') } else { '' }))
        Write-Host ('    ' + (Get-PosekioskText $a.description $Lang))
        Write-Host ('    apply: ' + (Expand-PosekioskText $ctx ([string]$a.apply)))
        foreach ($s in $states) {
            $mark = switch ($s.State) { 'match' { 'ok  ' } 'mismatch' { 'SET ' } 'deferred' { 'WAIT' } 'not_present' { 'n/a ' } default { '??  ' } }
            Write-Host ("      {0} {1}" -f $mark, $s.Target)
            if ($s.State -ne 'match') {
                Write-Host ("           current: {0}" -f $s.Current)
                Write-Host ("           desired: {0}" -f $s.Desired)
            }
            if ($s.Note) { Write-Host ("           note: {0}" -f $s.Note) }
        }
        $plan += [pscustomobject]@{ id = $a.id; tier = [int]$a.tier; status = $status; verified = [bool]$a.verified; items = $states }
    }

    if (-not $Apply) {
        Write-Section 'Dry run finished'
        Write-Host 'Nothing was changed. No journal was written.'
        if ($blocking.Count) { Write-Host ("-Apply would be REFUSED by pre-flight: {0}" -f (($blocking | ForEach-Object { $_.Id }) -join ', ')) }
        $tier3 = @($actions | Where-Object { [int]$_.tier -eq 3 })
        if ($tier3.Count) { Write-Host 'Tier 3 actions are shown for review; applying them also needs -RehearsedRecovery (rehearse Shift sign-in + undo first).' }
        Write-Host ("To apply: open PowerShell as administrator and run`n  powershell -NoProfile -ExecutionPolicy Bypass -File `"{0}`" -Tier {1} -Apply" -f $PSCommandPath, $Tier)
        if ($PassThru) { $plan }
        exit 0
    }

    # ----------------------------------------------------------------------------------------- apply mode
    $needsElev = @($actions | Where-Object { Test-PosekioskActionNeedsElevation $_ })
    if ($needsElev.Count -gt 0 -and -not $ctx.Elevated) {
        Write-Host ''
        Write-Host ('REFUSED: these actions need an elevated PowerShell ("Run as administrator"): ' + (($needsElev | ForEach-Object { $_.id }) -join ', '))
        exit 4
    }
    if ($blocking.Count -gt 0) {
        Write-Host ''
        Write-Host 'REFUSED by pre-flight (fix these first; the escape hatch must work before lock-down):'
        foreach ($c in $blocking) { Write-Host ("  - {0}: {1}" -f $c.Id, $c.Message) }
        exit 3
    }
    $phrase = Expand-PosekioskText $ctx ([string]$config.confirmation.apply)
    Write-Section 'Confirmation'
    Write-Host ("{0} action(s) will be applied on {1}. Every previous value is journaled to {2}." -f $actions.Count, $ctx.Computer, $ctx.JournalPath)
    Write-Host ("Type exactly:  {0}" -f $phrase)
    $typed = $ConfirmationText
    if (-not $typed) {
        try { $typed = Read-Host 'Confirmation' } catch { $typed = '' }
    }
    if ($typed -cne $phrase) { Write-Host 'Confirmation does not match. Nothing was changed.'; exit 5 }

    $logDir = Join-Path (Split-Path -Parent $ctx.JournalPath) 'logs'
    try {
        if (-not (Test-Path -LiteralPath $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
        Start-Transcript -Path (Join-Path $logDir ("apply_{0}.log" -f $ctx.RunId)) -Append | Out-Null
        $transcript = $true
    } catch { Write-Host "note: no transcript ($($_.Exception.Message))" }

    Write-Section 'Applying'
    $summary = @()
    foreach ($a in $actions) {
        Write-Host ''
        Write-Host ("[T{0}] {1}" -f $a.tier, $a.id)
        try {
            $results = @(Invoke-PosekioskAction $ctx $a)
            foreach ($r in $results) { Write-Host ("    {0,-9} {1}" -f $r.Outcome, $r.Message) }
            if ($a.kind -eq 'manual' -and @($results | Where-Object { $_.Outcome -eq 'manual' }).Count) {
                foreach ($line in (Get-PosekioskManualSteps $ctx $a 'steps')) { Write-Host ("      $line") }
            }
            $outcomes = @($results | ForEach-Object { $_.Outcome } | Select-Object -Unique)
            $summary += [pscustomobject]@{ Action = $a.id; Outcome = ($outcomes -join ',') }
        } catch {
            Write-Host ("    FAILED    {0}" -f $_.Exception.Message)
            $summary += [pscustomobject]@{ Action = $a.id; Outcome = 'FAILED' }
            $exitCode = 1
            Write-Host ''
            Write-Host 'Stopped at the first failure. Everything done so far is journaled; kiosk_undo.ps1 can restore it.'
            break
        }
    }

    Write-Section 'Summary'
    $summary | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
    foreach ($m in $ctx.Messages) { Write-Host "note: $m" }
    $deferred = @($summary | Where-Object { $_.Outcome -match 'deferred' })
    if ($deferred.Count) { Write-Host 'Deferred actions need the kiosk profile: sign in once as the kiosk user, sign out, and run this again.' }
    Write-Host ("Journal: {0}" -f $ctx.JournalPath)
    Write-Host 'Check with kiosk_status.ps1. Some policies take effect after sign-out or reboot.'
} finally {
    Dismount-PosekioskKioskHive $ctx
    if ($transcript) { try { Stop-Transcript | Out-Null } catch { } }
}
exit $exitCode
