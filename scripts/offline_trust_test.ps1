#requires -Version 5.1
<#
.SYNOPSIS
    The offline Smart App Control trust test the owner must pass before the first offline event (R6 3.9 item 4,
    docs\ARCHITECTURE.md 13.5). Read-only apart from its own report files.

.DESCRIPTION
    Smart App Control admits an unsigned native binary (NumPy's .pyd/.dll) only on a cloud verdict that it caches on
    the file with a deadline about 24 h later (R6 3.5, measured; interpretation [I]). Offline, after that deadline,
    the next process start may be refused with WinError 4551. Signed binaries (CPython, OpenVINO, Qt) are admitted by
    signature and have no deadline. This script proves or disproves it on the real kiosk environment.

    -Phase Guide   (default) print the procedure.
    -Phase Record  ONLINE, after the kiosk ran once: for every native binary of the runtime environment record the
                   Authenticode status / signer and the Smart App Control cache ($KERNEL.PURGE.ESBCACHE, read with
                   'fsutil file queryEA': cached signing level and, for reputation-only files, the deadline), plus
                   network state, boot time and Smart App Control state. Writes trust_record_<time>.json.
    -Phase Check   after: all networks off -> wait past the latest deadline (> 24 h) -> reboot -> start the kiosk
                   and use every mode -> run this. Verifies the preconditions (networks down, reboot after the
                   wait), reads Code Integrity events 3077/3033 since boot, searches the kiosk logs for WinError 4551
                   and re-reads the caches. Writes trust_check_<time>.json/.txt with PASS / FAIL / INCONCLUSIVE.

    Exit codes: 0 PASS (or Guide/Record done), 1 FAIL, 2 INCONCLUSIVE, 3 usage error.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\offline_trust_test.ps1 -Phase Record
.EXAMPLE
    offline_trust_test.ps1 -Phase Check -RecordFile C:\ProgramData\POSEKIOSK\trust_test\trust_record_20261114T190000.json
#>
[CmdletBinding()]
param(
    [ValidateSet('Guide', 'Record', 'Check')][string]$Phase = 'Guide',
    [string]$EnvRoot,
    [string]$ReportDir,
    [string]$RecordFile,
    [string]$DataDir,
    [string[]]$Packages,
    [double]$MinOfflineHours = 25
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'kiosk_common.psm1') -Force -DisableNameChecking

if (-not $EnvRoot) {
    $EnvRoot = 'C:\POSEKIOSK'
    if (-not (Test-Path -LiteralPath (Join-Path $EnvRoot '.venv'))) { $EnvRoot = Split-Path -Parent $PSScriptRoot }
}
$EnvRoot = $EnvRoot.TrimEnd('\')
if (-not $DataDir) { $DataDir = if ($env:POSEKIOSK_DATA_DIR) { $env:POSEKIOSK_DATA_DIR } else { Join-Path $env:ProgramData 'POSEKIOSK' } }
if (-not $ReportDir) { $ReportDir = Join-Path $DataDir 'trust_test' }
$venv = Join-Path $EnvRoot '.venv'
$sitePackages = Join-Path $venv 'Lib\site-packages'
$isDevVenv = -not (Test-Path -LiteralPath (Join-Path $EnvRoot 'deploy\deploy_report.json'))
if (-not $Packages -and $isDevVenv) { $Packages = @('numpy', 'numpy.libs', 'openvino', 'PySide6', 'shiboken6', 'comtypes') }
$Packages = @($Packages | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })

function Get-BaseHome {
    $cfg = Join-Path $venv 'pyvenv.cfg'
    if (-not (Test-Path -LiteralPath $cfg)) { return $null }
    foreach ($line in [System.IO.File]::ReadAllLines($cfg)) { if ($line -match '^\s*home\s*=\s*(.+?)\s*$') { return $Matches[1] } }
    return $null
}

function Get-RuntimeBinaries {
    $roots = @()
    if ($Packages.Count) { $roots += @($Packages | ForEach-Object { Join-Path $sitePackages $_ }) }
    else { $roots += $sitePackages }
    $roots += (Join-Path $venv 'Scripts')
    $baseHome = Get-BaseHome
    if ($baseHome) { $roots += $baseHome }
    $files = @()
    foreach ($r in $roots) {
        if (-not (Test-Path -LiteralPath $r)) { continue }
        $files += @(Get-ChildItem -LiteralPath $r -Recurse -File -Force -ErrorAction SilentlyContinue | Where-Object { $_.Extension -match '^\.(dll|pyd|exe)$' })
    }
    # The base interpreter's own pip (Lib\site-packages, Scripts) is never loaded by the kiosk.
    if ($baseHome) {
        $skipA = (Join-Path $baseHome 'Lib\site-packages') + '\'; $skipB = (Join-Path $baseHome 'Scripts') + '\'
        $files = @($files | Where-Object { -not $_.FullName.StartsWith($skipA, [StringComparison]::OrdinalIgnoreCase) -and -not $_.FullName.StartsWith($skipB, [StringComparison]::OrdinalIgnoreCase) })
    }
    return $files
}

function Get-NetworkState {
    $up = @()
    try {
        foreach ($a in @(Get-NetAdapter -ErrorAction Stop | Where-Object { $_.Status -eq 'Up' })) { $up += "$($a.Name) ($($a.InterfaceDescription))" }
        return [pscustomobject]@{ Known = $true; AdaptersUp = $up }
    } catch { return [pscustomobject]@{ Known = $false; AdaptersUp = @() } }
}

function Save-Json($Object, [string]$Path) {
    $dir = Split-Path -Parent $Path
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    [System.IO.File]::WriteAllText($Path, (ConvertTo-Json -InputObject $Object -Depth 6), (New-Object System.Text.UTF8Encoding($false)))
}

$guide = @(
    'OFFLINE TRUST TEST / 오프라인 신뢰 시험 (R6 3.9, ARCHITECTURE 13.5)',
    '',
    '1. ONLINE: deploy the final environment (deploy_env.ps1), start the kiosk once and use every mode (camera, course,',
    '   duel, game, admin) so every native module has been loaded. Then run:',
    '     offline_trust_test.ps1 -Phase Record',
    '   It records every native binary, its signature and the Smart App Control cache deadline. Keep the JSON file.',
    '2. Disconnect ALL networks: unplug Ethernet, turn Wi-Fi off (or airplane mode), remove USB network adapters.',
    "3. Wait until the time printed by -Phase Record ('earliest valid check') - at least $MinOfflineHours h, and past the latest",
    '   recorded deadline. Do not reconnect in between (a reconnection resets the experiment).',
    '4. Reboot (Start > Power > Restart) - still offline.',
    '5. Let the kiosk start by itself (auto-logon + task) or run run_kiosk.ps1 -Console; use every mode for ~5 minutes.',
    '6. Still offline, from the administrator account (Shift at sign-in) run:',
    '     offline_trust_test.ps1 -Phase Check -RecordFile <the JSON of step 1>',
    '   PASS = no Code Integrity block of a kiosk file and no WinError 4551 in the logs since the reboot.',
    '   FAIL = choose one of the three options in scripts\README.md (sign NumPy with an POSEKIOSK identity, guarantee daily',
    '   internet, or the owner switches Smart App Control off). Repeat the test after the fix.',
    '',
    '1. 온라인 상태에서 키오스크를 한 번 실행해 모든 모드를 사용한 뒤 -Phase Record 를 실행합니다.',
    '2. 모든 네트워크(유선, Wi-Fi, USB 어댑터)를 끊습니다.',
    '3. -Phase Record 가 알려준 시각까지(최소 25시간, 기록된 만료 시각 이후) 오프라인으로 기다립니다.',
    '4. 오프라인 상태로 재부팅합니다.',
    '5. 키오스크가 시작되면 약 5분 동안 모든 모드를 사용합니다.',
    '6. 관리자 계정에서 -Phase Check -RecordFile <1단계 JSON> 을 실행합니다. PASS 가 아니면 README 의 세 가지 선택지를 검토합니다.'
)

switch ($Phase) {
    'Guide' {
        $guide | ForEach-Object { Write-Host $_ }
        Write-Host ''
        Write-Host "Environment under test: $EnvRoot (venv $venv)$(if ($isDevVenv) { ' - development venv, runtime packages only: ' + ($Packages -join ', ') } else { '' })"
        Write-Host "Reports go to: $ReportDir"
        exit 0
    }
    'Record' {
        if (-not (Test-Path -LiteralPath $venv)) { Write-Host "No venv at $venv"; exit 3 }
        $os = Get-PosekioskOsInfo
        $net = Get-NetworkState
        $files = @(Get-RuntimeBinaries)
        Write-Host ("Recording {0} native binaries of {1} ..." -f $files.Count, $EnvRoot)
        $rows = @()
        foreach ($f in $files) {
            $sig = Get-PosekioskSignature $f.FullName
            $ea = Get-PosekioskSacCacheInfo $f.FullName
            $rows += [pscustomobject][ordered]@{
                path = $f.FullName; bytes = $f.Length; modified = $f.LastWriteTimeUtc.ToString('o')
                signature = $sig.Status; signer = $sig.Signer
                sac_cache = $ea.HasEa; sac_level = $ea.Level; sac_level_name = $ea.LevelName
                sac_deadline_utc = $(if ($ea.Expiry) { $ea.Expiry.ToString('o') } else { $null }); sac_layout = $ea.Layout; error = $ea.Error
            }
        }
        $unsigned = @($rows | Where-Object { $_.signature -ne 'Valid' })
        $deadlines = @($rows | Where-Object { $_.sac_deadline_utc } | ForEach-Object { [DateTime]::Parse($_.sac_deadline_utc).ToUniversalTime() } | Sort-Object)
        $neverLoaded = @($unsigned | Where-Object { -not $_.sac_cache })
        $now = (Get-Date).ToUniversalTime()
        $earliest = $now.AddHours($MinOfflineHours)
        if ($deadlines.Count -and $deadlines[-1].AddHours(1) -gt $earliest) { $earliest = $deadlines[-1].AddHours(1) }
        $record = [ordered]@{
            kind = 'posekiosk-offline-trust-record'; version = 1; time_utc = $now.ToString('o'); computer = $env:COMPUTERNAME
            env_root = $EnvRoot; development_venv = $isDevVenv; packages = $Packages
            os = [ordered]@{ caption = $os.Caption; build = $os.Build; ubr = $os.Ubr; last_boot = $os.LastBoot.ToUniversalTime().ToString('o') }
            smart_app_control = (Get-PosekioskSacState).State
            network = [ordered]@{ known = $net.Known; adapters_up = @($net.AdaptersUp) }
            summary = [ordered]@{
                native_files = $rows.Count; validly_signed = $rows.Count - $unsigned.Count; not_signed = $unsigned.Count
                unsigned_with_deadline = @($unsigned | Where-Object { $_.sac_deadline_utc }).Count
                unsigned_never_loaded = $neverLoaded.Count
                earliest_deadline_utc = $(if ($deadlines.Count) { $deadlines[0].ToString('o') } else { $null })
                latest_deadline_utc = $(if ($deadlines.Count) { $deadlines[-1].ToString('o') } else { $null })
                earliest_valid_check_utc = $earliest.ToString('o')
            }
            interpretation = 'sac_deadline_utc = FILETIME at offset 0x20 of $KERNEL.PURGE.ESBCACHE for the reputation layout; R6 3.5 found it 24 h (7 days for psutil) after first validation. Inference, not documented by Microsoft.'
            files = $rows
        }
        $out = Join-Path $ReportDir ("trust_record_{0}.json" -f (Get-Date).ToString('yyyyMMddTHHmmss'))
        Save-Json $record $out
        Write-Host ("Signed (valid): {0}   not signed: {1}   unsigned with a cached cloud verdict: {2}   unsigned never loaded yet: {3}" -f $record.summary.validly_signed, $unsigned.Count, $record.summary.unsigned_with_deadline, $neverLoaded.Count)
        foreach ($u in ($unsigned | Sort-Object path)) {
            $rel = $u.path.Replace($EnvRoot + '\', '')
            Write-Host ("  {0,-10} level {1,-3} deadline {2,-28} {3}" -f $u.signature, $(if ($null -ne $u.sac_level) { $u.sac_level } else { '-' }), $(if ($u.sac_deadline_utc) { ([DateTime]::Parse($u.sac_deadline_utc)).ToLocalTime().ToString('yyyy-MM-dd HH:mm') } else { '(none)' }), $rel)
        }
        if ($neverLoaded.Count) { Write-Host "NOTE: $($neverLoaded.Count) unsigned file(s) were never loaded on this PC (no cache): run the kiosk in every mode while online, then record again." }
        if ($net.AdaptersUp.Count -eq 0) { Write-Host 'WARNING: no network adapter is up - the record step should be done ONLINE.' }
        Write-Host ("Earliest valid -Phase Check: {0} (local time)" -f $earliest.ToLocalTime().ToString('yyyy-MM-dd HH:mm'))
        Write-Host "Record written: $out"
        Write-Host 'Next: disconnect all networks, wait, reboot, start the kiosk, then -Phase Check -RecordFile <this file>.'
        exit 0
    }
    'Check' {
        if (-not $RecordFile -or -not (Test-Path -LiteralPath $RecordFile)) { Write-Host 'Pass -RecordFile <trust_record_*.json> from the Record phase.'; exit 3 }
        $rec = [System.IO.File]::ReadAllText($RecordFile, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
        $os = Get-PosekioskOsInfo
        $boot = $os.LastBoot.ToUniversalTime()
        $recTime = [DateTime]::Parse([string]$rec.time_utc).ToUniversalTime()
        $validFrom = [DateTime]::Parse([string]$rec.summary.earliest_valid_check_utc).ToUniversalTime()
        $net = Get-NetworkState
        $pre = @()
        $pre += [pscustomobject]@{ check = 'networks_down'; ok = ($net.Known -and $net.AdaptersUp.Count -eq 0); detail = $(if ($net.AdaptersUp.Count) { 'UP: ' + ($net.AdaptersUp -join '; ') } elseif (-not $net.Known) { 'adapter state unknown' } else { 'no adapter up' }) }
        $pre += [pscustomobject]@{ check = 'rebooted_after_wait'; ok = ($boot -ge $validFrom); detail = ("boot {0:u}, earliest valid boot {1:u}" -f $boot, $validFrom) }
        $pre += [pscustomobject]@{ check = 'same_computer'; ok = ([string]$rec.computer -eq $env:COMPUTERNAME); detail = "$($rec.computer) vs $env:COMPUTERNAME" }
        $pre += [pscustomobject]@{ check = 'files_unchanged'; ok = $true; detail = '' }
        $changed = @()
        foreach ($f in @($rec.files)) {
            if (-not (Test-Path -LiteralPath $f.path)) { $changed += "missing $($f.path)"; continue }
            $fi = Get-Item -LiteralPath $f.path
            if ($fi.Length -ne [int64]$f.bytes -or $fi.LastWriteTimeUtc.ToString('o') -ne [string]$f.modified) { $changed += "changed $($f.path)" }
        }
        if ($changed.Count) { $pre[-1].ok = $false; $pre[-1].detail = "$($changed.Count) file(s) changed since the record (reputation is per file)" }
        $ci = Get-PosekioskCiBlockEvents -Since $boot.ToLocalTime()
        $envBlocks = @($ci.Events | Where-Object { $_.Id -eq 3077 -and ($_.File -match [regex]::Escape(($EnvRoot -replace '^[A-Za-z]:', '')) -or $_.File -match '(?i)\\Python3\d+\\') })
        $logHits = @()
        $logDir = Join-Path $DataDir 'log'
        if (Test-Path -LiteralPath $logDir) {
            foreach ($lf in @(Get-ChildItem -LiteralPath $logDir -File -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.LastWriteTime -ge $boot.ToLocalTime() })) {
                try { $logHits += @(Select-String -LiteralPath $lf.FullName -Pattern '4551|Application Control policy has blocked' -SimpleMatch:$false | ForEach-Object { "$($lf.Name):$($_.LineNumber): $($_.Line.Trim())" } | Select-Object -First 5) } catch { }
            }
        }
        $kioskRan = (Test-Path -LiteralPath $logDir) -and @(Get-ChildItem -LiteralPath $logDir -File -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.LastWriteTime -ge $boot.ToLocalTime() }).Count -gt 0
        $pre += [pscustomobject]@{ check = 'kiosk_ran_since_boot'; ok = $kioskRan; detail = "log files written since boot in $logDir`: $kioskRan" }
        $after = @()
        foreach ($f in @($rec.files | Where-Object { $_.signature -ne 'Valid' })) {
            if (-not (Test-Path -LiteralPath $f.path)) { continue }
            $ea = Get-PosekioskSacCacheInfo $f.path
            $after += [pscustomobject][ordered]@{ path = $f.path; deadline_before = $f.sac_deadline_utc; deadline_now = $(if ($ea.Expiry) { $ea.Expiry.ToString('o') } else { $null }); level_now = $ea.Level }
        }
        $preOk = @($pre | Where-Object { -not $_.ok }).Count -eq 0
        $verdict = if ($envBlocks.Count -or $logHits.Count) { 'FAIL' } elseif (-not $ci.Readable) { 'INCONCLUSIVE' } elseif ($preOk) { 'PASS' } else { 'INCONCLUSIVE' }
        $result = [ordered]@{
            kind = 'posekiosk-offline-trust-check'; time_utc = (Get-Date).ToUniversalTime().ToString('o'); record = $RecordFile; verdict = $verdict
            preconditions = $pre; code_integrity_readable = $ci.Readable
            blocked_kiosk_files = @($envBlocks | ForEach-Object { [ordered]@{ time = $_.Time; file = $_.File; process = $_.Process } })
            all_blocks_since_boot = @($ci.Events | Where-Object { $_.Id -eq 3077 }).Count
            log_hits = $logHits; caches_after = $after
        }
        $stamp = (Get-Date).ToString('yyyyMMddTHHmmss')
        Save-Json $result (Join-Path $ReportDir "trust_check_$stamp.json")
        $txt = @("POSEKIOSK offline trust test - $verdict - $((Get-Date).ToString('s')) on $env:COMPUTERNAME", "record: $RecordFile", '')
        $txt += @($pre | ForEach-Object { "{0,-5} {1,-22} {2}" -f $(if ($_.ok) { 'ok' } else { 'NO' }), $_.check, $_.detail })
        $txt += ''
        $txt += "Code Integrity 3077 blocks of kiosk files since boot: $($envBlocks.Count) (all blocks since boot: $($result.all_blocks_since_boot))"
        $txt += @($envBlocks | ForEach-Object { "  $($_.Time) $($_.File) <- $($_.Process)" })
        $txt += "WinError 4551 / policy-block lines in kiosk logs since boot: $($logHits.Count)"
        $txt += @($logHits | ForEach-Object { "  $_" })
        $txt += ''
        $txt += switch ($verdict) {
            'PASS' { 'PASS: the runtime environment starts offline after the cached verdicts lapsed.' }
            'FAIL' { 'FAIL: Smart App Control blocked kiosk binaries offline. Options (owner decision, README): sign them with an POSEKIOSK identity (R6 3.7), guarantee daily internet, or switch Smart App Control off.' }
            default { 'INCONCLUSIVE: a precondition was not met (see NO lines); repeat the experiment.' }
        }
        [System.IO.File]::WriteAllLines((Join-Path $ReportDir "trust_check_$stamp.txt"), $txt, (New-Object System.Text.UTF8Encoding($false)))
        $txt | ForEach-Object { Write-Host $_ }
        Write-Host "Report: $(Join-Path $ReportDir "trust_check_$stamp.json")"
        switch ($verdict) { 'PASS' { exit 0 } 'FAIL' { exit 1 } default { exit 2 } }
    }
}
