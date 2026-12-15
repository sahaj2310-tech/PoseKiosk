#requires -Version 5.1
<#
.SYNOPSIS
    POSEKIOSK 보호 보관소 설정 / POSEKIOSK protected vault setup: protects C:\POSEKIOSK-Vault and schedules vault_sync.ps1 as SYSTEM.
    DRY RUN unless -Apply.

.DESCRIPTION
    Owner decision 2026-11-15 ("Protected vault"). Modes:

    (default)          Setup. Dry run: prints the plan and the current state. With -Apply (elevated PowerShell):
                         1. creates the vault folder if missing;
                         2. removes the interim per-user task "POSEKIOSK Vault Sync (interim)" and waits for a running sync;
                         3. ACL: inheritance off; SYSTEM and Administrators full control; Authenticated Users read &
                            execute; owner Administrators - on the folder and everything in it (icacls);
                         4. only then fills <vault>\bin: vault_sync.ps1 and - when no Git / python.org 3.13 exists under
                            Program Files - the Git for Windows and python.org runtimes (signatures checked): the SYSTEM
                            task never runs code from a folder that a normal user can change. A bin folder that existed
                            before the vault was protected (anyone could have put a program or DLL into it) is moved to
                            <vault>\quarantine\ and never run;
                         5. registers the scheduled task \POSEKIOSK\POSEKIOSK Vault Sync as SYSTEM: at start-up (+5 min) and
                            every hour, one instance at a time, below-normal priority;
                         6. starts it once and reports its result (unless -NoRunNow).
                       Every previous state (ACL SDDL, task XML) is journaled in <vault>\setup\journal.json first.
                       Running it again only re-asserts the same state (idempotent).
    -Status            Read-only report: protection, bin copies and signatures, tasks (last run, result, next run), the
                       last sync summary, sizes, free disk.
    -Undo              Unregisters the scheduled task(s) (dry run unless -Apply). NEVER deletes vault data and leaves the
                       protection in place: deleting the vault stays a deliberate administrator act (scripts\README.md).
    -Interim           Without elevation: copies vault_sync.ps1 to <vault>\bin and registers the per-user task
                       "POSEKIOSK Vault Sync (interim)" (hourly; S4U = runs without a window, also when signed out; falls back
                       to "only when signed in"). Used until the elevated setup replaces it.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\vault_setup.ps1
    Dry run of the setup.
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\vault_setup.ps1 -Apply
    Setup (elevated PowerShell: "Run as administrator").
.EXAMPLE
    vault_setup.ps1 -Status
.EXAMPLE
    vault_setup.ps1 -Undo -Apply
#>
[CmdletBinding()]
param(
    [switch]$Apply,
    [switch]$Status,
    [switch]$Undo,
    [switch]$Interim,
    [string]$SourceRoot,
    [string]$VaultRoot = 'C:\POSEKIOSK-Vault',
    [string]$GitHome,
    [string]$PythonHome,
    [switch]$NoRunNow,
    [ValidateRange(1, 240)][int]$WaitMinutes = 20
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'kiosk_common.psm1') -Force -DisableNameChecking

$TaskPath = '\POSEKIOSK\'
$TaskName = 'POSEKIOSK Vault Sync'
$InterimPath = '\'
$InterimName = 'POSEKIOSK Vault Sync (interim)'
$SidSystem = 'S-1-5-18'; $SidAdmins = 'S-1-5-32-544'; $SidAuthUsers = 'S-1-5-11'
$TrustedSids = @($SidSystem, $SidAdmins, 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')
$Utf8 = New-Object System.Text.UTF8Encoding($false)
$RunId = (Get-Date).ToString('yyyyMMddTHHmmss')

function Say([string]$Ko, [string]$En) { Write-Host $Ko; Write-Host ('    ' + $En) }
function Write-Section([string]$Title) { Write-Host ''; Write-Host ('== ' + $Title + ' ' + ('=' * [Math]::Max(3, 90 - $Title.Length))) }

if (-not $SourceRoot) { $SourceRoot = Split-Path -Parent $PSScriptRoot }
$SourceRoot = $SourceRoot.TrimEnd('\')
$VaultRoot = [System.IO.Path]::GetFullPath($VaultRoot).TrimEnd('\')
$Bin = Join-Path $VaultRoot 'bin'
$SetupDir = Join-Path $VaultRoot 'setup'
$JournalFile = Join-Path $SetupDir 'journal.json'
$SyncSource = Join-Path $PSScriptRoot 'vault_sync.ps1'
$SyncInstalled = Join-Path $Bin 'vault_sync.ps1'
$Ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$Elevated = Test-PosekioskElevated

# ------------------------------------------------------------------------------------------------ helpers

function Get-TaskArguments([switch]$Hidden) {
    $a = '-NoProfile -NonInteractive -ExecutionPolicy Bypass '
    if ($Hidden) { $a += '-WindowStyle Hidden ' }
    return ($a + ('-File "{0}" -Apply -SourceRoot "{1}" -VaultRoot "{2}"' -f $SyncInstalled, $SourceRoot, $VaultRoot))
}

function Get-VaultTask([string]$Path, [string]$Name) {
    try { return Get-ScheduledTask -TaskPath $Path -TaskName $Name -ErrorAction Stop } catch { return $null }
}

function Get-UntrustedWriters([string]$Path) {
    <# Who besides SYSTEM / Administrators / TrustedInstaller may change $Path (empty = administrator-only). #>
    $out = @()
    try { $acl = Get-Acl -LiteralPath $Path } catch { return @("ACL unreadable: $($_.Exception.Message)") }
    try { $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value } catch { $owner = [string]$acl.Owner }
    if ($TrustedSids -notcontains $owner) { $out += "owner $owner" }
    $mask = 0x2 -bor 0x4 -bor 0x40 -bor 0x10000 -bor 0x40000 -bor 0x80000 -bor 0x10000000 -bor 0x40000000
    foreach ($r in @($acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))) {
        if ([string]$r.AccessControlType -ne 'Allow') { continue }
        if (([int]$r.PropagationFlags -band [int][Security.AccessControl.PropagationFlags]::InheritOnly) -ne 0) { continue }
        if ($TrustedSids -contains $r.IdentityReference.Value) { continue }
        if (([int64]$r.FileSystemRights -band $mask) -ne 0) { $out += "$($r.IdentityReference.Value) may write ($($r.FileSystemRights))" }
    }
    return $out
}

function Get-AclSummary([string]$Path) {
    $acl = Get-Acl -LiteralPath $Path
    try { $owner = $acl.GetOwner([Security.Principal.NTAccount]).Value } catch { $owner = [string]$acl.Owner }
    $rules = @($acl.GetAccessRules($true, $true, [Security.Principal.NTAccount]) | ForEach-Object {
            '{0} {1} {2}{3}' -f $_.IdentityReference.Value, $_.AccessControlType, $_.FileSystemRights, $(if ($_.IsInherited) { ' (inherited)' } else { '' }) })
    return [pscustomobject]@{ Owner = $owner; Protected = $acl.AreAccessRulesProtected; Rules = $rules; Sddl = $acl.GetSecurityDescriptorSddlForm('All') }
}

function Get-FileSha([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
}

function Find-GitHome {
    <# The folder of a Git for Windows installation (contains cmd\git.exe). #>
    $c = @()
    if ($GitHome) { $c += $GitHome }
    $scoop = Join-Path $env:USERPROFILE 'scoop\apps\git\current'
    if (Test-Path -LiteralPath $scoop) {
        $item = Get-Item -LiteralPath $scoop -Force
        $target = @($item.Target) | Select-Object -First 1
        if ($target) { $c += [string]$target } else { $c += $scoop }
    }
    $cmd = Get-Command git.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) {
        $shim = [System.IO.Path]::ChangeExtension($cmd.Source, '.shim')
        $exe = $cmd.Source
        if (Test-Path -LiteralPath $shim) { foreach ($l in [System.IO.File]::ReadAllLines($shim)) { if ($l -match '^\s*path\s*=\s*"?([^"]+)"?\s*$') { $exe = $Matches[1] } } }
        if ($exe -match '(?i)^(.*)\\cmd\\git\.exe$') { $c += $Matches[1] }
    }
    foreach ($h in $c) {
        if ($h -and (Test-Path -LiteralPath (Join-Path $h 'cmd\git.exe'))) { return (Resolve-Path -LiteralPath $h).Path.TrimEnd('\') }
    }
    return $null
}

function Find-PythonHome {
    $c = @()
    if ($PythonHome) { $c += $PythonHome }
    $c += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313')
    foreach ($h in $c) {
        $exe = Join-Path $h 'python.exe'
        if ($h -and (Test-Path -LiteralPath $exe) -and (Test-PosekioskPsfSigned $exe) -and ([string](Get-Item -LiteralPath $exe).VersionInfo.ProductVersion).StartsWith('3.13.')) {
            return (Resolve-Path -LiteralPath $h).Path.TrimEnd('\')
        }
    }
    return $null
}

function Get-RuntimePlan {
    $pfGit = Join-Path $env:ProgramFiles 'Git\cmd\git.exe'
    $pfPy = Join-Path $env:ProgramFiles 'Python313\python.exe'
    $gitPlan = if (Test-Path -LiteralPath $pfGit) { [pscustomobject]@{ Copy = $false; From = $null; Note = "uses $pfGit (administrator-only folder)" } }
    else { $h = Find-GitHome; [pscustomobject]@{ Copy = [bool]$h; From = $h; Note = $(if ($h) { "copy $h -> $Bin\git" } else { 'NO Git for Windows found: the SYSTEM sync will skip the git copy (exit bit 1)' }) } }
    $pyPlan = if ((Test-Path -LiteralPath $pfPy) -and (Test-PosekioskPsfSigned $pfPy)) { [pscustomobject]@{ Copy = $false; From = $null; Note = "uses $pfPy (administrator-only folder)" } }
    else { $h = Find-PythonHome; [pscustomobject]@{ Copy = [bool]$h; From = $h; Note = $(if ($h) { "copy the python.org 3.13 runtime $h -> $Bin\python (standard library only, no site-packages)" } else { 'no PSF-signed python.org 3.13: databases are copied with their -wal/-shm instead of the backup API' }) } }
    return [pscustomobject]@{ Git = $gitPlan; Python = $pyPlan }
}

# ---- journal (setup only; kiosk_undo.ps1 never touches it, so a kiosk undo can not weaken the vault)

function Read-SetupJournal {
    if (Test-Path -LiteralPath $JournalFile) {
        try { return (Get-Content -LiteralPath $JournalFile -Raw -Encoding UTF8 | ConvertFrom-Json) } catch { Write-Host "note: journal unreadable ($($_.Exception.Message)); a new one is started next to it" }
    }
    return [pscustomobject]@{ schema = 1; entries = @() }
}

function Add-SetupJournal([string]$Action, $Target, $Before, $After) {
    if (-not (Test-Path -LiteralPath $SetupDir)) { New-Item -ItemType Directory -Path $SetupDir -Force | Out-Null }
    $j = Read-SetupJournal
    $entries = @($j.entries)
    $entries += [pscustomobject][ordered]@{ seq = $entries.Count + 1; time = (Get-Date).ToString('o'); run_id = $RunId; user = "$env:USERDOMAIN\$env:USERNAME"; action = $Action; target = $Target; before = $Before; after = $After }
    $j = [pscustomobject]@{ schema = 1; entries = $entries }
    $tmp = $JournalFile + '.tmp'
    [System.IO.File]::WriteAllText($tmp, (ConvertTo-Json -InputObject $j -Depth 8), $Utf8)
    Move-Item -LiteralPath $tmp -Destination $JournalFile -Force
}

function Invoke-Icacls([string[]]$Arguments) {
    $r = Invoke-PosekioskProcess (Get-PosekioskSystemTool 'icacls.exe') (ConvertTo-PosekioskArgumentString $Arguments) 1800
    $failed = 0
    if ($r.StdOut -match '(?i)Failed processing (\d+) files') { $failed = [int]$Matches[1] }
    return [pscustomobject]@{ ExitCode = $r.ExitCode; Failed = $failed; Text = ($r.StdOut + $r.StdErr).Trim() }
}

function Copy-Runtime([string]$From, [string]$To, [string[]]$ExcludeDirs) {
    $args2 = @($From, $To, '/E', '/XJ', '/COPY:DAT', '/DCOPY:DAT', '/R:1', '/W:1', '/NP', '/NFL', '/NDL', '/NJH', '/NJS')
    if ($ExcludeDirs.Count) { $args2 += @('/XD') + $ExcludeDirs }
    $r = Invoke-PosekioskProcess (Join-Path $env:SystemRoot 'System32\Robocopy.exe') (ConvertTo-PosekioskArgumentString $args2) 3600
    if ($r.ExitCode -ge 8) { throw "robocopy $From -> $To failed (exit $($r.ExitCode)): $($r.StdOut.Trim())" }
    return $r.ExitCode
}

function Wait-SyncIdle([int]$Seconds) {
    <# Waits until no vault_sync run holds the lock (the elevated setup can open it once the run is over). #>
    $lock = Join-Path $VaultRoot 'vault_sync.lock'
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ($true) {
        if (-not (Test-Path -LiteralPath $lock)) { return $true }
        try { $fs = [System.IO.File]::Open($lock, 'Open', 'ReadWrite', 'None'); $fs.Dispose(); return $true } catch { }
        if ((Get-Date) -gt $deadline) { return $false }
        Start-Sleep -Seconds 5
    }
}

function Show-LastRun {
    $f = Join-Path $VaultRoot 'logs\last_run.json'
    if (-not (Test-Path -LiteralPath $f)) { Write-Host '  last run: (none yet)'; return $null }
    $j = Get-Content -LiteralPath $f -Raw -Encoding UTF8 | ConvertFrom-Json
    Write-Host ("  last run {0} as {1}: exit {2}, {3} s" -f $j.finished, $j.user, $j.exit_code, $j.seconds)
    foreach ($p in $j.steps.PSObject.Properties) { Write-Host ("    {0,-6} {1} ({2} s){3}" -f $p.Name, $(if ($p.Value.ok) { 'ok' } else { 'FAILED' }), $p.Value.seconds, $(if ($p.Value.error) { ': ' + $p.Value.error } else { '' })) }
    if ($j.sizes) { Write-Host ("    vault size {0:N1} MB; free {1} GB" -f ($j.sizes.total_bytes / 1MB), $j.free_gb) }
    foreach ($p in @($j.problems)) { if ($p) { Write-Host "    problem: $p" } }
    return $j
}

# ================================================================================================ -Status
if ($Status) {
    Write-Host ("POSEKIOSK vault status - {0} - user {1}\{2}, elevated {3}" -f $VaultRoot, $env:USERDOMAIN, $env:USERNAME, $Elevated)
    Write-Section 'Vault folder / 보관소 폴더'
    if (-not (Test-Path -LiteralPath $VaultRoot)) { Say '보관소 폴더가 없습니다' "$VaultRoot does not exist (run vault_sync.ps1 -Apply or vault_setup.ps1 -Apply)"; exit 0 }
    $a = Get-AclSummary $VaultRoot
    $w = @(Get-UntrustedWriters $VaultRoot)
    Write-Host ("  owner {0}; inheritance {1}" -f $a.Owner, $(if ($a.Protected) { 'off (protected)' } else { 'ON (inherits from the drive)' }))
    foreach ($r in $a.Rules) { Write-Host "    $r" }
    if ($w.Count) { Say '  보호되지 않음: 일반 사용자가 바꾸거나 지울 수 있습니다' ('  NOT PROTECTED: ' + ($w -join '; ') + ' - run vault_setup.ps1 -Apply (elevated)') }
    else { Say '  보호됨: 관리자와 SYSTEM 만 바꿀 수 있습니다' '  protected: only administrators and SYSTEM can change or delete it' }
    Write-Section 'Programs in bin / bin 의 프로그램'
    $hs = Get-FileSha $SyncSource; $hi = Get-FileSha $SyncInstalled
    Write-Host ("  vault_sync.ps1 in bin: {0}" -f $(if (-not $hi) { 'MISSING' } elseif ($hs -eq $hi) { 'same as scripts\vault_sync.ps1' } else { 'DIFFERS from scripts\vault_sync.ps1 (re-run vault_setup.ps1 -Apply to update)' }))
    foreach ($exe in @((Join-Path $Bin 'git\cmd\git.exe'), (Join-Path $Bin 'python\python.exe'), (Join-Path $env:ProgramFiles 'Git\cmd\git.exe'), (Join-Path $env:ProgramFiles 'Python313\python.exe'))) {
        if (Test-Path -LiteralPath $exe) { $s = Get-PosekioskSignature $exe; Write-Host ("  {0}: {1} ({2})" -f $exe, $s.Status, $s.Signer) }
    }
    Write-Section 'Scheduled tasks / 예약 작업'
    foreach ($t in @(@($TaskPath, $TaskName), @($InterimPath, $InterimName))) {
        $task = Get-VaultTask $t[0] $t[1]
        if (-not $task) { Write-Host ("  {0}{1}: absent{2}" -f $t[0], $t[1], $(if (-not $Elevated -and $t[1] -eq $TaskName) { ' (or not visible without elevation)' } else { '' })); continue }
        $i = Get-ScheduledTaskInfo -TaskPath $t[0] -TaskName $t[1]
        Write-Host ("  {0}{1}: {2}, runs as {3} ({4}); last run {5}, result {6}; next run {7}" -f $t[0], $t[1], $task.State, $task.Principal.UserId, $task.Principal.LogonType, $i.LastRunTime, $i.LastTaskResult, $i.NextRunTime)
    }
    Write-Section 'Last sync / 마지막 동기화'
    $null = Show-LastRun
    $drive = New-Object System.IO.DriveInfo([System.IO.Path]::GetPathRoot($VaultRoot))
    Write-Host ("  free space on {0}: {1:N1} GB" -f $drive.Name, ($drive.AvailableFreeSpace / 1GB))
    Write-Host ("  log: {0}" -f (Join-Path $VaultRoot ('logs\vault_sync_' + (Get-Date).ToString('yyyy-MM') + '.log')))
    exit 0
}

# ================================================================================================ -Undo
if ($Undo) {
    Write-Host ("POSEKIOSK vault setup - UNDO {0}" -f $(if ($Apply) { '' } else { '- DRY RUN (nothing will be changed)' }))
    $tasks = @()
    foreach ($t in @(@($TaskPath, $TaskName), @($InterimPath, $InterimName))) { $task = Get-VaultTask $t[0] $t[1]; if ($task) { $tasks += [pscustomobject]@{ Path = $t[0]; Name = $t[1] } } }
    if (-not $tasks.Count) { Write-Host ("  no vault task registered{0}" -f $(if (-not $Elevated) { ' (a SYSTEM task is not visible without elevation)' } else { '' })) }
    foreach ($t in $tasks) { Write-Host ("  would unregister {0}{1}" -f $t.Path, $t.Name) }
    Say '보관소 데이터와 보호 권한은 그대로 둡니다 (삭제하지 않음).' "Vault data and its protection stay as they are (nothing is deleted). Deleting the vault is a deliberate administrator act: scripts\README.md."
    if (-not $Apply) { Write-Host ''; Write-Host 'Dry run: nothing was changed. Re-run with -Undo -Apply.'; exit 0 }
    if ($tasks.Count -and -not $Elevated -and @($tasks | Where-Object { $_.Name -eq $TaskName }).Count) { Write-Host 'REFUSED: removing the SYSTEM task needs an elevated PowerShell ("Run as administrator").'; exit 4 }
    foreach ($t in $tasks) {
        $xml = [string](Export-ScheduledTask -TaskPath $t.Path -TaskName $t.Name)
        if (Test-Path -LiteralPath $VaultRoot) { try { Add-SetupJournal 'undo_unregister_task' "$($t.Path)$($t.Name)" ([pscustomobject]@{ exists = $true; xml = $xml }) ([pscustomobject]@{ exists = $false }) } catch { Write-Host "note: not journaled ($($_.Exception.Message))" } }
        Unregister-ScheduledTask -TaskPath $t.Path -TaskName $t.Name -Confirm:$false
        Write-Host ("  unregistered {0}{1}" -f $t.Path, $t.Name)
    }
    Say '완료: 예약 작업만 제거했습니다.' 'Done: only the scheduled task(s) were removed.'
    exit 0
}

# ================================================================================================ -Interim
if ($Interim) {
    Write-Host ("POSEKIOSK vault - interim per-user task - {0}" -f $(if ($Apply) { 'APPLY' } else { 'DRY RUN (nothing will be changed)' }))
    $me = "$env:USERDOMAIN\$env:USERNAME"
    Write-Host ("  task {0}{1} for {2}: hourly, {3}" -f $InterimPath, $InterimName, $me, ($Ps + ' ' + (Get-TaskArguments -Hidden)))
    if (Get-VaultTask $TaskPath $TaskName) { Write-Host '  the SYSTEM task already exists: the interim task is not needed.'; exit 0 }
    if (Test-Path -LiteralPath $VaultRoot) {
        $w = @(Get-UntrustedWriters $VaultRoot)
        if (-not $w.Count) { Write-Host '  the vault is already protected (vault_setup.ps1 -Apply ran): use the SYSTEM task.'; exit 0 }
    }
    if (-not $Apply) { Write-Host 'Dry run: nothing was changed. Re-run with -Interim -Apply (no elevation needed).'; exit 0 }
    foreach ($d in @($VaultRoot, $Bin)) { if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null } }
    Copy-Item -LiteralPath $SyncSource -Destination $SyncInstalled -Force
    $act = New-ScheduledTaskAction -Execute $Ps -Argument (Get-TaskArguments -Hidden) -WorkingDirectory $VaultRoot
    $first = (Get-Date).Date.AddHours((Get-Date).Hour + 1).AddMinutes(17)
    $triggers = @((New-ScheduledTaskTrigger -Once -At $first -RepetitionInterval (New-TimeSpan -Hours 1)), (New-ScheduledTaskTrigger -AtLogOn -User $me))
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 4) -Priority 7
    $desc = 'POSEKIOSK protected vault, interim: hourly additive copy of the project into ' + $VaultRoot + ' (vault_sync.ps1). Replaced by \POSEKIOSK\POSEKIOSK Vault Sync (SYSTEM) when vault_setup.ps1 -Apply runs elevated.'
    $mode = $null
    foreach ($logon in @('S4U', 'Interactive')) {
        try {
            $pr = New-ScheduledTaskPrincipal -UserId $me -LogonType $logon -RunLevel Limited
            $null = Register-ScheduledTask -TaskPath $InterimPath -TaskName $InterimName -Action $act -Trigger $triggers -Principal $pr -Settings $settings -Description $desc -Force -ErrorAction Stop
            $mode = $logon; break
        } catch { Write-Host ("  {0} registration not possible: {1}" -f $logon, $_.Exception.Message) }
    }
    if (-not $mode) { Write-Host 'FAILED: the interim task could not be registered.'; exit 1 }
    Say ("임시 작업 등록됨 ({0})" -f $mode) ("registered {0}{1} as {2} ({3}{4}); first hourly run {5}" -f $InterimPath, $InterimName, $me, $mode, $(if ($mode -eq 'S4U') { ': no window, runs also when signed out' } else { ': only while signed in' }), $first.ToString('HH:mm'))
    exit 0
}

# ================================================================================================ setup
Write-Host ("POSEKIOSK vault setup - {0}" -f $(if ($Apply) { 'APPLY' } else { 'DRY RUN (nothing will be changed)' }))
Write-Host ("project {0} -> vault {1}; user {2}\{3}, elevated {4}" -f $SourceRoot, $VaultRoot, $env:USERDOMAIN, $env:USERNAME, $Elevated)
if (-not (Test-Path -LiteralPath (Join-Path $SourceRoot '.git'))) { Write-Host "FAILED: $SourceRoot is not the project (no .git); pass -SourceRoot"; exit 2 }
if (-not (Test-Path -LiteralPath $SyncSource)) { Write-Host "FAILED: $SyncSource missing"; exit 2 }

$plan = Get-RuntimePlan
Write-Section 'Plan / 계획'
Say '1. 보관소 폴더' ("1. vault folder {0}: {1}" -f $VaultRoot, $(if (Test-Path -LiteralPath $VaultRoot) { 'exists' } else { 'will be created' }))
$it = Get-VaultTask $InterimPath $InterimName
Say '2. 임시 사용자 작업 제거' ("2. interim task {0}{1}: {2}" -f $InterimPath, $InterimName, $(if ($it) { 'will be removed' } else { 'absent' }))
Say '3. 권한: 상속 끔, SYSTEM/Administrators 모든 권한, 인증된 사용자 읽기/실행, 소유자 Administrators' ("3. ACL: inheritance off; SYSTEM + Administrators full control; Authenticated Users read & execute; owner Administrators (folder and contents)")
$binNote = 'will be created'
if (Test-Path -LiteralPath $VaultRoot) {
    $a = Get-AclSummary $VaultRoot
    Write-Host ("   now: owner {0}; inheritance {1}; {2}" -f $a.Owner, $(if ($a.Protected) { 'off' } else { 'on' }), ($a.Rules -join '; '))
    if (Test-Path -LiteralPath $Bin) {
        $binNote = if (-not @(Get-UntrustedWriters $VaultRoot).Count -and -not @(Get-UntrustedWriters $Bin).Count) { 'exists (protected): updated in place' } else { "exists but was writable by normal users: moved to $VaultRoot\quarantine\ and rebuilt" }
    }
}
Say '4. 보호한 뒤에 실행 파일을 bin 에 복사 (SYSTEM 은 사용자가 바꿀 수 있는 파일을 실행하지 않음)' ("4. after the protection, bin ($binNote): vault_sync.ps1 -> $SyncInstalled; git: $($plan.Git.Note); python: $($plan.Python.Note)")
$st = Get-VaultTask $TaskPath $TaskName
Say '5. SYSTEM 예약 작업 등록 (시작 시 + 매시간)' ("5. task {0}{1} as SYSTEM, at start-up (+5 min) and hourly: {2}" -f $TaskPath, $TaskName, $(if ($st) { 'exists, will be re-registered' } else { 'will be registered' }))
Write-Host ("   {0} {1}" -f $Ps, (Get-TaskArguments))
Say '6. 한 번 실행하고 결과 확인' $(if ($NoRunNow) { '6. (skipped: -NoRunNow)' } else { "6. start it once and wait up to $WaitMinutes min for its result" })

if (-not $Apply) {
    Write-Host ''
    Write-Host 'Dry run: nothing was changed.'
    if (-not $Elevated) { Write-Host 'To apply: open PowerShell as administrator and run' } else { Write-Host 'To apply:' }
    Write-Host ("  powershell -NoProfile -ExecutionPolicy Bypass -File `"{0}`" -Apply" -f $PSCommandPath)
    exit 0
}
if (-not $Elevated) { Write-Host ''; Write-Host 'REFUSED: -Apply needs an elevated PowerShell ("Run as administrator").'; exit 4 }

$failedStep = 'folder'
try {
    Write-Section 'Applying / 적용'
    # What is in bin is trusted only if the vault and bin were already administrator-only before this run (a re-run).
    # Until the protection below, any normal user could write the vault, so a bin from that time may hold planted
    # programs or DLLs; the protection resets owners and permissions but cannot tell such files apart. That bin is
    # therefore moved aside (never run) and bin is rebuilt after the protection, from the signed sources.
    $binTrusted = (Test-Path -LiteralPath $Bin) -and -not @(Get-UntrustedWriters $VaultRoot).Count -and -not @(Get-UntrustedWriters $Bin).Count
    # 1. folder
    foreach ($d in @($VaultRoot, $SetupDir)) { if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null } }
    $before = Get-AclSummary $VaultRoot
    Add-SetupJournal 'snapshot_acl' $VaultRoot ([pscustomobject]@{ owner = $before.Owner; protected = $before.Protected; sddl = $before.Sddl }) $null
    Write-Host '  [1] vault folder ready; previous ACL journaled'

    # 2. interim task off, running sync finished (it writes as the user; the protection would make it fail half-way)
    $failedStep = 'interim'
    foreach ($t in @(@($InterimPath, $InterimName), @($TaskPath, $InterimName))) {
        $task = Get-VaultTask $t[0] $t[1]
        if (-not $task) { continue }
        $xml = [string](Export-ScheduledTask -TaskPath $t[0] -TaskName $t[1])
        Add-SetupJournal 'unregister_interim_task' "$($t[0])$($t[1])" ([pscustomobject]@{ exists = $true; xml = $xml }) ([pscustomobject]@{ exists = $false })
        Unregister-ScheduledTask -TaskPath $t[0] -TaskName $t[1] -Confirm:$false
        Write-Host ("  [2] removed the interim task {0}{1}" -f $t[0], $t[1])
    }
    if (-not (Wait-SyncIdle 900)) { throw 'a vault_sync run still holds the lock after 15 minutes' }
    Write-Host '  [2] no sync running'

    # 3. protection (before anything is put into bin)
    $failedStep = 'acl'
    $r = Invoke-Icacls @($VaultRoot, '/inheritance:r', '/grant:r', "*$($SidSystem):(OI)(CI)F", "*$($SidAdmins):(OI)(CI)F", "*$($SidAuthUsers):(OI)(CI)RX")
    if ($r.ExitCode -ne 0) { throw "icacls (root) failed: $($r.Text)" }
    $acl = Get-Acl -LiteralPath $VaultRoot
    foreach ($rule in @($acl.GetAccessRules($true, $false, [Security.Principal.SecurityIdentifier]))) {
        $sid = $rule.IdentityReference.Value
        if (@($SidSystem, $SidAdmins, $SidAuthUsers) -notcontains $sid) {
            $x = Invoke-Icacls @($VaultRoot, '/remove', "*$sid")
            Write-Host ("      removed the explicit entry for {0} (icacls {1})" -f $sid, $x.ExitCode)
        }
    }
    # icacls /C keeps going and can exit 0 although items failed (measured 2026-11-15): judge by its own count
    $children = @(Get-ChildItem -LiteralPath $VaultRoot -Force)
    if ($children.Count) {
        $r = Invoke-Icacls @((Join-Path $VaultRoot '*'), '/reset', '/T', '/C', '/Q')
        if ($r.ExitCode -ne 0 -or $r.Failed -gt 0) { throw "icacls /reset failed on $($r.Failed) item(s) (exit $($r.ExitCode)): $($r.Text)" }
    }
    $r = Invoke-Icacls @($VaultRoot, '/setowner', "*$SidAdmins", '/T', '/C', '/Q')
    if ($r.ExitCode -ne 0 -or $r.Failed -gt 0) { throw "icacls /setowner failed on $($r.Failed) item(s) (exit $($r.ExitCode)): $($r.Text)" }
    $after = Get-AclSummary $VaultRoot
    $w = @(Get-UntrustedWriters $VaultRoot)
    if ($w.Count) { throw ('the vault is still writable by non-administrators: ' + ($w -join '; ')) }
    Add-SetupJournal 'protect_acl' $VaultRoot ([pscustomobject]@{ sddl = $before.Sddl }) ([pscustomobject]@{ sddl = $after.Sddl })
    Write-Host ("  [3] protected: owner {0}; {1}" -f $after.Owner, ($after.Rules -join '; '))

    # 4. bin, built inside the protected folder
    $failedStep = 'bin'
    if ((Test-Path -LiteralPath $Bin) -and -not $binTrusted) {
        $quarantine = Join-Path $VaultRoot 'quarantine'
        if (-not (Test-Path -LiteralPath $quarantine)) { New-Item -ItemType Directory -Path $quarantine -Force | Out-Null }
        $aside = Join-Path $quarantine ('bin-from-before-protection-' + $RunId)
        try { Move-Item -LiteralPath $Bin -Destination $aside -ErrorAction Stop }
        catch { throw "could not move aside $Bin, which was created while the vault was writable by normal users (a file in it may be in use: restart the PC and run this again): $($_.Exception.Message)" }
        Add-SetupJournal 'quarantine_untrusted_bin' $Bin ([pscustomobject]@{ path = $Bin }) ([pscustomobject]@{ path = $aside })
        Write-Host ("  [4] moved {0} (created before the protection; never run) to {1}" -f $Bin, $aside)
    }
    if (-not (Test-Path -LiteralPath $Bin)) { New-Item -ItemType Directory -Path $Bin -Force | Out-Null }
    $old = Get-FileSha $SyncInstalled
    Copy-Item -LiteralPath $SyncSource -Destination $SyncInstalled -Force
    $new = Get-FileSha $SyncInstalled
    if ($new -ne (Get-FileSha $SyncSource)) { throw 'vault_sync.ps1 copy does not match its source' }
    if ($old -ne $new) { Add-SetupJournal 'copy_vault_sync' $SyncInstalled ([pscustomobject]@{ sha256 = $old }) ([pscustomobject]@{ sha256 = $new }) }
    Write-Host ("  [4] {0} ({1})" -f $SyncInstalled, $(if ($old -eq $new) { 'unchanged' } else { 'installed' }))
    if ($plan.Git.Copy) {
        $rc = Copy-Runtime $plan.Git.From (Join-Path $Bin 'git') @((Join-Path $plan.Git.From 'tmp'))
        $g = Join-Path $Bin 'git\cmd\git.exe'
        $sig = Get-PosekioskSignature $g
        if ($sig.Status -ne 'Valid') { throw "copied git.exe is not validly signed ($($sig.Status))" }
        $v = Invoke-PosekioskProcess $g '--version' 60
        Add-SetupJournal 'copy_git_runtime' (Join-Path $Bin 'git') ([pscustomobject]@{ from = $plan.Git.From }) ([pscustomobject]@{ version = $v.StdOut.Trim(); signer = $sig.Signer })
        Write-Host ("      git runtime: {0} (robocopy {1}, {2}, signed by {3})" -f (Join-Path $Bin 'git'), $rc, $v.StdOut.Trim(), $sig.Signer)
    } else { Write-Host "      git: $($plan.Git.Note)" }
    if ($plan.Python.Copy) {
        $from = $plan.Python.From
        $rc = Copy-Runtime $from (Join-Path $Bin 'python') @(
            (Join-Path $from 'Lib\site-packages'), (Join-Path $from 'Scripts'), (Join-Path $from 'Tools'), (Join-Path $from 'Doc'),
            (Join-Path $from 'include'), (Join-Path $from 'libs'), (Join-Path $from 'tcl'), (Join-Path $from 'Lib\test'),
            (Join-Path $from 'Lib\idlelib'), (Join-Path $from 'Lib\tkinter'), (Join-Path $from 'Lib\turtledemo'), (Join-Path $from 'Lib\ensurepip'))
        $p = Join-Path $Bin 'python\python.exe'
        if (-not (Test-PosekioskPsfSigned $p)) { throw 'copied python.exe is not PSF-signed' }
        $v = Invoke-PosekioskProcess $p '-I -S -B -c "import sqlite3, json, pathlib, sys; print(sys.version.split()[0], sqlite3.sqlite_version)"' 60
        if ($v.ExitCode -ne 0) { throw "copied python does not start: $($v.StdErr.Trim())" }
        Add-SetupJournal 'copy_python_runtime' (Join-Path $Bin 'python') ([pscustomobject]@{ from = $from }) ([pscustomobject]@{ version = $v.StdOut.Trim() })
        Write-Host ("      python runtime: {0} (robocopy {1}; python / sqlite {2})" -f (Join-Path $Bin 'python'), $rc, $v.StdOut.Trim())
    } else { Write-Host "      python: $($plan.Python.Note)" }
    $w = @()
    foreach ($x in @($Bin, $SyncInstalled, (Join-Path $Bin 'git'), (Join-Path $Bin 'git\cmd'), (Join-Path $Bin 'git\mingw64\bin'), (Join-Path $Bin 'python'), (Join-Path $Bin 'python\DLLs'), (Join-Path $Bin 'python\Lib'))) {
        if (Test-Path -LiteralPath $x) { $w += @(Get-UntrustedWriters $x | ForEach-Object { "${x}: $_" }) }
    }
    if ($w.Count) { throw ('bin is writable by non-administrators: ' + ($w -join '; ')) }

    # 5. SYSTEM task
    $failedStep = 'task'
    $existing = Get-VaultTask $TaskPath $TaskName
    $xml = if ($existing) { [string](Export-ScheduledTask -TaskPath $TaskPath -TaskName $TaskName) } else { $null }
    Add-SetupJournal 'register_system_task' "$TaskPath$TaskName" ([pscustomobject]@{ exists = [bool]$existing; xml = $xml }) ([pscustomobject]@{ arguments = (Get-TaskArguments) })
    $act = New-ScheduledTaskAction -Execute $Ps -Argument (Get-TaskArguments) -WorkingDirectory $VaultRoot
    $boot = New-ScheduledTaskTrigger -AtStartup
    $boot.Delay = 'PT5M'
    $first = (Get-Date).Date.AddHours((Get-Date).Hour + 1).AddMinutes(7)
    $hourly = New-ScheduledTaskTrigger -Once -At $first -RepetitionInterval (New-TimeSpan -Hours 1)
    $principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 4) -Priority 7
    $desc = "POSEKIOSK protected vault: hourly additive copy of $SourceRoot into $VaultRoot (git mirror of every branch, working tree, kiosk databases). Never deletes project data. scripts\README.md, vault_setup.ps1 -Status / -Undo."
    $null = Register-ScheduledTask -TaskPath $TaskPath -TaskName $TaskName -Action $act -Trigger @($boot, $hourly) -Principal $principal -Settings $settings -Description $desc -Force -ErrorAction Stop
    $chk = Get-VaultTask $TaskPath $TaskName
    $a0 = @($chk.Actions)[0]
    if ([string]$a0.Arguments -ne (Get-TaskArguments) -or [string]$chk.Principal.UserId -notmatch '(?i)SYSTEM|S-1-5-18') { throw "task read-back differs: $($a0.Arguments) as $($chk.Principal.UserId)" }
    Write-Host ("  [5] registered {0}{1} as {2}; first hourly run {3}, and 5 min after every start-up" -f $TaskPath, $TaskName, $chk.Principal.UserId, $first.ToString('HH:mm'))
    $failedStep = $null
} catch {
    Write-Host ''
    Write-Host ("FAILED at step '{0}': {1}" -f $failedStep, $_.Exception.Message)
    Say '설정이 중간에 멈췄습니다. 원인을 고친 뒤 다시 실행하면 이어서 진행됩니다 (보관소 데이터는 그대로).' 'Setup stopped. Fix the cause and run it again; it continues where it stopped (vault data untouched).'
    exit 1
}

# 6. one run now, as SYSTEM
$exitCode = 0
if (-not $NoRunNow) {
    Write-Section 'First SYSTEM run / 첫 SYSTEM 실행'
    $startedAt = Get-Date
    Start-ScheduledTask -TaskPath $TaskPath -TaskName $TaskName
    $deadline = $startedAt.AddMinutes($WaitMinutes)
    $info = $null
    do {
        Start-Sleep -Seconds 5
        $task = Get-VaultTask $TaskPath $TaskName
        $info = Get-ScheduledTaskInfo -TaskPath $TaskPath -TaskName $TaskName
        $done = ([string]$task.State -ne 'Running') -and $info.LastRunTime -ge $startedAt.AddSeconds(-5)
    } while (-not $done -and (Get-Date) -lt $deadline)
    if (-not $done) {
        Say "작업이 아직 실행 중입니다 ($WaitMinutes 분 초과). 나중에 -Status 로 확인하세요." "The task is still running after $WaitMinutes min; check later with vault_setup.ps1 -Status."
        $exitCode = 6
    } else {
        Write-Host ("  task result: {0} (0 = OK; bits 1 git, 2 files, 4 databases, 8 verification/retention/log, 16 busy, 32 cannot start)" -f $info.LastTaskResult)
        $null = Show-LastRun
        if ([int64]$info.LastTaskResult -ne 0) { $exitCode = 6 }
    }
}
Write-Section 'Done / 완료'
Say '보관소가 보호되었고 SYSTEM 작업이 매시간 복사합니다. 상태 확인: vault_setup.ps1 -Status' "The vault is protected and the SYSTEM task copies the project every hour. Status: vault_setup.ps1 -Status"
Say '되돌리기(작업만 제거, 데이터는 유지): vault_setup.ps1 -Undo -Apply' 'Undo (removes the task only, keeps the data): vault_setup.ps1 -Undo -Apply'
Write-Host ("Journal: {0}" -f $JournalFile)
exit $exitCode
