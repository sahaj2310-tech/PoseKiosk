#requires -Version 5.1
<#
.SYNOPSIS
    Shared engine of the POSEKIOSK kiosk provisioning scripts (kiosk_apply.ps1, kiosk_undo.ps1, kiosk_status.ps1,
    offline_trust_test.ps1, deploy_env.ps1).

.DESCRIPTION
    Plan and evidence: research\notes\R6_windows_kiosk.md section 12, docs\ARCHITECTURE.md 13.5.
    The actions themselves are DATA in config\kiosk_provisioning.json. This module only knows how to READ, APPLY and
    UNDO each action kind:

      registry        a value in HKLM, HKCU or the kiosk user's hive (KIOSK, loaded with reg load when signed out)
      powercfg        an AC index of the active power scheme
      hibernate       powercfg /hibernate on|off
      mppreference    Defender *scan scheduling* preferences (never real-time / cloud / tamper settings)
      scheduled_task  one of three task templates under \POSEKIOSK\
      local_user      the local standard kiosk account
      directory_acl   NTFS permissions of the install and data roots (icacls; undo = journaled SDDL)
      file            a small text file (the undo launcher on the administrator desktop)
      capability      a Windows capability (Korean speech)
      manual          a step the operator does by hand (Sysinternals Autologon); verified and snapshotted only

    Safety rules enforced here:
      * The journal entry holding the PREVIOUS value is saved to disk BEFORE every change; undo restores exactly,
        including "the value / key / task / account did not exist".
      * Actions that target Smart App Control, Defender protection settings or BitLocker are rejected when the
        configuration is loaded (patterns below). Nothing in this module writes to those places.
      * This file is ASCII only: Windows PowerShell 5.1 reads BOM-less scripts in the ANSI code page.
#>

Set-StrictMode -Version 2.0

$script:PosekioskProvisioningVersion = '1.0.0'
$script:HiveMountName = 'POSEKIOSK_KIOSK'
$script:SidAdministrators = 'S-1-5-32-544'
$script:SidUsers = 'S-1-5-32-545'
$script:AllowedKinds = @('registry', 'powercfg', 'hibernate', 'mppreference', 'scheduled_task', 'local_user',
    'directory_acl', 'file', 'capability', 'manual')
# Owner rule: never touch Smart App Control (Code Integrity policy), Defender protection or BitLocker.
$script:ProtectedRegistryPattern = '(?i)(\\Control\\CI(\\|$)|\\Windows Defender|\\Microsoft Antimalware|BitLocker|\\FVE(\\|$)|\\DeviceGuard)'
$script:ProtectedMpPattern = '(?i)(realtime|antispyware|antivirus|behaviormonitor|ioav|onaccess|scriptscan|maps|cloud|tamper|exclusion|submitsample|blockatfirst|networkprotection|controlledfolder|attacksurface|puaprotection)'
$script:RegKindMap = @{ 'DWORD' = 'DWord'; 'QWORD' = 'QWord'; 'SZ' = 'String'; 'EXPAND_SZ' = 'ExpandString';
    'MULTI_SZ' = 'MultiString'; 'BINARY' = 'Binary' }

# ------------------------------------------------------------------------------------------------ small helpers

function Get-PosekioskProp {
    <# Property of a PSCustomObject / hashtable, or $Default when it is missing (safe under StrictMode). #>
    param($Object, [string]$Name, $Default = $null)
    if ($null -eq $Object) { return $Default }
    if ($Object -is [System.Collections.IDictionary]) {
        if ($Object.Contains($Name)) { return $Object[$Name] }
        return $Default
    }
    $p = $Object.PSObject.Properties[$Name]
    if ($null -eq $p) { return $Default }
    return $p.Value
}

function Set-PosekioskProp {
    param($Object, [string]$Name, $Value)
    Add-Member -InputObject $Object -NotePropertyName $Name -NotePropertyValue $Value -Force
}

function Get-PosekioskText {
    <# Bilingual text {ko, en} -> string for the chosen language ('both' = Korean first). #>
    param($Bilingual, [string]$Lang = 'both')
    $ko = [string](Get-PosekioskProp $Bilingual 'ko' '')
    $en = [string](Get-PosekioskProp $Bilingual 'en' '')
    switch ($Lang) {
        'ko' { if ($ko) { return $ko } return $en }
        'en' { if ($en) { return $en } return $ko }
        default {
            if ($ko -and $en) { return "$ko`n    $en" }
            return "$ko$en"
        }
    }
}

function Test-PosekioskElevated {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function ConvertTo-PosekioskArgumentString {
    <# Join arguments for a native command line, quoting the ones that need it (CreateProcess rules). #>
    param([string[]]$Arguments)
    $out = @()
    foreach ($a in $Arguments) {
        if ($null -eq $a) { continue }
        if ($a -eq '') { $out += '""'; continue }
        if ($a -notmatch '[\s"]') { $out += $a; continue }
        $escaped = $a -replace '(\\*)"', '$1$1\"'
        $escaped = $escaped -replace '(\\+)$', '$1$1'
        $out += '"' + $escaped + '"'
    }
    return ($out -join ' ')
}

function Invoke-PosekioskProcess {
    <# Run a native program, capture stdout/stderr and the exit code. No PowerShell stream redirection involved
       (in Windows PowerShell 5.1 redirecting a native stderr creates error records). #>
    param([Parameter(Mandatory)][string]$FilePath, [string]$Arguments = '', [int]$TimeoutSec = 300)
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $psi.Arguments = $Arguments
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $so = $p.StandardOutput.ReadToEndAsync()
    $se = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit($TimeoutSec * 1000)) {
        try { $p.Kill() } catch { }
        throw "Timed out after $TimeoutSec s: $FilePath $Arguments"
    }
    $p.WaitForExit()
    return [pscustomobject]@{ ExitCode = $p.ExitCode; StdOut = $so.Result; StdErr = $se.Result }
}

function Get-PosekioskSystemTool {
    param([string]$Name)
    return (Join-Path $env:SystemRoot ("System32\" + $Name))
}

# ------------------------------------------------------------------------------------------------ configuration

function Get-PosekioskDefaultConfigPath {
    return (Join-Path (Split-Path -Parent $PSScriptRoot) 'config\kiosk_provisioning.json')
}

function Test-PosekioskConfig {
    <# Returns a list of problems (empty = valid). Also enforces the never-touch rule. #>
    param($Config)
    $problems = New-Object System.Collections.Generic.List[string]
    $actions = @(Get-PosekioskProp $Config 'actions' @())
    if ($actions.Count -eq 0) { $problems.Add('no actions'); return $problems }
    $seen = @{}
    foreach ($a in $actions) {
        $id = [string](Get-PosekioskProp $a 'id' '')
        if ($id -notmatch '^[a-z0-9_]+$') { $problems.Add("bad id '$id'"); continue }
        if ($seen.ContainsKey($id)) { $problems.Add("duplicate id $id") }
        $seen[$id] = $true
        $tier = Get-PosekioskProp $a 'tier' 0
        if (@(1, 2, 3) -notcontains [int]$tier) { $problems.Add("$id`: tier must be 1, 2 or 3") }
        if (@('low', 'medium', 'high') -notcontains [string](Get-PosekioskProp $a 'risk' '')) { $problems.Add("$id`: risk must be low|medium|high") }
        $d = Get-PosekioskProp $a 'description' $null
        if (-not (Get-PosekioskProp $d 'ko' '') -or -not (Get-PosekioskProp $d 'en' '')) { $problems.Add("$id`: description.ko and description.en are required") }
        foreach ($f in 'apply', 'read', 'undo', 'evidence') {
            if (-not [string](Get-PosekioskProp $a $f '')) { $problems.Add("$id`: '$f' text is required") }
        }
        if ($null -eq (Get-PosekioskProp $a 'verified' $null)) { $problems.Add("$id`: 'verified' flag is required") }
        if ([int]$tier -eq 3 -and -not [bool](Get-PosekioskProp $a 'rehearse_first' $false)) { $problems.Add("$id`: tier 3 actions must be rehearse_first") }
        $kind = [string](Get-PosekioskProp $a 'kind' '')
        if ($script:AllowedKinds -notcontains $kind) { $problems.Add("$id`: unknown kind '$kind'"); continue }
        $items = @(Get-PosekioskProp $a 'items' @())
        if ($items.Count -eq 0) { $problems.Add("$id`: no items") }
        # Registry targets: 'registry' items and 'manual' snapshots are WRITTEN (apply or undo); 'manual' items are
        # only READ to verify an operator's step (e.g. that Smart App Control is off), so they may name protected keys.
        $regLike = New-Object System.Collections.Generic.List[object]
        if ($kind -eq 'registry') { foreach ($x in $items) { $regLike.Add([pscustomobject]@{ Item = $x; Written = $true }) } }
        if ($kind -eq 'manual') {
            foreach ($x in $items) { $regLike.Add([pscustomobject]@{ Item = $x; Written = $false }) }
            foreach ($x in @(Get-PosekioskProp $a 'snapshot' @())) { $regLike.Add([pscustomobject]@{ Item = $x; Written = $true }) }
        }
        foreach ($pair in $regLike) {
            $it = $pair.Item; $written = [bool]$pair.Written
            $hive = [string](Get-PosekioskProp $it 'hive' '')
            $path = [string](Get-PosekioskProp $it 'path' '')
            $vname = [string](Get-PosekioskProp $it 'name' '')
            if (@('HKLM', 'HKCU', 'KIOSK') -notcontains $hive) { $problems.Add("$id`: bad hive '$hive'") }
            if ($written -and ($path -match $script:ProtectedRegistryPattern -or $vname -match '(?i)VerifiedAndReputable')) {
                $problems.Add("$id`: target $hive\$path is protected (Smart App Control / Defender / BitLocker are never changed)")
            }
            # Escape hatches (R6 12): Shift override, Sign out, the machine-wide shell and userinit are never written.
            if ($written -and ($vname -match '(?i)^(IgnoreShiftOverride|NoLogoff|Userinit)$' -or ($hive -eq 'HKLM' -and $vname -ieq 'Shell'))) {
                $problems.Add("$id`: $hive\$path\$vname is protected (escape hatch: Shift override, Sign out, machine shell)")
            }
            if ($kind -eq 'registry' -and -not $script:RegKindMap.ContainsKey([string](Get-PosekioskProp $it 'type' ''))) {
                $problems.Add("$id`: bad registry type for $path")
            }
            if ($kind -eq 'registry' -and $hive -eq 'HKLM' -and $path -match '(?i)\\Winlogon$' -and ([string](Get-PosekioskProp $it 'name' '')) -ieq 'Shell') {
                $problems.Add("$id`: the machine-wide Winlogon Shell is never replaced (R6 4 option D)")
            }
        }
        if ($kind -eq 'mppreference') {
            foreach ($it in $items) {
                if ([string](Get-PosekioskProp $it 'name' '') -match $script:ProtectedMpPattern) {
                    $problems.Add("$id`: Defender setting '$($it.name)' is protected; only scan scheduling may be tuned")
                }
            }
        }
        if ($kind -eq 'manual' -and $null -eq (Get-PosekioskProp $a 'steps' $null)) { $problems.Add("$id`: manual actions need 'steps'") }
        if ($kind -eq 'manual' -and $null -eq (Get-PosekioskProp $a 'undo_steps' $null)) { $problems.Add("$id`: manual actions need 'undo_steps'") }
    }
    return $problems
}

function Read-PosekioskConfig {
    param([string]$Path)
    if (-not $Path) { $Path = Get-PosekioskDefaultConfigPath }
    if (-not (Test-Path -LiteralPath $Path)) { throw "Configuration not found: $Path" }
    $raw = [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8)
    $cfg = $raw | ConvertFrom-Json
    $problems = @(Test-PosekioskConfig $cfg)
    if ($problems.Count -gt 0) { throw ("Configuration {0} is invalid:`n - {1}" -f $Path, ($problems -join "`n - ")) }
    Set-PosekioskProp $cfg '_path' $Path
    return $cfg
}

function New-PosekioskContext {
    param([Parameter(Mandatory)]$Config, [string]$InstallRoot, [string]$DataRoot, [string]$JournalPath,
        [switch]$Apply, [switch]$AllowHiveMount, [string]$Lang = 'both')
    if (-not $InstallRoot) { $InstallRoot = [string]$Config.install_root }
    if (-not $DataRoot) { $DataRoot = [string]$Config.data_root }
    if (-not $JournalPath) { $JournalPath = [string]$Config.journal_path }
    $ctx = [pscustomobject]@{
        Config         = $Config
        InstallRoot    = $InstallRoot.TrimEnd('\')
        DataRoot       = $DataRoot.TrimEnd('\')
        JournalPath    = $JournalPath
        KioskUser      = [string]$Config.kiosk_user
        Computer       = $env:COMPUTERNAME
        Apply          = [bool]$Apply
        Elevated       = (Test-PosekioskElevated)
        AllowHiveMount = [bool]$AllowHiveMount
        Lang           = $Lang
        Hive           = $null
        Journal        = $null
        RunId          = (Get-Date).ToString('yyyyMMddTHHmmss')
        PowerBackup    = $null
        MpCache        = $null
        KioskPassword  = $null
        Messages       = New-Object System.Collections.Generic.List[string]
    }
    $ctx.Journal = Read-PosekioskJournal $JournalPath
    return $ctx
}

function Expand-PosekioskText {
    param($Ctx, $Value)
    if ($Value -isnot [string]) { return $Value }
    $map = [ordered]@{
        '{install_root}'  = $Ctx.InstallRoot
        '{data_root}'     = $Ctx.DataRoot
        '{kiosk_user}'    = $Ctx.KioskUser
        '{computer}'      = $Ctx.Computer
        '{scripts_dir}'   = (Join-Path $Ctx.InstallRoot 'scripts')
        '{admin_desktop}' = [Environment]::GetFolderPath('Desktop')
        '{powershell}'    = (Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe')
        '{system32}'      = (Join-Path $env:SystemRoot 'System32')
    }
    $s = $Value
    foreach ($k in $map.Keys) { $s = $s.Replace($k, [string]$map[$k]) }
    return $s
}

function Select-PosekioskActions {
    <# Cumulative tiers (Tier 2 = tiers 1 and 2). Optional actions only with -IncludeOptional or -Only.
       Tier 3 needs -Tier 3 AND -RehearsedRecovery. Returns @{ Actions; Errors }. #>
    param($Config, [int]$Tier = 1, [string[]]$Only, [string[]]$Skip, [switch]$IncludeOptional, [switch]$RehearsedRecovery)
    $all = @($Config.actions)
    $ids = @($all | ForEach-Object { $_.id })
    $errors = @()
    foreach ($x in @($Only) + @($Skip)) {
        if ($x -and $ids -notcontains $x) { $errors += "unknown action id '$x' (known: $($ids -join ', '))" }
    }
    $selected = @()
    foreach ($a in $all) {
        $t = [int]$a.tier
        $named = ($Only -and ($Only -contains $a.id))
        if ($Only -and -not $named) { continue }
        if ($Skip -and ($Skip -contains $a.id)) { continue }
        if (-not $named) {
            if ($t -gt $Tier) { continue }
            if ([bool](Get-PosekioskProp $a 'optional' $false) -and -not $IncludeOptional) { continue }
        }
        if ($t -eq 3 -and ($Tier -lt 3 -or -not $RehearsedRecovery)) {
            $errors += "$($a.id) is Tier 3 (rehearse first): it needs -Tier 3 and -RehearsedRecovery"
            continue
        }
        if ($named -and $t -gt $Tier) {
            $errors += "$($a.id) is Tier $t; pass -Tier $t to select it"
            continue
        }
        $selected += $a
    }
    return [pscustomobject]@{ Actions = $selected; Errors = $errors }
}

function Test-PosekioskActionNeedsElevation {
    param($Action)
    if ($Action.kind -eq 'registry') {
        foreach ($it in @($Action.items)) { if ($it.hive -ne 'HKCU') { return $true } }
        return $false
    }
    if ($Action.kind -eq 'file') { return $false }
    return $true
}

# ------------------------------------------------------------------------------------------------ journal

function ConvertFrom-PosekioskJournalFile {
    <# Parsed journal, or $null when the file is missing, empty or not a journal (e.g. zeroed by a power cut). #>
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    try {
        $text = [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8)
        if (-not $text.Trim().Trim([char]0)) { return $null }
        $j = $text | ConvertFrom-Json -ErrorAction Stop
        if ($null -eq $j -or $null -eq $j.PSObject.Properties['entries']) { return $null }
        Set-PosekioskProp $j 'entries' @(Get-PosekioskProp $j 'entries' @())
        return $j
    } catch { return $null }
}

function Read-PosekioskJournal {
    param([string]$Path)
    if ($Path -and (Test-Path -LiteralPath $Path)) {
        $j = ConvertFrom-PosekioskJournalFile $Path
        if ($null -ne $j) { return $j }
        # A power cut can leave the renamed journal empty or garbled: fall back to the previous generation (.bak),
        # which lacks at most the last entry. The damaged file is kept aside by Save-PosekioskJournal.
        $b = ConvertFrom-PosekioskJournalFile ($Path + '.bak')
        if ($null -ne $b) {
            Write-Warning "Journal $Path is unreadable; using $Path.bak (the newest entry may be missing - compare with kiosk_status.ps1)."
            return $b
        }
        throw "Journal $Path and its .bak are unreadable. Nothing can be undone automatically: use the manual recovery in scripts\README.md (section 5)."
    }
    return [pscustomobject]@{
        schema   = 1
        tool     = "POSEKIOSK kiosk provisioning $script:PosekioskProvisioningVersion"
        computer = $env:COMPUTERNAME
        created  = (Get-Date).ToString('o')
        entries  = @()
    }
}

function Save-PosekioskJournal {
    param($Ctx)
    $dir = Split-Path -Parent $Ctx.JournalPath
    if ($dir -and -not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
        # The journal decides what an elevated undo writes: only administrators and SYSTEM may change it.
        if ($Ctx.Elevated) {
            $null = Invoke-PosekioskProcess (Get-PosekioskSystemTool 'icacls.exe') (ConvertTo-PosekioskArgumentString @($dir, '/inheritance:r', '/grant:r', '*S-1-5-32-544:(OI)(CI)F', '*S-1-5-18:(OI)(CI)F', '*S-1-5-32-545:(OI)(CI)RX'))
        }
    }
    $Ctx.Journal.entries = @($Ctx.Journal.entries)
    $json = ConvertTo-Json -InputObject $Ctx.Journal -Depth 12
    $tmp = $Ctx.JournalPath + '.tmp'
    # Write-through and flush BEFORE the rename: the change that follows must never reach the disk without its
    # journal entry (a power cut otherwise can leave a renamed but empty journal).
    $bytes = (New-Object System.Text.UTF8Encoding($false)).GetBytes($json)
    $fs = New-Object System.IO.FileStream($tmp, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None, 4096, [System.IO.FileOptions]::WriteThrough)
    try { $fs.Write($bytes, 0, $bytes.Length); $fs.Flush($true) } finally { $fs.Dispose() }
    if (Test-Path -LiteralPath $Ctx.JournalPath) {
        if ($null -eq (ConvertFrom-PosekioskJournalFile $Ctx.JournalPath)) {
            Copy-Item -LiteralPath $Ctx.JournalPath -Destination ($Ctx.JournalPath + '.corrupt-' + (Get-Date).ToString('yyyyMMddTHHmmss')) -Force
        }
        [System.IO.File]::Replace($tmp, $Ctx.JournalPath, $Ctx.JournalPath + '.bak')
    } else {
        [System.IO.File]::Move($tmp, $Ctx.JournalPath)
    }
}

function Add-PosekioskJournalEntry {
    <# Creates and SAVES a 'pending' entry (state before the change). Call before touching the system. #>
    param($Ctx, $Action, [string]$Kind, $Target, $Before, $After, [string]$State = 'pending')
    $max = 0
    foreach ($e in @($Ctx.Journal.entries)) { if ([int]$e.seq -gt $max) { $max = [int]$e.seq } }
    $entry = [pscustomobject]@{
        seq         = $max + 1
        time        = (Get-Date).ToString('o')
        run_id      = $Ctx.RunId
        action      = [string]$Action.id
        tier        = [int]$Action.tier
        kind        = $Kind
        target      = $Target
        before      = $Before
        after       = $After
        state       = $State
        note        = ''
        undone_time = $null
        user        = "$env:USERDOMAIN\$env:USERNAME"
    }
    $Ctx.Journal.entries = @($Ctx.Journal.entries) + $entry
    Save-PosekioskJournal $Ctx
    return $entry
}

function Set-PosekioskJournalState {
    param($Ctx, $Entry, [string]$State, [string]$Note = '')
    Set-PosekioskProp $Entry 'state' $State
    if ($Note) { Set-PosekioskProp $Entry 'note' $Note }
    if ($State -eq 'undone') { Set-PosekioskProp $Entry 'undone_time' (Get-Date).ToString('o') }
    Save-PosekioskJournal $Ctx
}

function Get-PosekioskOpenEntries {
    <# Journal entries that still have something to restore, newest first. #>
    param($Ctx, [string[]]$Only)
    $open = @($Ctx.Journal.entries | Where-Object { @('pending', 'applied', 'failed', 'snapshot') -contains $_.state })
    if ($Only) { $open = @($open | Where-Object { $Only -contains $_.action }) }
    return @($open | Sort-Object -Property { [int]$_.seq } -Descending)
}

# ------------------------------------------------------------------------------------------------ registry

function Get-PosekioskBaseKey {
    param([string]$Hive)
    $view = [Microsoft.Win32.RegistryView]::Registry64
    switch ($Hive) {
        'HKLM' { return [Microsoft.Win32.RegistryKey]::OpenBaseKey([Microsoft.Win32.RegistryHive]::LocalMachine, $view) }
        'HKCU' { return [Microsoft.Win32.RegistryKey]::OpenBaseKey([Microsoft.Win32.RegistryHive]::CurrentUser, $view) }
        'HKU' { return [Microsoft.Win32.RegistryKey]::OpenBaseKey([Microsoft.Win32.RegistryHive]::Users, $view) }
        default { throw "unknown hive $Hive" }
    }
}

function ConvertTo-PosekioskJsonData {
    param([string]$Kind, $Data)
    if ($null -eq $Data) { return $null }
    switch ($Kind) {
        'Binary' { return [Convert]::ToBase64String([byte[]]$Data) }
        'None' { return [Convert]::ToBase64String([byte[]]@($Data)) }
        'MultiString' { return @([string[]]$Data) }
        'DWord' { return [int64][uint32]([BitConverter]::ToUInt32([BitConverter]::GetBytes([int32]$Data), 0)) }
        'QWord' { return [int64]$Data }
        default { return [string]$Data }
    }
}

function ConvertFrom-PosekioskJsonData {
    param([string]$Kind, $Data)
    # Unary comma: an empty or one-element array must reach RegistryKey.SetValue as an array, not unrolled.
    switch ($Kind) {
        'Binary' { return , ([Convert]::FromBase64String([string]$Data)) }
        'None' { return , ([Convert]::FromBase64String([string]$Data)) }
        'MultiString' { return , ([string[]]@($Data | Where-Object { $null -ne $_ })) }
        'DWord' { return [BitConverter]::ToInt32([BitConverter]::GetBytes([uint32][int64]$Data), 0) }
        'QWord' { return [int64]$Data }
        default { return [string]$Data }
    }
}

function Read-PosekioskRegValue {
    <# @{ KeyExists; Exists; Kind; Data } - Data in journal form (DWORD unsigned number, binary base64). #>
    param([string]$Hive, [string]$Path, [string]$Name)
    $base = Get-PosekioskBaseKey $Hive
    try {
        $key = $base.OpenSubKey($Path, $false)
        if ($null -eq $key) { return [pscustomobject]@{ KeyExists = $false; Exists = $false; Kind = $null; Data = $null } }
        try {
            $found = $false
            foreach ($n in $key.GetValueNames()) { if ($n -ieq $Name) { $found = $true; break } }
            if (-not $found) { return [pscustomobject]@{ KeyExists = $true; Exists = $false; Kind = $null; Data = $null } }
            $kind = $key.GetValueKind($Name).ToString()
            $data = $key.GetValue($Name, $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            return [pscustomobject]@{ KeyExists = $true; Exists = $true; Kind = $kind; Data = (ConvertTo-PosekioskJsonData $kind $data) }
        } finally { $key.Close() }
    } finally { $base.Close() }
}

function Test-PosekioskRegKeyExists {
    param([string]$Hive, [string]$Path)
    $base = Get-PosekioskBaseKey $Hive
    try {
        $k = $base.OpenSubKey($Path, $false)
        if ($null -eq $k) { return $false }
        $k.Close(); return $true
    } finally { $base.Close() }
}

function Get-PosekioskMissingKeys {
    <# Subkey paths (relative to the hive root) that do not exist yet, parent first. #>
    param([string]$Hive, [string]$Path)
    $missing = @()
    $cur = ''
    foreach ($part in ($Path -split '\\' | Where-Object { $_ })) {
        $cur = if ($cur) { "$cur\$part" } else { $part }
        if (-not (Test-PosekioskRegKeyExists $Hive $cur)) { $missing += $cur }
    }
    return $missing
}

function Write-PosekioskRegValue {
    param([string]$Hive, [string]$Path, [string]$Name, [string]$Kind, $Data)
    $base = Get-PosekioskBaseKey $Hive
    try {
        $key = $base.CreateSubKey($Path)
        if ($null -eq $key) { throw "cannot open or create $Hive\$Path" }
        try {
            $key.SetValue($Name, (ConvertFrom-PosekioskJsonData $Kind $Data), [Microsoft.Win32.RegistryValueKind]$Kind)
        } finally { $key.Close() }
    } finally { $base.Close() }
}

function Remove-PosekioskRegValue {
    param([string]$Hive, [string]$Path, [string]$Name)
    $base = Get-PosekioskBaseKey $Hive
    try {
        $key = $base.OpenSubKey($Path, $true)
        if ($null -eq $key) { return }
        try { $key.DeleteValue($Name, $false) } finally { $key.Close() }
    } finally { $base.Close() }
}

function Remove-PosekioskRegKeyIfEmpty {
    param([string]$Hive, [string]$Path)
    $base = Get-PosekioskBaseKey $Hive
    try {
        $key = $base.OpenSubKey($Path, $false)
        if ($null -eq $key) { return $true }
        $empty = ($key.SubKeyCount -eq 0 -and $key.ValueCount -eq 0)
        $key.Close()
        if (-not $empty) { return $false }
        $base.DeleteSubKey($Path, $false)
        return $true
    } finally { $base.Close() }
}

function Format-PosekioskRegData {
    param([string]$Kind, $Data)
    if ($null -eq $Data) { return '(null)' }
    switch ($Kind) {
        'DWord' { return ('{0} (0x{0:X})' -f [int64]$Data) }
        'QWord' { return ('{0}' -f [int64]$Data) }
        'MultiString' { return ('[' + ((@($Data) | ForEach-Object { '"' + $_ + '"' }) -join ', ') + ']') }
        'Binary' { return "base64:$Data" }
        default { return ('"' + [string]$Data + '"') }
    }
}

function Format-PosekioskRegCurrent {
    param($Current)
    if (-not $Current.Exists) { if ($Current.KeyExists) { return '(value absent)' } return '(key absent)' }
    return ('{0} {1}' -f $Current.Kind, (Format-PosekioskRegData $Current.Kind $Current.Data))
}

# ------------------------------------------------------------------------------------------------ kiosk hive

function Get-PosekioskLocalUser {
    param([string]$Name)
    try { return Get-LocalUser -Name $Name -ErrorAction Stop } catch { return $null }
}

function Get-PosekioskKioskHive {
    <# Where the kiosk user's HKCU is reachable: HKU\<sid> when signed in, else HKU\POSEKIOSK_KIOSK after reg load
       (elevated, and only when the context allows mounting). Result cached in the context. #>
    param($Ctx)
    if ($null -ne $Ctx.Hive) { return $Ctx.Hive }
    $h = [pscustomobject]@{ Available = $false; Name = $null; Sid = $null; Mounted = $false; Reason = '' }
    $Ctx.Hive = $h
    $user = Get-PosekioskLocalUser $Ctx.KioskUser
    if ($null -eq $user) { $h.Reason = "kiosk account '$($Ctx.KioskUser)' does not exist yet (Tier 2 creates it)"; return $h }
    $h.Sid = $user.SID.Value
    try {
        if (Test-PosekioskRegKeyExists 'HKU' $h.Sid) { $h.Available = $true; $h.Name = $h.Sid; $h.Reason = 'kiosk is signed in: using its loaded hive'; return $h }
    } catch {
        $h.Reason = "kiosk hive is loaded but not readable here ($($_.Exception.Message)); run elevated"; return $h
    }
    $profilePath = $null
    try { $profilePath = (Read-PosekioskRegValue 'HKLM' "SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList\$($h.Sid)" 'ProfileImagePath').Data } catch { }
    if (-not $profilePath) { $h.Reason = 'kiosk has never signed in (no profile yet): sign in once as kiosk, sign out, then re-run'; return $h }
    $dat = Join-Path ([Environment]::ExpandEnvironmentVariables([string]$profilePath)) 'NTUSER.DAT'
    if (-not (Test-Path -LiteralPath $dat)) { $h.Reason = "kiosk profile has no NTUSER.DAT ($dat): sign in once as kiosk, sign out, then re-run"; return $h }
    try {
        if (Test-PosekioskRegKeyExists 'HKU' $script:HiveMountName) {
            $h.Available = $true; $h.Name = $script:HiveMountName; $h.Mounted = $true
            $h.Reason = 'kiosk hive was already mounted (earlier interrupted run); it is unloaded at the end'
            return $h
        }
    } catch { }
    if (-not $Ctx.Elevated) { $h.Reason = 'reading the kiosk hive while kiosk is signed out needs an elevated PowerShell'; return $h }
    if (-not $Ctx.AllowHiveMount) { $h.Reason = 'kiosk hive not loaded (pass -MountKioskHive in an elevated PowerShell to read it)'; return $h }
    $r = Invoke-PosekioskProcess (Get-PosekioskSystemTool 'reg.exe') (ConvertTo-PosekioskArgumentString @('load', "HKU\$script:HiveMountName", $dat))
    if ($r.ExitCode -ne 0) { $h.Reason = "reg load failed: $(($r.StdErr + $r.StdOut).Trim())"; return $h }
    $h.Available = $true; $h.Name = $script:HiveMountName; $h.Mounted = $true; $h.Reason = "loaded $dat as HKU\$script:HiveMountName"
    return $h
}

function Dismount-PosekioskKioskHive {
    param($Ctx)
    $h = $Ctx.Hive
    $Ctx.Hive = $null
    if ($null -eq $h -or -not $h.Mounted) { return }
    for ($i = 0; $i -lt 6; $i++) {
        [GC]::Collect(); [GC]::WaitForPendingFinalizers()
        $r = Invoke-PosekioskProcess (Get-PosekioskSystemTool 'reg.exe') ("unload HKU\$script:HiveMountName")
        if ($r.ExitCode -eq 0) { return }
        Start-Sleep -Milliseconds 500
    }
    Write-Warning "Could not unload HKU\$script:HiveMountName; it is released at the next reboot. Do not sign in as kiosk before that."
}

function Resolve-PosekioskRegTarget {
    param($Ctx, $Item)
    $hive = [string]$Item.hive
    $path = Expand-PosekioskText $Ctx ([string]$Item.path)
    $name = Expand-PosekioskText $Ctx ([string](Get-PosekioskProp $Item 'name' ''))
    $t = [pscustomobject]@{ Hive = $hive; Sid = $null; BaseHive = $hive; Prefix = ''; Path = $path; FullPath = $path;
        Name = $name; Available = $true; Reason = ''; Display = '' }
    if ($hive -eq 'KIOSK') {
        $h = Get-PosekioskKioskHive $Ctx
        $t.Sid = $h.Sid
        if (-not $h.Available) { $t.Available = $false; $t.Reason = $h.Reason }
        else { $t.BaseHive = 'HKU'; $t.Prefix = $h.Name + '\'; $t.FullPath = $t.Prefix + $path }
    }
    $shown = if ($name) { $name } else { '(Default)' }
    $t.Display = "$hive\$path\$shown"
    return $t
}

# ------------------------------------------------------------------------------------------------ item state

function New-PosekioskItemState {
    param([string]$Target, [string]$Desired = '', [string]$Current = '', [string]$State = 'unknown', [string]$Note = '')
    return [pscustomobject]@{ Target = $Target; Desired = $Desired; Current = $Current; State = $State; Note = $Note }
}

function Test-PosekioskRegDataEqual {
    param([string]$Kind, $A, $B)
    switch ($Kind) {
        'DWord' { return ([int64]$A -eq [int64]$B) }
        'QWord' { return ([int64]$A -eq [int64]$B) }
        'MultiString' { return ((@($A) -join "`n") -ceq (@($B) -join "`n")) }
        default { return ([string]$A -ceq [string]$B) }
    }
}

function Get-PosekioskRegItemState {
    param($Ctx, $Item)
    $t = Resolve-PosekioskRegTarget $Ctx $Item
    $kind = $script:RegKindMap[[string]$Item.type]
    $desired = Expand-PosekioskText $Ctx $Item.value
    $st = New-PosekioskItemState -Target $t.Display -Desired ("$kind " + (Format-PosekioskRegData $kind $desired))
    if (-not $t.Available) { $st.State = 'deferred'; $st.Current = '?'; $st.Note = $t.Reason; return $st }
    try { $cur = Read-PosekioskRegValue $t.BaseHive $t.FullPath $t.Name }
    catch { $st.State = 'unknown'; $st.Note = "cannot read: $($_.Exception.Message)"; return $st }
    $st.Current = Format-PosekioskRegCurrent $cur
    if ($cur.Exists -and $cur.Kind -eq $kind -and (Test-PosekioskRegDataEqual $kind $cur.Data $desired)) { $st.State = 'match' } else { $st.State = 'mismatch' }
    return $st
}

function Get-PosekioskManualItemState {
    param($Ctx, $Item)
    $t = Resolve-PosekioskRegTarget $Ctx $Item
    $expect = [string](Get-PosekioskProp $Item 'expect' 'equals')
    $want = Expand-PosekioskText $Ctx (Get-PosekioskProp $Item 'value' $null)
    $desc = switch ($expect) { 'absent' { '(absent)' } 'not_equals' { "not `"$want`"" } default { "`"$want`"" } }
    $st = New-PosekioskItemState -Target $t.Display -Desired $desc
    try { $cur = Read-PosekioskRegValue $t.BaseHive $t.FullPath $t.Name }
    catch { $st.State = 'unknown'; $st.Note = "cannot read: $($_.Exception.Message)"; return $st }
    $st.Current = Format-PosekioskRegCurrent $cur
    $ok = switch ($expect) {
        'absent' { -not $cur.Exists }
        'not_equals' { -not ($cur.Exists -and [string]$cur.Data -eq [string]$want) }
        default { $cur.Exists -and ([string]$cur.Data -eq [string]$want) }
    }
    $st.State = if ($ok) { 'match' } else { 'mismatch' }
    return $st
}

# ---- powercfg

function Read-PosekioskPowerSetting {
    <# AC index of SCHEME_CURRENT <sub> <setting>; language independent (the last two hex lines are AC then DC).
       /qh (not /query) because several of these settings are hidden and /query prints nothing for them. #>
    param([string]$Subgroup, [string]$Setting)
    $r = Invoke-PosekioskProcess (Get-PosekioskSystemTool 'powercfg.exe') ("/qh SCHEME_CURRENT $Subgroup $Setting")
    if ($r.ExitCode -ne 0) { return [pscustomobject]@{ Exists = $false; Ac = $null; Error = ($r.StdErr + $r.StdOut).Trim() } }
    # The AC and DC index are the LAST two non-empty lines. Insist on that shape: if a build ever printed only the AC
    # line, "second-to-last hex line" would silently be the range increment and the journal would hold a wrong value.
    $lines = @($r.StdOut -split "`r?`n" | Where-Object { $_.Trim() })
    $hex = '^[^:]*:\s*0x([0-9a-fA-F]{1,8})\s*$'
    if ($lines.Count -lt 3 -or $lines[-1] -notmatch $hex -or $lines[-2] -notmatch $hex) {
        return [pscustomobject]@{ Exists = $false; Ac = $null; Error = 'setting not reported by powercfg on this PC (no AC/DC index lines)' }
    }
    $null = $lines[-2] -match $hex
    return [pscustomobject]@{ Exists = $true; Ac = [Convert]::ToInt64($Matches[1], 16); Error = '' }
}

function Get-PosekioskActiveScheme {
    $r = Invoke-PosekioskProcess (Get-PosekioskSystemTool 'powercfg.exe') '/getactivescheme'
    $m = [regex]::Match($r.StdOut, '[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}')
    if (-not $m.Success) { throw 'cannot determine the active power scheme' }
    return $m.Value
}

function Get-PosekioskPowerItemState {
    param($Ctx, $Item)
    $label = [string](Get-PosekioskProp $Item 'label' '')
    $st = New-PosekioskItemState -Target ("powercfg AC {0} {1} ({2})" -f $Item.subgroup, $Item.setting, $label) -Desired ([string]$Item.value)
    try { $cur = Read-PosekioskPowerSetting $Item.subgroup $Item.setting }
    catch { $st.State = 'unknown'; $st.Note = $_.Exception.Message; return $st }
    if (-not $cur.Exists) {
        $st.Current = '(not present)'; $st.Note = $cur.Error
        $st.State = if ([bool](Get-PosekioskProp $Item 'optional' $false)) { 'not_present' } else { 'unknown' }
        return $st
    }
    $st.Current = [string]$cur.Ac
    $st.State = if ([int64]$cur.Ac -eq [int64]$Item.value) { 'match' } else { 'mismatch' }
    return $st
}

# ---- hibernate

function Read-PosekioskHibernate {
    # HibernateEnabled is written by powercfg /hibernate; until then HibernateEnabledDefault holds the state [M].
    foreach ($n in 'HibernateEnabled', 'HibernateEnabledDefault') {
        $v = Read-PosekioskRegValue 'HKLM' 'SYSTEM\CurrentControlSet\Control\Power' $n
        if ($v.Exists) { return ([int64]$v.Data -ne 0) }
    }
    return $null
}

function Get-PosekioskHibernateItemState {
    param($Ctx, $Item)
    $want = [bool]$Item.enabled
    $st = New-PosekioskItemState -Target 'hibernation (HKLM\SYSTEM\CurrentControlSet\Control\Power\HibernateEnabled)' -Desired ($(if ($want) { 'on' } else { 'off' }))
    $cur = Read-PosekioskHibernate
    if ($null -eq $cur) { $st.State = 'unknown'; $st.Current = '(not reported)'; return $st }
    $st.Current = if ($cur) { 'on' } else { 'off' }
    $st.State = if ($cur -eq $want) { 'match' } else { 'mismatch' }
    return $st
}

# ---- Defender scan preferences

function Format-PosekioskMpValue {
    param($Value)
    if ($null -eq $Value) { return '(null)' }
    if ($Value -is [TimeSpan]) { return $Value.ToString('hh\:mm\:ss') }
    if ($Value -is [DateTime]) { return $Value.ToString('HH:mm:ss') }
    if ($Value -is [bool]) { return $Value.ToString() }
    return [string]$Value
}

function ConvertTo-PosekioskMpArgument {
    param([string]$Name, $Value)
    if ($Name -match 'Time$') { return [DateTime]::Today.Add([TimeSpan]::Parse([string]$Value)) }
    if ($Value -is [bool]) { return $Value }
    if ([string]$Value -match '^(?i)(true|false)$') { return [bool]::Parse([string]$Value) }
    return [int]$Value
}

function Get-PosekioskMpPreference {
    param($Ctx)
    if ($null -eq $Ctx.MpCache) {
        try { $Ctx.MpCache = Get-MpPreference -ErrorAction Stop } catch { $Ctx.MpCache = $_.Exception.Message }
    }
    return $Ctx.MpCache
}

function Get-PosekioskMpItemState {
    param($Ctx, $Item)
    $st = New-PosekioskItemState -Target "Defender $($Item.name)" -Desired (Format-PosekioskMpValue $Item.value)
    $mp = Get-PosekioskMpPreference $Ctx
    if ($mp -is [string]) { $st.State = 'unknown'; $st.Note = "Get-MpPreference failed: $mp"; return $st }
    $p = $mp.PSObject.Properties[[string]$Item.name]
    if ($null -eq $p) { $st.State = 'unknown'; $st.Note = 'property not reported'; return $st }
    $st.Current = Format-PosekioskMpValue $p.Value
    $st.State = if ($st.Current -ieq $st.Desired) { 'match' } else { 'mismatch' }
    return $st
}

# ---- scheduled tasks

function Get-PosekioskTaskSpec {
    <# Expected task definition as plain data (no Task Scheduler objects are created here). #>
    param($Ctx, $Item)
    $ps = Expand-PosekioskText $Ctx '{powershell}'
    $kioskUser = "$($Ctx.Computer)\$($Ctx.KioskUser)"
    switch ([string]$Item.template) {
        'kiosk_supervisor' {
            $script = Join-Path $Ctx.InstallRoot 'scripts\run_kiosk.ps1'
            return [pscustomobject]@{
                Execute = $ps
                Arguments = ('-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}" -OnStop SignOut' -f $script)
                WorkingDirectory = $Ctx.InstallRoot
                UserId = $kioskUser; LogonType = 'Interactive'; RunLevel = 'Limited'
                Priority = 4; TimeLimit = 'PT0S'; MultipleInstances = 'IgnoreNew'
                Triggers = @('MSFT_TaskLogonTrigger', 'MSFT_TaskTimeTrigger')
                RepeatMinutes = [int](Get-PosekioskProp $Item 'repeat_minutes' 1)
                At = $null
            }
        }
        'nightly_restart' {
            return [pscustomobject]@{
                Execute = (Expand-PosekioskText $Ctx '{system32}\shutdown.exe'); Arguments = '/r /f /t 60 /d p:0:0'; WorkingDirectory = $null
                UserId = 'SYSTEM'; LogonType = 'ServiceAccount'; RunLevel = 'Highest'
                Priority = 7; TimeLimit = 'PT10M'; MultipleInstances = 'IgnoreNew'
                Triggers = @('MSFT_TaskDailyTrigger'); RepeatMinutes = 0; At = [string](Get-PosekioskProp $Item 'at' '04:00')
            }
        }
        'assert_autologon' {
            return [pscustomobject]@{
                Execute = (Expand-PosekioskText $Ctx '{system32}\reg.exe')
                Arguments = ('add "HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon" /v DefaultUserName /t REG_SZ /d {0} /f' -f (ConvertTo-PosekioskArgumentString @($Ctx.KioskUser)))
                WorkingDirectory = $null
                UserId = 'SYSTEM'; LogonType = 'ServiceAccount'; RunLevel = 'Highest'
                Priority = 7; TimeLimit = 'PT5M'; MultipleInstances = 'IgnoreNew'
                Triggers = @('MSFT_TaskBootTrigger'); RepeatMinutes = 0; At = $null
            }
        }
        default { throw "unknown task template '$($Item.template)'" }
    }
}

function Get-PosekioskTask {
    param([string]$TaskPath, [string]$TaskName)
    try { return Get-ScheduledTask -TaskPath $TaskPath -TaskName $TaskName -ErrorAction Stop } catch { return $null }
}

function Get-PosekioskTaskItemState {
    param($Ctx, $Item)
    $full = "$($Item.task_path)$($Item.task_name)"
    $spec = Get-PosekioskTaskSpec $Ctx $Item
    $st = New-PosekioskItemState -Target "task $full" -Desired ("{0} {1} as {2}" -f $spec.Execute, $spec.Arguments, $spec.UserId)
    $task = Get-PosekioskTask $Item.task_path $Item.task_name
    if ($null -eq $task) {
        $st.Current = '(task absent)'; $st.State = 'mismatch'
        if (-not $Ctx.Elevated) { $st.Note = 'not found; a non-elevated reader may not see SYSTEM tasks' }
        return $st
    }
    $diff = @()
    $act = @($task.Actions)[0]
    if ([string]$act.Execute -ine $spec.Execute) { $diff += "execute=$($act.Execute)" }
    if ([string]$act.Arguments -ne $spec.Arguments) { $diff += "arguments=$($act.Arguments)" }
    $uid = [string]$task.Principal.UserId
    if (-not ($uid -ieq $spec.UserId -or $uid -ieq ($spec.UserId -split '\\')[-1] -or ($spec.UserId -eq 'SYSTEM' -and $uid -match '(?i)^(NT AUTHORITY\\)?SYSTEM$|^S-1-5-18$'))) { $diff += "user=$uid" }
    if ([int]$task.Settings.Priority -ne [int]$spec.Priority) { $diff += "priority=$($task.Settings.Priority)" }
    if ([string]$task.Settings.ExecutionTimeLimit -ne $spec.TimeLimit) { $diff += "time_limit=$($task.Settings.ExecutionTimeLimit)" }
    if ([string]$task.Settings.MultipleInstances -ne $spec.MultipleInstances) { $diff += "instances=$($task.Settings.MultipleInstances)" }
    $classes = @($task.Triggers | ForEach-Object { $_.CimClass.CimClassName })
    foreach ($c in $spec.Triggers) { if ($classes -notcontains $c) { $diff += "missing trigger $c" } }
    foreach ($tr in @($task.Triggers)) {
        if ($tr.CimClass.CimClassName -eq 'MSFT_TaskTimeTrigger' -and $spec.RepeatMinutes -gt 0) {
            $rep = $tr.Repetition
            if ([string]$rep.Interval -ne ("PT{0}M" -f $spec.RepeatMinutes)) { $diff += "repetition=$($rep.Interval)" }
            if ([string]$rep.Duration) { $diff += "repetition duration=$($rep.Duration) (expected indefinite)" }
        }
    }
    $st.Current = "state=$($task.State)" + $(if ($diff.Count) { '; ' + ($diff -join '; ') } else { '' })
    $st.State = if ($diff.Count -eq 0) { 'match' } else { 'mismatch' }
    return $st
}

# ---- local user

function Test-PosekioskGroupMember {
    param([string]$GroupSid, [string]$UserSid)
    try {
        $members = @(Get-LocalGroupMember -SID $GroupSid -ErrorAction Stop)
        foreach ($m in $members) { if ($m.SID -and $m.SID.Value -eq $UserSid) { return $true } }
        return $false
    } catch { return $null }
}

function Get-PosekioskUserItemState {
    param($Ctx, $Item)
    $name = Expand-PosekioskText $Ctx ([string]$Item.name)
    $st = New-PosekioskItemState -Target "local user $name" -Desired 'exists, enabled, standard (Users, not Administrators)'
    $u = Get-PosekioskLocalUser $name
    if ($null -eq $u) { $st.Current = '(absent)'; $st.State = 'mismatch'; return $st }
    $isAdmin = Test-PosekioskGroupMember $script:SidAdministrators $u.SID.Value
    $isUser = Test-PosekioskGroupMember $script:SidUsers $u.SID.Value
    $st.Current = "exists, enabled=$($u.Enabled), administrators=$isAdmin, users=$isUser"
    if ($null -eq $isAdmin -or $null -eq $isUser) { $st.State = 'unknown'; $st.Note = 'group membership not readable'; return $st }
    $st.State = if ($u.Enabled -and -not $isAdmin -and $isUser) { 'match' } else { 'mismatch' }
    if ($isAdmin) { $st.Note = 'the kiosk account must NOT be an administrator' }
    return $st
}

# ---- directory ACL

function Resolve-PosekioskSid {
    param($Ctx, [string]$Identity)
    $id = Expand-PosekioskText $Ctx $Identity
    if ($id -match '^S-1-') { return $id }
    try { return (New-Object System.Security.Principal.NTAccount($id)).Translate([System.Security.Principal.SecurityIdentifier]).Value }
    catch { return $null }
}

function Get-PosekioskAclState {
    param($Ctx, $Item)
    $path = Expand-PosekioskText $Ctx ([string]$Item.path)
    $st = New-PosekioskItemState -Target "ACL $path" -Desired ([string]::Join(' ', @($Item.icacls | ForEach-Object { Expand-PosekioskText $Ctx $_ })))
    if (-not (Test-Path -LiteralPath $path)) {
        $st.Current = '(folder absent)'
        if ([bool](Get-PosekioskProp $Item 'create' $false)) { $st.State = 'mismatch' } else { $st.State = 'unknown'; $st.Note = 'folder does not exist yet (deploy_env.ps1 creates the install root)' }
        return $st
    }
    try {
        $acl = Get-Acl -LiteralPath $path
        $rules = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
    } catch { $st.State = 'unknown'; $st.Note = $_.Exception.Message; return $st }
    $problems = @()
    foreach ($pair in @(Get-PosekioskProp $Item 'expect_allow' @())) {
        $sid = Resolve-PosekioskSid $Ctx ([string]$pair[0])
        if (-not $sid) { $st.State = 'deferred'; $st.Note = "identity $($pair[0]) does not exist yet"; $st.Current = '?'; return $st }
        $need = [int64][System.Security.AccessControl.FileSystemRights]([string]$pair[1])
        $ok = $false
        foreach ($r in $rules) {
            if ($r.AccessControlType -eq 'Allow' -and $r.IdentityReference.Value -eq $sid -and ((([int64]$r.FileSystemRights) -band $need) -eq $need)) { $ok = $true }
        }
        if (-not $ok) { $problems += "no $($pair[1]) for $($pair[0])" }
    }
    $writeMask = [int64]0x2 -bor [int64]0x4 -bor [int64]0x40000000 -bor [int64]0x10000000
    foreach ($ident in @(Get-PosekioskProp $Item 'expect_no_write' @())) {
        $sid = Resolve-PosekioskSid $Ctx ([string]$ident)
        if (-not $sid) { continue }
        foreach ($r in $rules) {
            if ($r.AccessControlType -eq 'Allow' -and $r.IdentityReference.Value -eq $sid -and ((([int64]$r.FileSystemRights) -band $writeMask) -ne 0)) {
                $problems += "write right for $ident"; break
            }
        }
    }
    $st.Current = if ($problems.Count) { $problems -join '; ' } else { 'as expected' }
    $st.State = if ($problems.Count) { 'mismatch' } else { 'match' }
    return $st
}

# ---- file

function Get-PosekioskFileContent {
    param($Ctx, $Item)
    $lines = @($Item.content | ForEach-Object { Expand-PosekioskText $Ctx ([string]$_) })
    return (($lines -join "`r`n") + "`r`n")
}

function Get-PosekioskFileBytes {
    <# The files written here are .cmd launchers: cmd.exe reads them in the system OEM code page. Encode in that code
       page and REFUSE what it cannot represent (a Korean install root would otherwise silently become '?'). #>
    param($Ctx, $Item)
    $text = Get-PosekioskFileContent $Ctx $Item
    $cp = 437
    try { $v = Read-PosekioskRegValue 'HKLM' 'SYSTEM\CurrentControlSet\Control\Nls\CodePage' 'OEMCP'; if ($v.Exists -and [string]$v.Data -match '^\d+$') { $cp = [int]$v.Data } } catch { }
    $enc = [System.Text.Encoding]::GetEncoding($cp, [System.Text.EncoderFallback]::ExceptionFallback, [System.Text.DecoderFallback]::ExceptionFallback)
    try { $bytes = $enc.GetBytes($text) }
    catch { throw "file $($Item.path): the content cannot be written in the OEM code page $cp that cmd.exe uses (use an ASCII install root): $($_.Exception.Message)" }
    return , $bytes
}

function Test-PosekioskBytesEqual {
    param([byte[]]$A, [byte[]]$B)
    if ($A.Length -ne $B.Length) { return $false }
    for ($i = 0; $i -lt $A.Length; $i++) { if ($A[$i] -ne $B[$i]) { return $false } }
    return $true
}

function Get-PosekioskFileItemState {
    param($Ctx, $Item)
    $path = Expand-PosekioskText $Ctx ([string]$Item.path)
    $want = Get-PosekioskFileBytes $Ctx $Item
    $st = New-PosekioskItemState -Target "file $path" -Desired ("{0} bytes" -f $want.Length)
    if (-not (Test-Path -LiteralPath $path)) { $st.Current = '(absent)'; $st.State = 'mismatch'; return $st }
    $have = [System.IO.File]::ReadAllBytes($path)
    $st.Current = "{0} bytes" -f $have.Length
    $st.State = if (Test-PosekioskBytesEqual $have $want) { 'match' } else { 'mismatch' }
    return $st
}

# ---- capability

function Get-PosekioskCapabilityItemState {
    param($Ctx, $Item)
    $st = New-PosekioskItemState -Target "capability $($Item.name)" -Desired 'Installed'
    try { $c = Get-WindowsCapability -Online -Name $Item.name -ErrorAction Stop }
    catch { $st.State = 'unknown'; $st.Note = "Get-WindowsCapability needs elevation ($($_.Exception.Message.Split([char]10)[0].Trim()))"; return $st }
    if ($null -eq $c) { $st.State = 'unknown'; $st.Note = 'capability not known to this Windows image'; return $st }
    $st.Current = [string]$c.State
    $st.State = if ([string]$c.State -eq 'Installed') { 'match' } else { 'mismatch' }
    return $st
}

function Get-PosekioskItemStates {
    param($Ctx, $Action)
    $out = @()
    foreach ($it in @($Action.items)) {
        try {
            $out += switch ([string]$Action.kind) {
                'registry' { Get-PosekioskRegItemState $Ctx $it }
                'manual' { Get-PosekioskManualItemState $Ctx $it }
                'powercfg' { Get-PosekioskPowerItemState $Ctx $it }
                'hibernate' { Get-PosekioskHibernateItemState $Ctx $it }
                'mppreference' { Get-PosekioskMpItemState $Ctx $it }
                'scheduled_task' { Get-PosekioskTaskItemState $Ctx $it }
                'local_user' { Get-PosekioskUserItemState $Ctx $it }
                'directory_acl' { Get-PosekioskAclState $Ctx $it }
                'file' { Get-PosekioskFileItemState $Ctx $it }
                'capability' { Get-PosekioskCapabilityItemState $Ctx $it }
            }
        } catch {
            $out += New-PosekioskItemState -Target "$($Action.id) item" -State 'unknown' -Note $_.Exception.Message
        }
    }
    return $out
}

function Get-PosekioskActionStatus {
    <# applied | not applied | differs | deferred | unknown | manual step pending | not present #>
    param($Ctx, $Action, $States)
    $relevant = @($States | Where-Object { $_.State -ne 'not_present' })
    if ($relevant.Count -eq 0) { return 'not present' }
    $open = @($Ctx.Journal.entries | Where-Object { $_.action -eq $Action.id -and @('pending', 'applied', 'failed', 'snapshot') -contains $_.state })
    $match = @($relevant | Where-Object { $_.State -eq 'match' }).Count
    if ($match -eq $relevant.Count) { return 'applied' }
    if (@($relevant | Where-Object { $_.State -eq 'deferred' }).Count) { return 'deferred' }
    if (@($relevant | Where-Object { $_.State -eq 'unknown' }).Count) { return 'unknown' }
    if ($Action.kind -eq 'manual' -and @($open | Where-Object { $_.state -eq 'snapshot' }).Count) { return 'manual step pending' }
    if ($match -eq 0 -and $open.Count -eq 0) { return 'not applied' }
    return 'differs'
}

# ------------------------------------------------------------------------------------------------ apply

function New-PosekioskResult {
    param([string]$Outcome, [string]$Message)
    return [pscustomobject]@{ Outcome = $Outcome; Message = $Message }
}

function Invoke-PosekioskRegApply {
    param($Ctx, $Action, $Item)
    $t = Resolve-PosekioskRegTarget $Ctx $Item
    if (-not $t.Available) { return New-PosekioskResult 'deferred' "$($t.Display): $($t.Reason)" }
    $kind = $script:RegKindMap[[string]$Item.type]
    $desired = Expand-PosekioskText $Ctx $Item.value
    $cur = Read-PosekioskRegValue $t.BaseHive $t.FullPath $t.Name
    if ($cur.Exists -and $cur.Kind -eq $kind -and (Test-PosekioskRegDataEqual $kind $cur.Data $desired)) { return New-PosekioskResult 'unchanged' $t.Display }
    $missing = @(Get-PosekioskMissingKeys $t.BaseHive $t.FullPath | ForEach-Object { if ($t.Prefix -and $_.StartsWith($t.Prefix)) { $_.Substring($t.Prefix.Length) } elseif (-not $t.Prefix) { $_ } })
    $target = [pscustomobject]@{ hive = $t.Hive; sid = $t.Sid; path = $t.Path; name = $t.Name; created_keys = @($missing) }
    $before = [pscustomobject]@{ exists = $cur.Exists; key_existed = $cur.KeyExists; kind = $cur.Kind; data = $cur.Data }
    $after = [pscustomobject]@{ exists = $true; kind = $kind; data = (ConvertTo-PosekioskJsonData $kind (ConvertFrom-PosekioskJsonData $kind $desired)) }
    $entry = Add-PosekioskJournalEntry $Ctx $Action 'registry' $target $before $after
    try {
        Write-PosekioskRegValue $t.BaseHive $t.FullPath $t.Name $kind $desired
        Set-PosekioskJournalState $Ctx $entry 'applied'
    } catch { Set-PosekioskJournalState $Ctx $entry 'failed' $_.Exception.Message; throw }
    return New-PosekioskResult 'applied' ("{0}: {1} -> {2}" -f $t.Display, (Format-PosekioskRegCurrent $cur), (Format-PosekioskRegData $kind $desired))
}

function Backup-PosekioskPowerScheme {
    param($Ctx)
    if ($Ctx.PowerBackup) { return }
    $scheme = Get-PosekioskActiveScheme
    $dir = Split-Path -Parent $Ctx.JournalPath
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $file = Join-Path $dir ("power_scheme_{0}.pow" -f $Ctx.RunId)
    $e = Invoke-PosekioskProcess (Get-PosekioskSystemTool 'powercfg.exe') (ConvertTo-PosekioskArgumentString @('/export', $file, $scheme))
    if ($e.ExitCode -ne 0) { throw "powercfg /export failed: $($e.StdOut)$($e.StdErr)" }
    $Ctx.PowerBackup = $file
    $Ctx.Messages.Add("power scheme $scheme exported to $file (extra backup; the journal is what undo uses)")
}

function Invoke-PosekioskPowercfg {
    param([string]$Arguments)
    $r = Invoke-PosekioskProcess (Get-PosekioskSystemTool 'powercfg.exe') $Arguments
    if ($r.ExitCode -ne 0) { throw "powercfg $Arguments failed: $(($r.StdOut + $r.StdErr).Trim())" }
}

function Invoke-PosekioskPowerApply {
    param($Ctx, $Action, $Item)
    $cur = Read-PosekioskPowerSetting $Item.subgroup $Item.setting
    $label = "powercfg AC $($Item.subgroup) $($Item.setting)"
    if (-not $cur.Exists) {
        if ([bool](Get-PosekioskProp $Item 'optional' $false)) { return New-PosekioskResult 'skipped' "$label not present on this PC" }
        throw "$label cannot be read: $($cur.Error)"
    }
    if ([int64]$cur.Ac -eq [int64]$Item.value) { return New-PosekioskResult 'unchanged' $label }
    Backup-PosekioskPowerScheme $Ctx
    # The scheme GUID is journaled: undo must restore THIS scheme even if another one is active by then.
    $scheme = Get-PosekioskActiveScheme
    $target = [pscustomobject]@{ scheme = $scheme; subgroup = [string]$Item.subgroup; setting = [string]$Item.setting }
    $entry = Add-PosekioskJournalEntry $Ctx $Action 'powercfg' $target ([pscustomobject]@{ ac = $cur.Ac }) ([pscustomobject]@{ ac = [int64]$Item.value })
    try {
        Invoke-PosekioskPowercfg ("/setacvalueindex {0} {1} {2} {3}" -f $scheme, $Item.subgroup, $Item.setting, [int64]$Item.value)
        Invoke-PosekioskPowercfg '/setactive SCHEME_CURRENT'
        Set-PosekioskJournalState $Ctx $entry 'applied'
    } catch { Set-PosekioskJournalState $Ctx $entry 'failed' $_.Exception.Message; throw }
    return New-PosekioskResult 'applied' "$label`: $($cur.Ac) -> $($Item.value)"
}

function Invoke-PosekioskHibernateApply {
    param($Ctx, $Action, $Item)
    $want = [bool]$Item.enabled
    $cur = Read-PosekioskHibernate
    if ($null -ne $cur -and $cur -eq $want) { return New-PosekioskResult 'unchanged' 'hibernation' }
    $entry = Add-PosekioskJournalEntry $Ctx $Action 'hibernate' ([pscustomobject]@{ setting = 'hibernate' }) ([pscustomobject]@{ enabled = $cur }) ([pscustomobject]@{ enabled = $want })
    try {
        Invoke-PosekioskPowercfg ("/hibernate {0}" -f $(if ($want) { 'on' } else { 'off' }))
        Set-PosekioskJournalState $Ctx $entry 'applied'
    } catch { Set-PosekioskJournalState $Ctx $entry 'failed' $_.Exception.Message; throw }
    return New-PosekioskResult 'applied' ("hibernation {0} -> {1}" -f $cur, $want)
}

function Invoke-PosekioskMpApply {
    param($Ctx, $Action, $Item)
    $name = [string]$Item.name
    if ($name -match $script:ProtectedMpPattern) { throw "refused: Defender setting $name is protected" }
    $mp = Get-PosekioskMpPreference $Ctx
    if ($mp -is [string]) { throw "Get-MpPreference failed: $mp" }
    $prev = Format-PosekioskMpValue ($mp.PSObject.Properties[$name].Value)
    $want = Format-PosekioskMpValue $Item.value
    if ($prev -ieq $want) { return New-PosekioskResult 'unchanged' "Defender $name" }
    $entry = Add-PosekioskJournalEntry $Ctx $Action 'mppreference' ([pscustomobject]@{ name = $name }) ([pscustomobject]@{ value = $prev }) ([pscustomobject]@{ value = $want })
    try {
        $splat = @{ $name = (ConvertTo-PosekioskMpArgument $name $Item.value) }
        Set-MpPreference @splat -ErrorAction Stop
        Set-PosekioskJournalState $Ctx $entry 'applied'
    } catch { Set-PosekioskJournalState $Ctx $entry 'failed' $_.Exception.Message; throw }
    $Ctx.MpCache = $null
    return New-PosekioskResult 'applied' "Defender $name`: $prev -> $want"
}

function Test-PosekioskTaskFolderExists {
    param([string]$TaskPath)
    try {
        $svc = New-Object -ComObject 'Schedule.Service'
        $svc.Connect()
        $null = $svc.GetFolder($TaskPath.TrimEnd('\'))
        return $true
    } catch { return $false }
}

function Invoke-PosekioskTaskApply {
    param($Ctx, $Action, $Item)
    $spec = Get-PosekioskTaskSpec $Ctx $Item
    $state = Get-PosekioskTaskItemState $Ctx $Item
    if ($state.State -eq 'match') { return New-PosekioskResult 'unchanged' $state.Target }
    $existing = Get-PosekioskTask $Item.task_path $Item.task_name
    $xml = $null
    if ($existing) { $xml = [string](Export-ScheduledTask -TaskPath $Item.task_path -TaskName $Item.task_name) }
    $target = [pscustomobject]@{ task_path = [string]$Item.task_path; task_name = [string]$Item.task_name; folder_existed = (Test-PosekioskTaskFolderExists $Item.task_path) }
    $entry = Add-PosekioskJournalEntry $Ctx $Action 'scheduled_task' $target ([pscustomobject]@{ exists = [bool]$existing; xml = $xml }) ([pscustomobject]@{ template = [string]$Item.template })
    try {
        if ($spec.WorkingDirectory) { $act = New-ScheduledTaskAction -Execute $spec.Execute -Argument $spec.Arguments -WorkingDirectory $spec.WorkingDirectory }
        else { $act = New-ScheduledTaskAction -Execute $spec.Execute -Argument $spec.Arguments }
        switch ([string]$Item.template) {
            'kiosk_supervisor' {
                $triggers = @(
                    (New-ScheduledTaskTrigger -AtLogOn -User $spec.UserId),
                    (New-ScheduledTaskTrigger -Once -At (Get-Date).Date -RepetitionInterval (New-TimeSpan -Minutes $spec.RepeatMinutes))
                )
                $principal = New-ScheduledTaskPrincipal -UserId $spec.UserId -LogonType Interactive -RunLevel Limited
                $settings = New-ScheduledTaskSettingsSet -Priority 4 -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
            }
            'nightly_restart' {
                $triggers = @(New-ScheduledTaskTrigger -Daily -At $spec.At)
                $principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
                $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
            }
            'assert_autologon' {
                $triggers = @(New-ScheduledTaskTrigger -AtStartup)
                $principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
                $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
            }
        }
        $null = Register-ScheduledTask -TaskPath $Item.task_path -TaskName $Item.task_name -Action $act -Trigger $triggers -Principal $principal -Settings $settings -Force -ErrorAction Stop
        Set-PosekioskJournalState $Ctx $entry 'applied'
    } catch { Set-PosekioskJournalState $Ctx $entry 'failed' $_.Exception.Message; throw }
    $check = Get-PosekioskTaskItemState $Ctx $Item
    $note = if ($check.State -eq 'match') { 'verified after registration' } else { "registered, but read-back differs: $($check.Current)" }
    return New-PosekioskResult 'applied' "$($state.Target) ($note)"
}

function Read-PosekioskKioskPassword {
    param($Ctx)
    if ($Ctx.KioskPassword) { return $Ctx.KioskPassword }
    if (-not [Environment]::UserInteractive) { throw 'the kiosk password must be typed; pass -KioskPassword (SecureString) in non-interactive runs' }
    for ($i = 0; $i -lt 3; $i++) {
        $a = Read-Host -AsSecureString "Password for the new '$($Ctx.KioskUser)' account (not the administrator's)"
        $b = Read-Host -AsSecureString 'Type it again'
        $pa = [Runtime.InteropServices.Marshal]::PtrToStringBSTR([Runtime.InteropServices.Marshal]::SecureStringToBSTR($a))
        $pb = [Runtime.InteropServices.Marshal]::PtrToStringBSTR([Runtime.InteropServices.Marshal]::SecureStringToBSTR($b))
        $same = ($pa -ceq $pb); $len = $pa.Length
        $pa = $null; $pb = $null
        if ($same -and $len -ge 12) { $Ctx.KioskPassword = $a; return $a }
        Write-Host 'The two entries differ or are shorter than 12 characters. Try again.'
    }
    throw 'no valid kiosk password entered'
}

function Invoke-PosekioskUserApply {
    param($Ctx, $Action, $Item)
    $name = Expand-PosekioskText $Ctx ([string]$Item.name)
    $u = Get-PosekioskLocalUser $name
    if ($u) {
        $s = Get-PosekioskUserItemState $Ctx $Item
        if ($s.State -eq 'match') { return New-PosekioskResult 'unchanged' "local user $name" }
        throw "refused: account '$name' already exists with different properties ($($s.Current)); fix it by hand - this script never modifies an existing account"
    }
    $pw = Read-PosekioskKioskPassword $Ctx
    $entry = Add-PosekioskJournalEntry $Ctx $Action 'local_user' ([pscustomobject]@{ name = $name }) ([pscustomobject]@{ exists = $false }) ([pscustomobject]@{ exists = $true })
    try {
        $null = New-LocalUser -Name $name -Password $pw -FullName ([string](Get-PosekioskProp $Item 'full_name' $name)) -Description ([string](Get-PosekioskProp $Item 'description' '')) -PasswordNeverExpires -UserMayNotChangePassword -AccountNeverExpires -ErrorAction Stop
        try { Add-LocalGroupMember -SID $script:SidUsers -Member $name -ErrorAction Stop } catch { if ($_.Exception.Message -notmatch '(?i)already') { throw } }
        $sid = (Get-LocalUser -Name $name).SID.Value
        Set-PosekioskProp $entry.target 'sid' $sid
        Set-PosekioskJournalState $Ctx $entry 'applied'
    } catch { Set-PosekioskJournalState $Ctx $entry 'failed' $_.Exception.Message; throw }
    $Ctx.Hive = $null
    return New-PosekioskResult 'applied' "created standard user $name. Sign in once as $name and sign out, then re-run to complete kiosk-hive actions."
}

function Invoke-PosekioskAclApply {
    param($Ctx, $Action, $Item)
    $path = Expand-PosekioskText $Ctx ([string]$Item.path)
    $state = Get-PosekioskAclState $Ctx $Item
    if ($state.State -eq 'match') { return New-PosekioskResult 'unchanged' $state.Target }
    if ($state.State -eq 'deferred') { return New-PosekioskResult 'deferred' "$($state.Target): $($state.Note)" }
    $exists = Test-Path -LiteralPath $path
    if (-not $exists -and -not [bool](Get-PosekioskProp $Item 'create' $false)) { return New-PosekioskResult 'deferred' "$path does not exist yet (run deploy_env.ps1 first)" }
    $sddl = if ($exists) { (Get-Acl -LiteralPath $path).GetSecurityDescriptorSddlForm('Access') } else { $null }
    $entry = Add-PosekioskJournalEntry $Ctx $Action 'directory_acl' ([pscustomobject]@{ path = $path }) ([pscustomobject]@{ exists = $exists; sddl = $sddl }) ([pscustomobject]@{ icacls = @($Item.icacls) })
    try {
        if (-not $exists) { New-Item -ItemType Directory -Path $path -Force | Out-Null }
        $argList = @($path) + @($Item.icacls | ForEach-Object { Expand-PosekioskText $Ctx ([string]$_) })
        $r = Invoke-PosekioskProcess (Get-PosekioskSystemTool 'icacls.exe') (ConvertTo-PosekioskArgumentString $argList)
        if ($r.ExitCode -ne 0) { throw "icacls failed: $(($r.StdOut + $r.StdErr).Trim())" }
        Set-PosekioskProp $entry.after 'sddl' ((Get-Acl -LiteralPath $path).GetSecurityDescriptorSddlForm('Access'))
        Set-PosekioskJournalState $Ctx $entry 'applied'
    } catch { Set-PosekioskJournalState $Ctx $entry 'failed' $_.Exception.Message; throw }
    return New-PosekioskResult 'applied' "ACL $path"
}

function Invoke-PosekioskFileApply {
    param($Ctx, $Action, $Item)
    $path = Expand-PosekioskText $Ctx ([string]$Item.path)
    $want = Get-PosekioskFileBytes $Ctx $Item
    $exists = Test-Path -LiteralPath $path
    $prev = $null
    if ($exists) {
        $prevBytes = [System.IO.File]::ReadAllBytes($path)
        if (Test-PosekioskBytesEqual $prevBytes $want) { return New-PosekioskResult 'unchanged' "file $path" }
        $prev = [Convert]::ToBase64String($prevBytes)
    }
    # content_b64 = the exact previous bytes (undo writes them back unchanged, whatever their encoding)
    $entry = Add-PosekioskJournalEntry $Ctx $Action 'file' ([pscustomobject]@{ path = $path }) ([pscustomobject]@{ exists = $exists; content_b64 = $prev }) ([pscustomobject]@{ exists = $true })
    try {
        [System.IO.File]::WriteAllBytes($path, $want)
        Set-PosekioskJournalState $Ctx $entry 'applied'
    } catch { Set-PosekioskJournalState $Ctx $entry 'failed' $_.Exception.Message; throw }
    return New-PosekioskResult 'applied' "file $path"
}

function Invoke-PosekioskCapabilityApply {
    param($Ctx, $Action, $Item)
    $c = Get-WindowsCapability -Online -Name $Item.name -ErrorAction Stop
    if ($null -eq $c) { throw "capability $($Item.name) is not known to this Windows image" }
    if ([string]$c.State -eq 'Installed') { return New-PosekioskResult 'unchanged' "capability $($Item.name)" }
    $entry = Add-PosekioskJournalEntry $Ctx $Action 'capability' ([pscustomobject]@{ name = [string]$Item.name }) ([pscustomobject]@{ state = [string]$c.State }) ([pscustomobject]@{ state = 'Installed' })
    try {
        $null = Add-WindowsCapability -Online -Name $Item.name -ErrorAction Stop
        Set-PosekioskJournalState $Ctx $entry 'applied'
    } catch { Set-PosekioskJournalState $Ctx $entry 'failed' $_.Exception.Message; throw }
    return New-PosekioskResult 'applied' "capability $($Item.name) installed"
}

function Invoke-PosekioskManualApply {
    <# Snapshot the values the operator's manual step will change (so undo can restore them), print the steps. #>
    param($Ctx, $Action)
    $states = @(Get-PosekioskItemStates $Ctx $Action)
    if (@($states | Where-Object { $_.State -ne 'match' }).Count -eq 0) { return @(New-PosekioskResult 'unchanged' "$($Action.id) verified") }
    $results = @()
    $open = @($Ctx.Journal.entries | Where-Object { $_.action -eq $Action.id -and $_.state -eq 'snapshot' })
    if ($open.Count -eq 0) {
        $snap = @(Get-PosekioskProp $Action 'snapshot' @())
        if ($snap.Count -eq 0) {
            # Nothing to snapshot (the step changes something these scripts never write, e.g. Smart App Control):
            # a marker entry so that kiosk_undo.ps1 prints the manual undo steps. Restoring it writes nothing.
            $null = Add-PosekioskJournalEntry $Ctx $Action 'manual' ([pscustomobject]@{ action = [string]$Action.id }) $null $null 'snapshot'
            $results += New-PosekioskResult 'snapshot' 'journaled a marker (undo prints the manual undo steps; nothing is written back)'
        }
        foreach ($s in $snap) {
            $t = Resolve-PosekioskRegTarget $Ctx $s
            $cur = Read-PosekioskRegValue $t.BaseHive $t.FullPath $t.Name
            $target = [pscustomobject]@{ hive = $t.Hive; sid = $t.Sid; path = $t.Path; name = $t.Name; created_keys = @() }
            $before = [pscustomobject]@{ exists = $cur.Exists; key_existed = $cur.KeyExists; kind = $cur.Kind; data = $cur.Data }
            $null = Add-PosekioskJournalEntry $Ctx $Action 'registry' $target $before $null 'snapshot'
            $results += New-PosekioskResult 'snapshot' ("journaled {0} = {1}" -f $t.Display, (Format-PosekioskRegCurrent $cur))
        }
    }
    $results += New-PosekioskResult 'manual' 'MANUAL STEP REQUIRED - see the steps printed below'
    return $results
}

function Invoke-PosekioskAction {
    <# Apply one action (the caller has already checked -Apply, elevation, pre-flight and the confirmation). #>
    param($Ctx, $Action)
    $results = @()
    switch ([string]$Action.kind) {
        'manual' { return @(Invoke-PosekioskManualApply $Ctx $Action) }
        default {
            foreach ($it in @($Action.items)) {
                $results += switch ([string]$Action.kind) {
                    'registry' { Invoke-PosekioskRegApply $Ctx $Action $it }
                    'powercfg' { Invoke-PosekioskPowerApply $Ctx $Action $it }
                    'hibernate' { Invoke-PosekioskHibernateApply $Ctx $Action $it }
                    'mppreference' { Invoke-PosekioskMpApply $Ctx $Action $it }
                    'scheduled_task' { Invoke-PosekioskTaskApply $Ctx $Action $it }
                    'local_user' { Invoke-PosekioskUserApply $Ctx $Action $it }
                    'directory_acl' { Invoke-PosekioskAclApply $Ctx $Action $it }
                    'file' { Invoke-PosekioskFileApply $Ctx $Action $it }
                    'capability' { Invoke-PosekioskCapabilityApply $Ctx $Action $it }
                }
            }
        }
    }
    return $results
}

function Get-PosekioskManualSteps {
    param($Ctx, $Action, [string]$Field = 'steps')
    $steps = Get-PosekioskProp $Action $Field $null
    $lines = @()
    foreach ($lang in @('ko', 'en')) {
        if ($Ctx.Lang -ne 'both' -and $Ctx.Lang -ne $lang) { continue }
        foreach ($l in @(Get-PosekioskProp $steps $lang @())) { $lines += (Expand-PosekioskText $Ctx ([string]$l)) }
    }
    return $lines
}

# ------------------------------------------------------------------------------------------------ undo

function Test-PosekioskEntryNeedsElevation {
    param($Entry)
    if ($Entry.kind -eq 'registry' -and $Entry.target.hive -eq 'HKCU') { return $false }
    if ($Entry.kind -eq 'file' -or $Entry.kind -eq 'manual') { return $false }
    return $true
}

function Format-PosekioskEntry {
    param($Entry)
    $t = $Entry.target; $b = $Entry.before
    switch ([string]$Entry.kind) {
        'registry' {
            $where = "$($t.hive)\$($t.path)\$($t.name)"
            if ($b.exists) { return "$where <- $($b.kind) $(Format-PosekioskRegData $b.kind $b.data)" }
            return "$where <- (delete: it did not exist)" + $(if (@($t.created_keys).Count) { "; remove empty keys $(@($t.created_keys) -join ', ')" } else { '' })
        }
        'powercfg' { return "powercfg AC $($t.subgroup) $($t.setting) <- $($b.ac)" }
        'hibernate' { return "hibernation <- $(if ($null -eq $b.enabled) { 'unknown (left as is)' } elseif ($b.enabled) { 'on' } else { 'off' })" }
        'mppreference' { return "Defender $($t.name) <- $($b.value)" }
        'scheduled_task' { return "task $($t.task_path)$($t.task_name) <- $(if ($b.exists) { 'previous definition (journaled XML)' } else { 'unregister (did not exist)' })" }
        'local_user' { return "local user $($t.name) <- remove (did not exist)" }
        'directory_acl' { return "ACL $($t.path) <- journaled SDDL" + $(if (-not $b.exists) { '; remove folder if empty' } else { '' }) }
        'file' { return "file $($t.path) <- $(if ($b.exists) { 'previous content' } else { 'delete (did not exist)' })" }
        'capability' { return "capability $($t.name) <- $(if ($b.state -ne 'Installed') { 'remove' } else { 'keep' })" }
        'manual' { return "manual step $($t.action) <- operator undo steps (printed; nothing is written)" }
        default { return "$($Entry.kind) (unknown kind)" }
    }
}

function Restore-PosekioskEntry {
    <# Restore the 'before' state of one journal entry. Returns a message; throws on failure. #>
    param($Ctx, $Entry)
    $t = $Entry.target; $b = $Entry.before
    switch ([string]$Entry.kind) {
        'registry' {
            $baseHive = [string]$t.hive; $prefix = ''
            if ($t.hive -eq 'KIOSK') {
                $h = Get-PosekioskKioskHive $Ctx
                if (-not $h.Available -and $null -eq (Get-PosekioskLocalUser $Ctx.KioskUser)) {
                    # The account (and with it the meaning of its hive) is gone: nothing left to restore.
                    return ((Format-PosekioskEntry $Entry) + " - skipped: the kiosk account no longer exists")
                }
                if (-not $h.Available) { throw "kiosk hive not reachable: $($h.Reason)" }
                if ($t.sid -and $h.Sid -ne $t.sid) { throw "the kiosk account was re-created (SID $($h.Sid), journal has $($t.sid)); the old profile is gone" }
                $baseHive = 'HKU'; $prefix = $h.Name + '\'
            }
            if ($b.exists) { Write-PosekioskRegValue $baseHive ($prefix + $t.path) $t.name $b.kind $b.data }
            else { Remove-PosekioskRegValue $baseHive ($prefix + $t.path) $t.name }
            $keys = @(Get-PosekioskProp $t 'created_keys' @())
            [array]::Reverse($keys)
            foreach ($k in $keys) { $null = Remove-PosekioskRegKeyIfEmpty $baseHive ($prefix + $k) }
        }
        'powercfg' {
            $scheme = [string](Get-PosekioskProp $t 'scheme' 'SCHEME_CURRENT')
            Invoke-PosekioskPowercfg ("/setacvalueindex {0} {1} {2} {3}" -f $scheme, $t.subgroup, $t.setting, [int64]$b.ac)
            Invoke-PosekioskPowercfg '/setactive SCHEME_CURRENT'
        }
        'hibernate' {
            if ($null -ne $b.enabled) { Invoke-PosekioskPowercfg ("/hibernate {0}" -f $(if ([bool]$b.enabled) { 'on' } else { 'off' })) }
        }
        'mppreference' {
            if ($t.name -match $script:ProtectedMpPattern) { throw "refused: Defender setting $($t.name) is protected" }
            if ([string]$b.value -eq '(null)') { return "Defender $($t.name): no previous value was reported; left as is" }
            $splat = @{ ([string]$t.name) = (ConvertTo-PosekioskMpArgument ([string]$t.name) $b.value) }
            Set-MpPreference @splat -ErrorAction Stop
        }
        'scheduled_task' {
            if ($b.exists -and $b.xml) {
                $null = Register-ScheduledTask -Xml ([string]$b.xml) -TaskPath $t.task_path -TaskName $t.task_name -Force -ErrorAction Stop
            } else {
                if (Get-PosekioskTask $t.task_path $t.task_name) { Unregister-ScheduledTask -TaskPath $t.task_path -TaskName $t.task_name -Confirm:$false -ErrorAction Stop }
                if (-not [bool](Get-PosekioskProp $t 'folder_existed' $true)) {
                    try {
                        $svc = New-Object -ComObject 'Schedule.Service'; $svc.Connect()
                        $folder = $svc.GetFolder($t.task_path.TrimEnd('\'))
                        if ($folder.GetTasks(1).Count -eq 0 -and $folder.GetFolders(0).Count -eq 0) { $svc.GetFolder('\').DeleteFolder($t.task_path.Trim('\'), 0) }
                    } catch { }
                }
            }
        }
        'local_user' {
            $u = Get-PosekioskLocalUser $t.name
            if ($u) {
                # Never remove an account this script did not create, an administrator, or the account running undo.
                $sid = [string](Get-PosekioskProp $t 'sid' '')
                if ($sid -and $u.SID.Value -ne $sid) { throw "refused: '$($t.name)' now has SID $($u.SID.Value), the journal created $sid; remove it by hand if wanted" }
                if ($u.SID.Value -eq [Security.Principal.WindowsIdentity]::GetCurrent().User.Value) { throw "refused: '$($t.name)' is the account running this undo" }
                if ($false -ne (Test-PosekioskGroupMember $script:SidAdministrators $u.SID.Value)) { throw "refused: '$($t.name)' is (or may be) an administrator now; check that another administrator exists, then remove it by hand" }
            }
            Dismount-PosekioskKioskHive $Ctx
            if ($u) { Remove-LocalUser -SID $u.SID -ErrorAction Stop }
            return "removed account $($t.name). Its profile folder (C:\Users\$($t.name)) is kept: delete it in System Properties > Advanced > User Profiles if wanted."
        }
        'directory_acl' {
            if (Test-Path -LiteralPath $t.path) {
                if ($b.exists -and $b.sddl) {
                    $acl = Get-Acl -LiteralPath $t.path
                    $acl.SetSecurityDescriptorSddlForm([string]$b.sddl, 'Access')
                    Set-Acl -LiteralPath $t.path -AclObject $acl -ErrorAction Stop
                } elseif (-not $b.exists) {
                    if (@(Get-ChildItem -LiteralPath $t.path -Force).Count -eq 0) { Remove-Item -LiteralPath $t.path -Force }
                    else { return "folder $($t.path) was created by apply but now holds data; it is kept" }
                }
            }
        }
        'file' {
            if ($b.exists) {
                $b64 = Get-PosekioskProp $b 'content_b64' $null
                if ($null -ne $b64) { [System.IO.File]::WriteAllBytes([string]$t.path, [Convert]::FromBase64String([string]$b64)) }
                else { [System.IO.File]::WriteAllText([string]$t.path, [string](Get-PosekioskProp $b 'content' ''), [System.Text.Encoding]::ASCII) }   # journals of version 1.0.0
            }
            elseif (Test-Path -LiteralPath $t.path) { Remove-Item -LiteralPath $t.path -Force }
        }
        'capability' {
            if ([string]$b.state -ne 'Installed') { $null = Remove-WindowsCapability -Online -Name $t.name -ErrorAction Stop }
        }
        'manual' { }
        default { throw "unknown journal kind $($Entry.kind)" }
    }
    return (Format-PosekioskEntry $Entry)
}

# ------------------------------------------------------------------------------------------------ signatures

function Get-PosekioskSignature {
    param([string]$Path)
    try { $s = Get-AuthenticodeSignature -LiteralPath $Path -ErrorAction Stop }
    catch { return [pscustomobject]@{ Path = $Path; Status = 'Error'; Signer = ''; Subject = ''; Issuer = ''; Message = $_.Exception.Message } }
    $subject = ''; $issuer = ''; $cn = ''
    if ($s.SignerCertificate) {
        $subject = $s.SignerCertificate.Subject; $issuer = $s.SignerCertificate.Issuer
        if ($subject -match 'CN="?([^,"]+)') { $cn = $Matches[1] }
    }
    return [pscustomobject]@{ Path = $Path; Status = $s.Status.ToString(); Signer = $cn; Subject = $subject; Issuer = $issuer; Message = $s.StatusMessage }
}

function Test-PosekioskPsfSigned {
    param([string]$Path, [string]$Pattern = 'Python Software Foundation')
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $s = Get-PosekioskSignature $Path
    return ($s.Status -eq 'Valid' -and $s.Subject -match $Pattern)
}

function Get-PosekioskVenvInfo {
    <# Interpreter facts of a venv: launcher and base paths, version, signatures. #>
    param([string]$VenvDir, [string]$SignerPattern = 'Python Software Foundation')
    $info = [ordered]@{ venv = $VenvDir; exists = $false; python = $null; pythonw = $null; home = $null; version = $null;
        launcher_signed = $false; base_signed = $false; base_dll_signed = $false; home_in_user_profile = $false; problems = @() }
    $py = Join-Path $VenvDir 'Scripts\python.exe'; $pyw = Join-Path $VenvDir 'Scripts\pythonw.exe'
    $cfg = Join-Path $VenvDir 'pyvenv.cfg'
    if (-not (Test-Path -LiteralPath $py)) { $info.problems += "no interpreter at $py"; return [pscustomobject]$info }
    $info.exists = $true; $info.python = $py; $info.pythonw = $pyw
    if (Test-Path -LiteralPath $cfg) {
        foreach ($line in [System.IO.File]::ReadAllLines($cfg)) {
            if ($line -match '^\s*home\s*=\s*(.+?)\s*$') { $info.home = $Matches[1] }
            if ($line -match '^\s*version(_info)?\s*=\s*(.+?)\s*$') { $info.version = $Matches[2] }
        }
    } else { $info.problems += 'pyvenv.cfg missing' }
    $info.launcher_signed = (Test-PosekioskPsfSigned $py $SignerPattern) -and (Test-PosekioskPsfSigned $pyw $SignerPattern)
    if (-not $info.launcher_signed) { $info.problems += 'venv launcher python.exe/pythonw.exe not Authenticode-signed by the Python Software Foundation' }
    if ($info.home) {
        $info.base_signed = Test-PosekioskPsfSigned (Join-Path $info.home 'python.exe') $SignerPattern
        $dll = @(Get-ChildItem -LiteralPath $info.home -Filter 'python3*.dll' -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^python3\d+\.dll$' })
        $info.base_dll_signed = ($dll.Count -gt 0) -and (Test-PosekioskPsfSigned $dll[0].FullName $SignerPattern)
        if (-not $info.base_signed) { $info.problems += "base interpreter $($info.home)\python.exe not PSF-signed" }
        if (-not $info.base_dll_signed) { $info.problems += "base python3xx.dll in $($info.home) not PSF-signed" }
        $users = [Environment]::ExpandEnvironmentVariables('%SystemDrive%\Users\')
        if ($info.home.StartsWith($users, [StringComparison]::OrdinalIgnoreCase)) { $info.home_in_user_profile = $true }
    }
    return [pscustomobject]$info
}

# ------------------------------------------------------------------------------------------------ system facts (read-only)

function Get-PosekioskOsInfo {
    $os = Get-CimInstance Win32_OperatingSystem
    $cv = 'SOFTWARE\Microsoft\Windows NT\CurrentVersion'
    $ubr = (Read-PosekioskRegValue 'HKLM' $cv 'UBR').Data
    $dv = (Read-PosekioskRegValue 'HKLM' $cv 'DisplayVersion').Data
    return [pscustomobject]@{ Caption = $os.Caption; Build = [int]$os.BuildNumber; Ubr = $ubr; DisplayVersion = $dv;
        Sku = $os.OperatingSystemSKU; LastBoot = $os.LastBootUpTime }
}

function Get-PosekioskSacState {
    <# Smart App Control state, READ ONLY (R6 3.1: 0 off, 1 enforce, 2 evaluation). #>
    $v = Read-PosekioskRegValue 'HKLM' 'SYSTEM\CurrentControlSet\Control\CI\Policy' 'VerifiedAndReputablePolicyState'
    if (-not $v.Exists) { return [pscustomobject]@{ Value = $null; State = 'unknown (value absent)' } }
    $map = @{ 0 = 'off'; 1 = 'on (enforcing)'; 2 = 'evaluation' }
    $n = [int]$v.Data
    $s = if ($map.ContainsKey($n)) { $map[$n] } else { "unknown ($n)" }
    return [pscustomobject]@{ Value = $n; State = $s }
}

function Get-PosekioskEventData {
    param($Record)
    $d = @{}
    try {
        $x = [xml]$Record.ToXml()
        foreach ($n in @($x.Event.EventData.Data)) { if ($n.Name) { $d[[string]$n.Name] = [string]$n.'#text' } }
    } catch { }
    return $d
}

function Get-PosekioskCiBlockEvents {
    <# Code Integrity events 3077 (blocked, enforce) and 3033 (did not meet signing level) - R6 3.1/11. #>
    param([datetime]$Since = (Get-Date).AddDays(-7), [int]$Max = 500)
    $result = [pscustomobject]@{ Readable = $true; Error = ''; Events = @() }
    try {
        $ev = @(Get-WinEvent -FilterHashtable @{ LogName = 'Microsoft-Windows-CodeIntegrity/Operational'; Id = 3077, 3033; StartTime = $Since } -MaxEvents $Max -ErrorAction Stop)
    } catch {
        if ($_.FullyQualifiedErrorId -match 'NoMatchingEventsFound') { return $result }
        $result.Readable = $false; $result.Error = $_.Exception.Message; return $result
    }
    $list = @()
    foreach ($e in $ev) {
        $d = Get-PosekioskEventData $e
        $list += [pscustomobject]@{ Time = $e.TimeCreated.ToString('s'); Id = $e.Id; File = $d['File Name']; Process = $d['Process Name'];
            RequestedLevel = $d['Requested Signing Level']; ValidatedLevel = $d['Validated Signing Level'] }
    }
    $result.Events = $list
    return $result
}

function Get-PosekioskUnexpectedShutdowns {
    param([datetime]$Since = (Get-Date).AddDays(-30), [int]$Max = 20)
    try {
        $ev = @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; Id = 41, 6008; StartTime = $Since } -MaxEvents $Max -ErrorAction Stop)
    } catch {
        if ($_.FullyQualifiedErrorId -match 'NoMatchingEventsFound') { return @() }
        return @([pscustomobject]@{ Time = ''; Id = 0; Source = 'error'; Detail = $_.Exception.Message })
    }
    return @($ev | ForEach-Object {
            $what = if ($_.Id -eq 41) { 'Kernel-Power 41: rebooted without cleanly shutting down' } else { 'EventLog 6008: previous shutdown was unexpected' }
            [pscustomobject]@{ Time = $_.TimeCreated.ToString('s'); Id = $_.Id; Source = $_.ProviderName; Detail = $what }
        })
}

function Get-PosekioskCameras {
    $all = @()
    try { $all = @(Get-PnpDevice -ErrorAction Stop | Where-Object { @('Camera', 'Image') -contains $_.Class }) } catch { }
    return @($all | ForEach-Object {
            $vidpid = if ($_.InstanceId -match 'VID_([0-9A-Fa-f]{4})&PID_([0-9A-Fa-f]{4})') { "$($Matches[1]):$($Matches[2])" } else { '' }
            [pscustomobject]@{ Name = $_.FriendlyName; Present = [bool]$_.Present; Status = [string]$_.Status; VidPid = $vidpid; InstanceId = $_.InstanceId }
        })
}

function Get-PosekioskDisplays {
    $out = @()
    try {
        foreach ($v in @(Get-CimInstance Win32_VideoController -ErrorAction Stop)) {
            $out += [pscustomobject]@{ Kind = 'adapter'; Name = $v.Name; Mode = ('{0}x{1} @ {2} Hz' -f $v.CurrentHorizontalResolution, $v.CurrentVerticalResolution, $v.CurrentRefreshRate); Primary = $null; Orientation = ''; Bounds = '' }
        }
    } catch { }
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        foreach ($s in [System.Windows.Forms.Screen]::AllScreens) {
            $b = $s.Bounds
            $out += [pscustomobject]@{ Kind = 'screen'; Name = $s.DeviceName; Mode = ('{0}x{1}' -f $b.Width, $b.Height); Primary = $s.Primary;
                Orientation = $(if ($b.Height -gt $b.Width) { 'portrait' } else { 'landscape' }); Bounds = ('{0},{1} {2}x{3}' -f $b.X, $b.Y, $b.Width, $b.Height) }
        }
    } catch { }
    try {
        foreach ($m in @(Get-CimInstance -Namespace root\wmi -ClassName WmiMonitorID -ErrorAction Stop)) {
            $name = (($m.UserFriendlyName | Where-Object { $_ -ne 0 } | ForEach-Object { [char]$_ }) -join '')
            $out += [pscustomobject]@{ Kind = 'monitor'; Name = $name; Mode = ''; Primary = $null; Orientation = ''; Bounds = $m.InstanceName }
        }
    } catch { }
    return $out
}

function Get-PosekioskPendingReboot {
    $reasons = @()
    try { if (Test-PosekioskRegKeyExists 'HKLM' 'SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending') { $reasons += 'Component Based Servicing' } } catch { }
    try { if (Test-PosekioskRegKeyExists 'HKLM' 'SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired') { $reasons += 'Windows Update' } } catch { }
    try {
        $v = Read-PosekioskRegValue 'HKLM' 'SYSTEM\CurrentControlSet\Control\Session Manager' 'PendingFileRenameOperations'
        if ($v.Exists -and @($v.Data | Where-Object { $_ }).Count -gt 0) { $reasons += 'PendingFileRenameOperations' }
    } catch { }
    try {
        $a = (Read-PosekioskRegValue 'HKLM' 'SYSTEM\CurrentControlSet\Control\ComputerName\ActiveComputerName' 'ComputerName').Data
        $c = (Read-PosekioskRegValue 'HKLM' 'SYSTEM\CurrentControlSet\Control\ComputerName\ComputerName' 'ComputerName').Data
        if ($a -and $c -and $a -ne $c) { $reasons += 'computer rename' }
    } catch { }
    return [pscustomobject]@{ Pending = ($reasons.Count -gt 0); Reasons = $reasons }
}

function Get-PosekioskSacCacheInfo {
    <# Smart App Control verdict cache on a file: the $KERNEL.PURGE.ESBCACHE extended attribute (R6 3.5), read with
       'fsutil file queryEA' (read-only). Layout as decoded in R6: byte 7 = cached signing level; for the
       reputation-only layout (bytes 0x18.. = 02 80 00 00 xx xx 0E 06) a FILETIME at 0x20 that sat 24 h after first
       validation - interpreted as the re-query deadline. That interpretation is an INFERENCE (R6 [I]). #>
    param([string]$Path)
    $info = [pscustomobject]@{ HasEa = $false; Length = $null; Level = $null; LevelName = ''; Expiry = $null; Layout = ''; Error = '' }
    try { $r = Invoke-PosekioskProcess (Get-PosekioskSystemTool 'fsutil.exe') (ConvertTo-PosekioskArgumentString @('file', 'queryEA', $Path)) 30 }
    catch { $info.Error = $_.Exception.Message; return $info }
    $text = $r.StdOut
    $idx = $text.IndexOf('$KERNEL.PURGE.ESBCACHE')
    if ($idx -lt 0) { if ($r.ExitCode -ne 0 -and $text -notmatch '(?i)no extended attributes|has no EA') { $info.Error = ($text + $r.StdErr).Trim() }; return $info }
    $rest = $text.Substring($idx)
    $next = $rest.IndexOf('Ea Name:', 10)
    if ($next -gt 0) { $rest = $rest.Substring(0, $next) }
    $bytes = New-Object System.Collections.Generic.List[byte]
    foreach ($m in [regex]::Matches($rest, '(?m)^\s*[0-9a-fA-F]{4}:\s+((?:[0-9a-fA-F]{2}\s{1,2}){1,16})')) {
        foreach ($h in ($m.Groups[1].Value -split '\s+' | Where-Object { $_ })) { $bytes.Add([Convert]::ToByte($h, 16)) }
    }
    if ($bytes.Count -lt 8) { $info.Error = 'EA present but not decodable'; return $info }
    $b = $bytes.ToArray()
    $info.HasEa = $true
    $info.Length = [BitConverter]::ToUInt32($b, 0)
    $info.Level = [int]$b[7]
    $names = @{ 0 = 'UNCHECKED'; 1 = 'UNSIGNED'; 2 = 'ENTERPRISE'; 3 = 'DEVELOPER'; 4 = 'AUTHENTICODE'; 5 = 'CUSTOM_2'; 6 = 'STORE';
        7 = 'ANTIMALWARE'; 8 = 'MICROSOFT'; 12 = 'WINDOWS'; 14 = 'WINDOWS_TCB' }
    if ($names.ContainsKey($info.Level)) { $info.LevelName = $names[$info.Level] }
    if ($b.Length -ge 0x28 -and $b[0x18] -eq 0x02 -and $b[0x19] -eq 0x80 -and $b[0x1E] -eq 0x0E -and $b[0x1F] -eq 0x06) {
        $ft = [BitConverter]::ToInt64($b, 0x20)
        try {
            $dt = [DateTime]::FromFileTimeUtc($ft)
            if ($dt.Year -ge 2020 -and $dt.Year -le 2100) { $info.Expiry = $dt; $info.Layout = 'reputation (cloud verdict with deadline)' }
        } catch { }
    }
    if (-not $info.Layout) { $info.Layout = 'no deadline field (signature-based or unknown layout)' }
    return $info
}

# ------------------------------------------------------------------------------------------------ pre-flight

function Get-PosekioskAdminMembers {
    <# Members of the local Administrators group: @{ Name (short); Local; IsUser; Source }. Get-LocalGroupMember throws
       on groups holding orphaned or cloud SIDs, so the WinNT ADSI provider is the fallback. Throws if both fail. #>
    try {
        return @(Get-LocalGroupMember -SID $script:SidAdministrators -ErrorAction Stop | ForEach-Object {
                [pscustomobject]@{ Name = ([string]$_.Name -split '\\')[-1]; Local = ([string]$_.PrincipalSource -eq 'Local');
                    IsUser = ([string]$_.ObjectClass -eq 'User'); Source = [string]$_.PrincipalSource }
            })
    } catch { }
    $group = (New-Object Security.Principal.SecurityIdentifier($script:SidAdministrators)).Translate([Security.Principal.NTAccount]).Value.Split('\')[-1]
    $adsi = [ADSI]("WinNT://$env:COMPUTERNAME/$group,group")
    $out = @()
    foreach ($m in @($adsi.psbase.Invoke('Members'))) {
        $t = $m.GetType()
        $path = [string]$t.InvokeMember('ADsPath', 'GetProperty', $null, $m, $null)
        $cls = [string]$t.InvokeMember('Class', 'GetProperty', $null, $m, $null)
        $name = [string]$t.InvokeMember('Name', 'GetProperty', $null, $m, $null)
        $local = $path -match ('(?i)/' + [regex]::Escape($env:COMPUTERNAME) + '/[^/]+$')
        $out += [pscustomobject]@{ Name = $name; Local = $local; IsUser = ($cls -eq 'User'); Source = $(if ($local) { 'Local' } else { "ADSI $path" }) }
    }
    return $out
}

function New-PosekioskCheck {
    param([string]$Id, [string]$Result, [int]$BlocksTier, [string]$Message)
    return [pscustomobject]@{ Id = $Id; Result = $Result; BlocksTier = $BlocksTier; Message = $Message }
}

function Get-PosekioskPreflight {
    <# PASS / WARN / FAIL / INFO checks. A FAIL with BlocksTier n refuses -Apply of any selection reaching tier n. #>
    param($Ctx, [int]$Tier = 1)
    $pf = $Ctx.Config.preflight
    $checks = @()
    $checks += New-PosekioskCheck 'elevation' $(if ($Ctx.Elevated) { 'PASS' } else { 'INFO' }) 0 $(if ($Ctx.Elevated) { 'running elevated' } else { 'not elevated: dry run and status only; -Apply needs "Run as administrator"' })
    try {
        $os = Get-PosekioskOsInfo
        $edOk = $os.Caption -match [string]$pf.editions_pattern
        $checks += New-PosekioskCheck 'windows_edition' $(if ($edOk) { 'PASS' } else { 'FAIL' }) 1 ("{0} (SKU {1})" -f $os.Caption, $os.Sku)
        $bres = if ($os.Build -lt [int]$pf.min_build) { 'FAIL' } elseif ($os.Build -ne [int]$pf.expected_build) { 'WARN' } else { 'PASS' }
        $checks += New-PosekioskCheck 'windows_build' $bres 1 ("build {0}.{1} ({2}); plan verified on {3}" -f $os.Build, $os.Ubr, $os.DisplayVersion, $pf.expected_build)
    } catch { $checks += New-PosekioskCheck 'windows_edition' 'WARN' 0 "cannot read OS facts: $($_.Exception.Message)" }
    try {
        $drive = Get-PSDrive -Name ($env:SystemDrive.TrimEnd(':')) -ErrorAction Stop
        $freeGb = [math]::Round($drive.Free / 1GB, 1)
        $dres = if ($freeGb -lt 2) { 'FAIL' } elseif ($freeGb -lt [double]$pf.min_free_gb) { 'WARN' } else { 'PASS' }
        $checks += New-PosekioskCheck 'free_disk' $dres 1 ("{0} GB free on {1} (want >= {2} GB)" -f $freeGb, $env:SystemDrive, $pf.min_free_gb)
    } catch { $checks += New-PosekioskCheck 'free_disk' 'WARN' 0 $_.Exception.Message }
    $venv = Get-PosekioskVenvInfo (Join-Path $Ctx.InstallRoot '.venv') ([string]$pf.psf_signer_pattern)
    if (-not $venv.exists) {
        $checks += New-PosekioskCheck 'venv' 'FAIL' 2 ("no venv at {0}\.venv (run deploy_env.ps1 first; the kiosk task starts this interpreter)" -f $Ctx.InstallRoot)
    } else {
        $okSig = $venv.launcher_signed -and $venv.base_signed -and $venv.base_dll_signed
        $checks += New-PosekioskCheck 'venv_signature' $(if ($okSig) { 'PASS' } else { 'FAIL' }) 2 $(if ($okSig) { "interpreter $($venv.version) and base $($venv.home) are PSF-signed" } else { $venv.problems -join '; ' })
        $vres = if ([string]$venv.version -like ([string]$Ctx.Config.deploy.python_version_prefix + '*')) { 'PASS' } else { 'WARN' }
        $checks += New-PosekioskCheck 'venv_version' $vres 0 "venv Python $($venv.version)"
        $checks += New-PosekioskCheck 'venv_base_location' $(if ($venv.home_in_user_profile) { 'FAIL' } else { 'PASS' }) 2 $(if ($venv.home_in_user_profile) { "base interpreter lives in a user profile ($($venv.home)); the kiosk account cannot read it - install python.org 3.13 for all users and rebuild with deploy_env.ps1" } else { "base interpreter $($venv.home)" })
    }
    # Escape hatch: a second administrator with a password, Shift override intact, Explorer as machine shell, undo script.
    $admins = @()
    try {
        foreach ($m in @(Get-PosekioskAdminMembers)) {
            if (-not $m.IsUser) { continue }
            if (-not $m.Local) { $admins += [pscustomobject]@{ Name = $m.Name; Ok = $null; Why = "$($m.Source) account (password not checkable here)" }; continue }
            $short = $m.Name
            if ($short -ieq $Ctx.KioskUser) { continue }
            $u = Get-PosekioskLocalUser $short
            if ($null -eq $u -or -not $u.Enabled) { continue }
            $hasPw = [bool]$u.PasswordRequired -and ($null -ne $u.PasswordLastSet)
            $admins += [pscustomobject]@{ Name = $short; Ok = $hasPw; Why = $(if ($hasPw) { "password set $($u.PasswordLastSet)" } else { 'no password required / never set' }) }
        }
        $good = @($admins | Where-Object { $_.Ok -eq $true })
        $unk = @($admins | Where-Object { $null -eq $_.Ok })
        $desc = ($admins | ForEach-Object { "$($_.Name): $($_.Why)" }) -join '; '
        if ($good.Count) { $checks += New-PosekioskCheck 'admin_with_password' 'PASS' 2 $desc }
        elseif ($unk.Count) { $checks += New-PosekioskCheck 'admin_with_password' 'WARN' 0 "$desc - confirm by hand that this administrator has a password" }
        else { $checks += New-PosekioskCheck 'admin_with_password' 'FAIL' 2 ("no enabled local administrator other than '{0}' with a password ({1}). Set one first: it is the escape hatch." -f $Ctx.KioskUser, $desc) }
    } catch {
        # Fail closed: without a verified second administrator, Tier 2 (auto-logon) would remove the way back in.
        $checks += New-PosekioskCheck 'admin_with_password' 'FAIL' 2 "cannot list the local administrators ($($_.Exception.Message)); the escape hatch cannot be verified"
    }
    $launcher = Join-Path $Ctx.InstallRoot 'scripts\run_kiosk.ps1'
    $lres = if (Test-Path -LiteralPath $launcher) { 'PASS' } else { 'FAIL' }
    $checks += New-PosekioskCheck 'kiosk_launcher' $lres 2 ("{0} exists: {1} (target of the kiosk task and of the Tier 3 shell; a missing shell = black screen)" -f $launcher, ($lres -eq 'PASS'))
    $me = $env:USERNAME
    $checks += New-PosekioskCheck 'not_kiosk_user' $(if ($me -ieq $Ctx.KioskUser) { 'FAIL' } else { 'PASS' }) 1 "running as $env:USERDOMAIN\$me"
    $kioskUser = Get-PosekioskLocalUser $Ctx.KioskUser
    if ($kioskUser) {
        $isAdmin = Test-PosekioskGroupMember $script:SidAdministrators $kioskUser.SID.Value
        $checks += New-PosekioskCheck 'kiosk_not_admin' $(if ($isAdmin) { 'FAIL' } else { 'PASS' }) 1 $(if ($isAdmin) { "'$($Ctx.KioskUser)' is an administrator - it must be a standard user" } else { "'$($Ctx.KioskUser)' is a standard user" })
    }
    $wl = 'SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon'
    $ignore = Read-PosekioskRegValue 'HKLM' $wl 'IgnoreShiftOverride'
    $shiftOk = -not ($ignore.Exists -and [string]$ignore.Data -eq '1')
    $checks += New-PosekioskCheck 'escape_shift_override' $(if ($shiftOk) { 'PASS' } else { 'FAIL' }) 1 $(if ($shiftOk) { 'holding Shift at sign-in can skip auto-logon (IgnoreShiftOverride not set)' } else { 'IgnoreShiftOverride=1 disables the Shift escape hatch' })
    $shell = Read-PosekioskRegValue 'HKLM' $wl 'Shell'
    $shellOk = (-not $shell.Exists) -or ([string]$shell.Data -ieq 'explorer.exe')
    $checks += New-PosekioskCheck 'escape_machine_shell' $(if ($shellOk) { 'PASS' } else { 'FAIL' }) 1 ("machine-wide shell = {0}" -f $(if ($shell.Exists) { $shell.Data } else { '(default)' }))
    $undoHere = Join-Path $PSScriptRoot 'kiosk_undo.ps1'
    $undoInstalled = Join-Path $Ctx.InstallRoot 'scripts\kiosk_undo.ps1'
    $ures = if (Test-Path -LiteralPath $undoInstalled) { 'PASS' } elseif (Test-Path -LiteralPath $undoHere) { 'WARN' } else { 'FAIL' }
    $checks += New-PosekioskCheck 'escape_undo_script' $ures 2 ("kiosk_undo.ps1 at {0}: {1}; next to this script: {2}" -f $undoInstalled, (Test-Path -LiteralPath $undoInstalled), (Test-Path -LiteralPath $undoHere))
    $sac = Get-PosekioskSacState
    $checks += New-PosekioskCheck 'smart_app_control' 'INFO' 0 ("Smart App Control: {0} - never written by these scripts; the owner's handover decision (switch it off in Windows Security) is the manual action smart_app_control_off" -f $sac.State)
    $pr = Get-PosekioskPendingReboot
    $checks += New-PosekioskCheck 'pending_reboot' $(if ($pr.Pending) { 'WARN' } else { 'PASS' }) 0 $(if ($pr.Pending) { 'reboot pending: ' + ($pr.Reasons -join ', ') } else { 'no reboot pending' })
    return $checks
}

function Get-PosekioskBlockingChecks {
    param($Checks, [int]$Tier)
    return @($Checks | Where-Object { $_.Result -eq 'FAIL' -and $_.BlocksTier -ge 1 -and $_.BlocksTier -le $Tier })
}

Export-ModuleMember -Function *-Posekiosk*
