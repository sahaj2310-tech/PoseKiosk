#requires -Version 5.1
<#
.SYNOPSIS
    POSEKIOSK 보호 보관소 동기화 / POSEKIOSK protected vault sync: copies the project into C:\POSEKIOSK-Vault and never deletes
    project data. DRY RUN unless -Apply.

.DESCRIPTION
    Owner decision 2026-11-15 ("Protected vault"). Three additive copies:

      git        <vault>\git\posekiosk.git - a bare repository that fetches EVERY branch and tag of the project with forced
                 updates and without pruning ("+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*", never --prune).
                 A branch deleted or rewritten in the project stays in the vault; its reflogs are kept forever
                 (core.logAllRefUpdates=always, gc.reflogExpire / gc.reflogExpireUnreachable / gc.pruneExpire = never)
                 and the vault never runs gc. The fetch reads from <vault>\git\snapshot.git, a raw copy of the project's
                 .git (refs, reflogs, objects) whose configuration is written by this script: a run as SYSTEM therefore
                 never executes anything that the project's own .git\config or hooks could name. Detached worktree HEADs
                 and the stash are kept as refs/posekiosk-vault/*.
      files      <vault>\files\working-tree - robocopy of the working tree WITHOUT purging (uncommitted and untracked
                 work, models\, _reference\ client files, research data), excluding .git, .venv, __pycache__,
                 .claude\worktrees, research\tmp, var\sim (and the tool caches .pytest_cache / .ruff_cache /
                 .mypy_cache). A vault file that robocopy is about to overwrite is first copied to
                 files\superseded\<date>\<time>\..., so an emptied or reverted file never replaces the only good copy.
                 The kiosk data root (default C:\ProgramData\POSEKIOSK) is copied the same way to files\data-root\.
                 Live SQLite files (*.sqlite, *.sqlite3 and their -wal / -shm / -journal) are left to the next step.
      databases  <vault>\db\<date>\<time>\<project|data-root>\... - every *.sqlite / *.sqlite3 / *.db of the working tree
                 (same exclusions, so var\posekiosk.sqlite but not var\sim) and of the data root. Method 1: SQLite's online
                 backup API through the PSF-signed python.org interpreter (one consistent snapshot, converted to a single
                 file, then PRAGMA quick_check). Method 2 (no such interpreter usable, or not an SQLite file): the file
                 together with its -wal and -shm, copied until a re-read shows that nothing changed during the copy.
                 Unchanged databases are not copied again.

    Retention: only the dated database snapshot folders under db\ older than -KeepDays (30) are removed, and the 7 newest
    always stay (a wrong clock can never empty the vault). files\superseded\ is kept forever unless -SupersededKeepDays
    is given (same rule). Nothing else is ever deleted; there is no /PURGE, /MIR, --prune or gc anywhere in this script.
    To limit growth, previous versions are not kept for files whose content did not change, for log files and for
    var\shots (test screenshots); caches (var\ov_cache, var\cache, <data root>\ov_cache, <data root>\cache) are not copied.
    When the disk is below -MinFreeGB the run first applies the retention above, and stops (exit 32) if that is not enough.

    Missing or damaged project: a project folder that is gone is reported (exit 32) but the data root is still copied;
    a project that lost its .git keeps its file copy (exit bit 1 for git). Nothing in the vault is removed either way.
    A source root that is a junction or symbolic link is refused (as SYSTEM it could otherwise copy any folder into a
    vault that normal users can read).

    Log: <vault>\logs\vault_sync_<yyyy-MM>.log (sizes, durations, results), logs\changed_<date>.log (every file copied
    or superseded), logs\last_run.json (machine-readable summary). A lock file (<vault>\vault_sync.lock, opened
    exclusively) prevents two runs from overlapping.

    Run as SYSTEM (scheduled task "POSEKIOSK Vault Sync", registered by vault_setup.ps1) the script refuses to start from a
    folder that non-administrators could modify, and uses only a git.exe / python.exe whose folder is administrator-only
    (vault_setup.ps1 copies both into <vault>\bin).

    Exit codes (bit mask; shown as the scheduled task's "Last Run Result"):
       0  all selected steps succeeded
       1  git step failed                2  files step failed
       4  database step failed            8  verification, retention or log problem
      16  another vault_sync run holds the lock (nothing done)
      32  cannot start: vault missing / not writable, disk almost full, unsafe folder as SYSTEM, arguments; or the
          project folder is missing / a junction (the data roots are still copied then)

    Git trust (the task runs as SYSTEM, and the vault was writable by normal users before vault_setup.ps1 protected it):
    the vault repository's config is rewritten from a fixed template every run (no include.path or other planted keys
    survive), commondir / alternates / grafts / shallow files are moved aside, the snapshot keeps only the objectFormat /
    refStorage extensions of the project's config, hooks are looked up below the lock file this run holds open (a path
    that cannot exist), and only the file:// transport is allowed.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\vault_sync.ps1
    Dry run: shows what would be copied. Writes nothing.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK-Vault\bin\vault_sync.ps1 -Apply -SourceRoot C:\Users\GMKtec\Desktop\POSEKIOSK

.EXAMPLE
    vault_sync.ps1 -Apply -Steps git -Fsck
    Only the git mirror, with a full git fsck of the vault repository.
#>
[CmdletBinding()]
param(
    [switch]$Apply,
    [string]$SourceRoot,
    [string]$VaultRoot = 'C:\POSEKIOSK-Vault',
    [string[]]$DataRoot = @('C:\ProgramData\POSEKIOSK'),
    [string[]]$Steps = @('git', 'files', 'db'),
    [string]$GitExe,
    [string]$PythonExe,
    [ValidateRange(1, 3650)][int]$KeepDays = 30,
    [ValidateRange(0, 36500)][int]$SupersededKeepDays = 0,
    [ValidateRange(0, 100000)][int]$MinFreeGB = 20,
    [switch]$Fsck
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$script:Started = Get-Date
$script:RunId = $script:Started.ToString('yyyyMMddTHHmmss')
$script:LogFile = $null
$script:ChangedLog = $null
$script:Utf8 = New-Object System.Text.UTF8Encoding($false)
$script:IsSystem = ([Security.Principal.WindowsIdentity]::GetCurrent().User.Value -eq 'S-1-5-18')
$script:PsfPattern = 'Python Software Foundation'
# Principals allowed to modify anything SYSTEM runs: SYSTEM, Administrators, TrustedInstaller.
$script:TrustedSids = @('S-1-5-18', 'S-1-5-32-544', 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')
$script:Problems = New-Object System.Collections.Generic.List[string]
# SQLite files that the database step saves (robocopy leaves them out of the file copies). *.db itself stays in the
# file copy too (the name is also used by non-SQLite files); moved-aside copies (posekiosk.sqlite.corrupt-...) are files.
$script:DbFileExcludes = @('*.sqlite', '*.sqlite-wal', '*.sqlite-shm', '*.sqlite-journal',
    '*.sqlite3', '*.sqlite3-wal', '*.sqlite3-shm', '*.sqlite3-journal', '*.db-wal', '*.db-shm', '*.db-journal')

# ------------------------------------------------------------------------------------------------ output and log

function Write-Log {
    param([string]$Level, [string]$Text)
    $line = '{0} [{1}] {2}' -f (Get-Date).ToString('yyyy-MM-ddTHH:mm:ss'), $Level, $Text
    Write-Host $line
    if ($script:LogFile) { try { [System.IO.File]::AppendAllText($script:LogFile, $line + "`r`n", $script:Utf8) } catch { } }
}

function Say {
    <# Bilingual message, Korean first. #>
    param([string]$Ko, [string]$En, [string]$Level = 'INFO')
    Write-Log $Level ($Ko + ' / ' + $En)
}

function Format-Bytes {
    param([double]$Bytes)
    if ($Bytes -ge 1GB) { return ('{0:N2} GB' -f ($Bytes / 1GB)) }
    if ($Bytes -ge 1MB) { return ('{0:N1} MB' -f ($Bytes / 1MB)) }
    if ($Bytes -ge 1KB) { return ('{0:N1} KB' -f ($Bytes / 1KB)) }
    return ('{0:N0} B' -f $Bytes)
}

# ------------------------------------------------------------------------------------------------ processes

function ConvertTo-ArgString {
    <# Join arguments for a native command line (CreateProcess quoting rules). #>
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

function Invoke-Native {
    <# Run a program, capture stdout / stderr / exit code (no PowerShell stream redirection of native stderr). #>
    param([Parameter(Mandatory)][string]$FilePath, [string[]]$Arguments = @(), [int]$TimeoutSec = 3600)
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $psi.Arguments = ConvertTo-ArgString $Arguments
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $so = $p.StandardOutput.ReadToEndAsync()
    $se = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit($TimeoutSec * 1000)) {
        try { $p.Kill() } catch { }
        throw "timed out after $TimeoutSec s: $FilePath $($psi.Arguments)"
    }
    $p.WaitForExit()
    return [pscustomobject]@{ ExitCode = $p.ExitCode; StdOut = [string]$so.Result; StdErr = [string]$se.Result }
}

function Get-Robocopy { return (Join-Path $env:SystemRoot 'System32\Robocopy.exe') }

function Get-RobocopySummary {
    <# The three numeric summary rows (Dirs, Files, Bytes with /BYTES): Total Copied Skipped Mismatch FAILED Extras.
       Matched by shape, so a localized robocopy works too. #>
    param([string]$Text)
    $rows = @()
    foreach ($m in [regex]::Matches($Text, '(?m)^\s*[^:\r\n]{1,20}:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$')) {
        $rows += , @(1..6 | ForEach-Object { [int64]$m.Groups[$_].Value })
    }
    $empty = @(0, 0, 0, 0, 0, 0)
    $files = if ($rows.Count -ge 2) { $rows[1] } else { $empty }
    $bytes = if ($rows.Count -ge 3) { $rows[2] } else { $empty }
    return [pscustomobject]@{ Parsed = ($rows.Count -ge 3); FilesTotal = $files[0]; FilesCopied = $files[1]; FilesFailed = $files[4]; BytesTotal = $bytes[0]; BytesCopied = $bytes[1] }
}

# ------------------------------------------------------------------------------------------------ trust checks

function Get-SignatureInfo {
    param([string]$Path)
    try {
        $s = Get-AuthenticodeSignature -LiteralPath $Path -ErrorAction Stop
        $subject = if ($s.SignerCertificate) { $s.SignerCertificate.Subject } else { '' }
        return [pscustomobject]@{ Status = $s.Status.ToString(); Subject = $subject }
    } catch { return [pscustomobject]@{ Status = 'Error'; Subject = $_.Exception.Message } }
}

function Get-UntrustedWriters {
    <# Who besides SYSTEM / Administrators / TrustedInstaller may change $Path (empty list = administrator-only). #>
    param([string]$Path)
    $out = @()
    try { $acl = Get-Acl -LiteralPath $Path } catch { return @("ACL unreadable: $($_.Exception.Message)") }
    try { $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value } catch { $owner = [string]$acl.Owner }
    if ($script:TrustedSids -notcontains $owner) { $out += "owner $owner" }
    # WriteData, AppendData, DeleteSubdirectoriesAndFiles, Delete, ChangePermissions, TakeOwnership, GENERIC_ALL, GENERIC_WRITE
    $mask = 0x2 -bor 0x4 -bor 0x40 -bor 0x10000 -bor 0x40000 -bor 0x80000 -bor 0x10000000 -bor 0x40000000
    foreach ($r in @($acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))) {
        if ([string]$r.AccessControlType -ne 'Allow') { continue }
        if (([int]$r.PropagationFlags -band [int][Security.AccessControl.PropagationFlags]::InheritOnly) -ne 0) { continue }
        $sid = $r.IdentityReference.Value
        if ($script:TrustedSids -contains $sid) { continue }
        if (([int64]$r.FileSystemRights -band $mask) -ne 0) { $out += "$sid may write ($($r.FileSystemRights))" }
    }
    return $out
}

function Test-ReparsePoint {
    <# A junction, mount point or symbolic link. Normal users can create junctions without any privilege, so a copy
       root that is one could point a SYSTEM run at any folder of the PC. #>
    param([string]$Path)
    try { $i = Get-Item -LiteralPath $Path -Force -ErrorAction Stop } catch { return $false }
    return (([int]$i.Attributes -band [int][System.IO.FileAttributes]::ReparsePoint) -ne 0)
}

function Test-UnderUserProfile {
    param([string]$Path)
    $users = [Environment]::ExpandEnvironmentVariables('%SystemDrive%\Users\')
    return $Path.StartsWith($users, [StringComparison]::OrdinalIgnoreCase)
}

function Resolve-Tool {
    <# First acceptable git.exe / python.exe. As SYSTEM: never one inside a user profile or in a folder that
       non-administrators may modify (a SYSTEM task must not run user-writable code), and it must be validly signed. #>
    param([ValidateSet('git', 'python')][string]$Kind)
    $cands = @()
    if ($Kind -eq 'git') {
        if ($GitExe) { $cands += $GitExe }
        $cands += (Join-Path $PSScriptRoot 'git\cmd\git.exe')
        $cands += (Join-Path $env:ProgramFiles 'Git\cmd\git.exe')
        if (-not $script:IsSystem) {
            $cands += (Join-Path $env:USERPROFILE 'scoop\apps\git\current\cmd\git.exe')
            $cmd = Get-Command git.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($cmd) {
                $shim = [System.IO.Path]::ChangeExtension($cmd.Source, '.shim')
                if (Test-Path -LiteralPath $shim) {
                    foreach ($l in [System.IO.File]::ReadAllLines($shim)) { if ($l -match '^\s*path\s*=\s*"?([^"]+)"?\s*$') { $cands += $Matches[1] } }
                } else { $cands += $cmd.Source }
            }
        }
    } else {
        if ($PythonExe) { $cands += $PythonExe }
        $cands += (Join-Path $PSScriptRoot 'python\python.exe')
        $cands += (Join-Path $env:ProgramFiles 'Python313\python.exe')
        if (-not $script:IsSystem) { $cands += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe') }
    }
    $notes = @()
    foreach ($c in $cands) {
        if (-not $c -or -not (Test-Path -LiteralPath $c -PathType Leaf)) { continue }
        $full = (Resolve-Path -LiteralPath $c).Path
        $sig = Get-SignatureInfo $full
        $why = @()
        if ($sig.Status -ne 'Valid') { $why += "signature $($sig.Status)" }
        if ($Kind -eq 'python') {
            if ($sig.Subject -notmatch $script:PsfPattern) { $why += 'not signed by the Python Software Foundation' }
            $dll = @(Get-ChildItem -LiteralPath (Split-Path -Parent $full) -Filter 'python3*.dll' -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^python3\d+\.dll$' })
            if (-not $dll.Count) { $why += 'python3xx.dll missing' }
            elseif ((Get-SignatureInfo $dll[0].FullName).Status -ne 'Valid') { $why += "$($dll[0].Name) not validly signed" }
        }
        if ($script:IsSystem) {
            if (Test-UnderUserProfile $full) { $why += 'inside a user profile' }
            $w = @(Get-UntrustedWriters (Split-Path -Parent $full)) + @(Get-UntrustedWriters $full)
            if ($w.Count) { $why += ('writable by non-administrators: ' + ($w -join '; ')) }
        }
        if ($why.Count -eq 0) { return [pscustomobject]@{ Path = $full; Notes = $notes } }
        $notes += ("{0} rejected ({1})" -f $full, ($why -join ', '))
    }
    return [pscustomobject]@{ Path = $null; Notes = $notes }
}

# ------------------------------------------------------------------------------------------------ git helpers

function Get-GitDirRefs {
    <# Branches, tags and the stash of a git directory, read from its files (no git process involved):
       packed-refs first, loose ref files override. Returns @{ 'refs/heads/main' = '<sha>' }. #>
    param([string]$GitDir)
    $refs = @{}
    $packed = Join-Path $GitDir 'packed-refs'
    if (Test-Path -LiteralPath $packed) {
        foreach ($l in [System.IO.File]::ReadAllLines($packed)) {
            if ($l -match '^([0-9a-f]{40,64}) (refs/\S+)$') { $refs[$Matches[2]] = $Matches[1] }
        }
    }
    $root = Join-Path $GitDir 'refs'
    if (Test-Path -LiteralPath $root) {
        foreach ($f in @(Get-ChildItem -LiteralPath $root -Recurse -File -Force -ErrorAction SilentlyContinue)) {
            if ($f.Name -like '*.lock') { continue }
            try { $c = ([System.IO.File]::ReadAllText($f.FullName)).Trim() } catch { continue }
            if ($c -match '^[0-9a-f]{40,64}$') { $refs['refs/' + $f.FullName.Substring($root.Length + 1).Replace('\', '/')] = $c }
        }
    }
    $sel = @{}
    foreach ($k in $refs.Keys) { if ($k -match '^refs/(heads|tags|posekiosk-vault)/' -or $k -eq 'refs/stash') { $sel[$k] = $refs[$k] } }
    return $sel
}

function Invoke-Git {
    param([string[]]$Arguments, [int]$TimeoutSec = 1800)
    # hooks are looked up below the lock file, which this run holds open: no file can exist there, so no hook (e.g.
    # reference-transaction during the fetch) can ever run. Only the local file transport is allowed.
    $pre = @('-c', ('safe.directory=' + $script:BareFwd), '-c', ('safe.directory=' + $script:SnapFwd),
        '-c', ('core.hooksPath=' + $script:NoHooks), '-c', 'core.fsmonitor=false',
        '-c', 'protocol.allow=never', '-c', 'protocol.file.allow=always')
    return Invoke-Native $script:Git ($pre + $Arguments) $TimeoutSec
}

function Read-GitFormat {
    <# repositoryformatversion and the extensions git needs to read a repository (objectFormat, refStorage) from a config
       file. Every other key and extension (include.path, partialClone, worktreeConfig, ...) is ignored: in the vault it
       could make a SYSTEM git read or run something from a folder normal users can write. #>
    param([string]$ConfigPath)
    $ver = '0'; $ext = [ordered]@{}; $section = ''
    if (Test-Path -LiteralPath $ConfigPath -PathType Leaf) {
        foreach ($l in [System.IO.File]::ReadAllLines($ConfigPath)) {
            if ($l -match '^\s*\[\s*([^\]\s"]+)') { $section = $Matches[1].ToLowerInvariant(); continue }
            if ($section -eq 'core' -and $l -match '^\s*repositoryformatversion\s*=\s*(\d+)\s*$') { $ver = $Matches[1] }
            if ($section -eq 'extensions' -and $l -match '^\s*(objectformat|refstorage|compatobjectformat)\s*=\s*([A-Za-z0-9-]+)\s*$') { $ext[$Matches[1].ToLowerInvariant()] = $Matches[2] }
        }
    }
    return [pscustomobject]@{ Version = $ver; Extensions = $ext }
}

function Write-GitConfig {
    <# Writes a vault repository's config from a fixed template (rewritten only when it differs). #>
    param([string]$GitDir, [string]$Version, $Extensions, $Settings)
    $sections = [ordered]@{ core = @("`trepositoryformatversion = $Version", "`tfilemode = false", "`tbare = true", "`tsymlinks = false", "`tignorecase = true") }
    foreach ($k in $Settings.Keys) {
        $dot = $k.IndexOf('.')
        $sec = $k.Substring(0, $dot).ToLowerInvariant(); $key = $k.Substring($dot + 1)
        if (-not $sections.Contains($sec)) { $sections[$sec] = @() }
        $sections[$sec] += ("`t{0} = {1}" -f $key, $Settings[$k])
    }
    if (@($Extensions.Keys).Count) { $sections['extensions'] = @($Extensions.Keys | ForEach-Object { "`t{0} = {1}" -f $_, $Extensions[$_] }) }
    $lines = @()
    foreach ($s in $sections.Keys) { $lines += "[$s]"; $lines += $sections[$s] }
    $text = ($lines -join "`n") + "`n"
    $path = Join-Path $GitDir 'config'
    $old = if (Test-Path -LiteralPath $path -PathType Leaf) { [System.IO.File]::ReadAllText($path) } else { $null }
    if ($old -ne $text) { [System.IO.File]::WriteAllText($path, $text, [System.Text.Encoding]::ASCII); return $true }
    return $false
}

function Move-UntrustedGitFiles {
    <# Files that would make git read configuration, objects or history from elsewhere. The vault never creates them;
       one found here was planted (for example while the vault was still writable by normal users): it is renamed to
       <name>.untrusted-<run> (kept for inspection, never deleted) so git ignores it. Returns the relative paths. #>
    param([string]$GitDir)
    $moved = @()
    foreach ($rel in @('commondir', 'gitdir', 'config.worktree', 'shallow', 'info\grafts', 'objects\info\alternates', 'objects\info\http-alternates')) {
        $p = Join-Path $GitDir $rel
        if (-not (Test-Path -LiteralPath $p)) { continue }
        Move-Item -LiteralPath $p -Destination ($p + '.untrusted-' + $script:RunId) -Force
        $moved += $rel
    }
    return $moved
}

function Get-RepoRefs {
    <# for-each-ref of a vault repository (bare or snapshot): @{ refname = sha }. #>
    param([string]$GitDir)
    $r = Invoke-Git @("--git-dir=$GitDir", 'for-each-ref', '--format=%(objectname) %(refname)')
    if ($r.ExitCode -ne 0) { throw "git for-each-ref in $GitDir failed: $($r.StdErr.Trim())" }
    $map = @{}
    foreach ($l in ($r.StdOut -split "`r?`n")) { if ($l -match '^([0-9a-f]{40,64}) (\S+)$') { $map[$Matches[2]] = $Matches[1] } }
    return $map
}

function Invoke-RobocopyQuiet {
    <# robocopy without file listing; returns exit code, summary and error lines. Never /PURGE, never /MIR. #>
    param([string]$From, [string]$To, [string[]]$Options)
    $args2 = @($From, $To) + $Options + @('/R:1', '/W:1', '/NP', '/NFL', '/NDL', '/NJH', '/BYTES')
    $r = Invoke-Native (Get-Robocopy) $args2 7200
    $sum = Get-RobocopySummary $r.StdOut
    $errors = @(($r.StdOut -split "`r?`n") | Where-Object { $_ -match '\bERROR\b' } | Select-Object -First 20)
    return [pscustomobject]@{ ExitCode = $r.ExitCode; Summary = $sum; Errors = $errors; Ok = ($r.ExitCode -lt 8) }
}

# ------------------------------------------------------------------------------------------------ step: git

function Sync-Git {
    $res = [ordered]@{ ok = $false; git = $script:Git; heads = 0; tags = 0; other_refs = 0; updated = @(); kept_deleted_at_source = 0; changed_during_run = 0; stale_refs_corrected = 0; untrusted_moved = @(); fsck = 'skipped'; bytes_before = 0; bytes_after = 0 }
    if ($script:ProjectMissing) { throw "project not available: $($script:ProjectMissing)" }
    if (-not $script:Git) { throw ('no usable git.exe: ' + ($script:GitNotes -join '; ')) }
    $srcGit = Join-Path $SourceRoot '.git'
    if (-not (Test-Path -LiteralPath $srcGit -PathType Container)) { throw "the project has no .git folder any more ($srcGit); the vault keeps every branch it already had" }
    foreach ($d in @($srcGit, (Join-Path $srcGit 'refs'), (Join-Path $srcGit 'logs'), (Join-Path $srcGit 'objects'), (Join-Path $srcGit 'reftable'))) {
        if (Test-ReparsePoint $d) { throw "$d is a junction or symbolic link: refused (it could point the copy at any folder)" }
    }
    $snap = $script:P.Snap; $bare = $script:P.Bare
    $res.bytes_before = (Get-TreeStats $bare).Bytes
    foreach ($g in @($snap, $bare)) {
        if (-not (Test-Path -LiteralPath $g)) { continue }
        foreach ($m in @(Move-UntrustedGitFiles $g)) {
            $res.untrusted_moved += "$g\$m"
            $script:Problems.Add("moved aside a planted git file $g\$m (renamed .untrusted-$($script:RunId); git no longer reads it)")
        }
    }

    # 1. raw snapshot of the project's .git: refs first, then objects (an object is always written before a ref names it).
    foreach ($d in @('refs', 'logs', 'reftable')) {
        $s = Join-Path $srcGit $d
        if (-not (Test-Path -LiteralPath $s)) { continue }
        $rc = Invoke-RobocopyQuiet $s (Join-Path $snap $d) @('/E', '/XJ', '/COPY:DAT', '/XF', '*.lock')
        if (-not $rc.Ok) { throw "snapshot of .git\$d failed (robocopy $($rc.ExitCode)): $($rc.Errors -join ' | ')" }
    }
    $rc = Invoke-RobocopyQuiet $srcGit $snap @('HEAD', 'packed-refs', '/COPY:DAT')
    if (-not $rc.Ok) { throw "snapshot of HEAD / packed-refs failed (robocopy $($rc.ExitCode))" }
    # A loose ref file kept in the snapshot from an earlier run overrides packed-refs. When the project moves a ref into
    # packed-refs (git pack-refs, gc, maintenance) that stale file would hide the new commit from the vault: rewrite
    # every such file with the project's current value (read now, before the objects are copied). Nothing is deleted;
    # a ref deleted in the project keeps its last value (the vault keeps deleted branches anyway).
    $liveNow = Get-GitDirRefs $srcGit
    $snapRefDir = Join-Path $snap 'refs'
    if (Test-Path -LiteralPath $snapRefDir) {
        foreach ($f in @(Get-ChildItem -LiteralPath $snapRefDir -Recurse -File -Force -ErrorAction SilentlyContinue)) {
            $name = 'refs/' + $f.FullName.Substring($snapRefDir.Length + 1).Replace('\', '/')
            if (-not $liveNow.ContainsKey($name)) { continue }
            $have = ''
            try { $have = ([System.IO.File]::ReadAllText($f.FullName)).Trim() } catch { }
            if ($have -ne $liveNow[$name]) {
                [System.IO.File]::WriteAllText($f.FullName, $liveNow[$name] + "`n", [System.Text.Encoding]::ASCII)
                $res.stale_refs_corrected++
            }
        }
    }
    # detached HEADs (main tree and worktrees) become refs/posekiosk-vault/... so their commits are kept as well
    $extra = @{}
    $mainHead = ([System.IO.File]::ReadAllText((Join-Path $srcGit 'HEAD'))).Trim()
    if ($mainHead -match '^[0-9a-f]{40,64}$') { $extra['head'] = $mainHead }
    $wtRoot = Join-Path $srcGit 'worktrees'
    if (Test-Path -LiteralPath $wtRoot) {
        foreach ($w in @(Get-ChildItem -LiteralPath $wtRoot -Directory -Force)) {
            $hf = Join-Path $w.FullName 'HEAD'
            if (-not (Test-Path -LiteralPath $hf)) { continue }
            $h = ([System.IO.File]::ReadAllText($hf)).Trim()
            if ($h -match '^[0-9a-f]{40,64}$') { $extra['worktrees/' + ($w.Name -replace '[^A-Za-z0-9._-]', '_')] = $h }
        }
    }
    foreach ($k in $extra.Keys) {
        $f = Join-Path $snap ('refs\posekiosk-vault\' + $k.Replace('/', '\'))
        $dir = Split-Path -Parent $f
        if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
        [System.IO.File]::WriteAllText($f, $extra[$k] + "`n", [System.Text.Encoding]::ASCII)
    }
    $obj = Join-Path $srcGit 'objects'
    $rc = Invoke-RobocopyQuiet $obj (Join-Path $snap 'objects') @('/E', '/XJ', '/COPY:DAT', '/XF', 'tmp_*', '*.lock', 'commit-graph', 'multi-pack-index*', 'alternates', 'http-alternates', '/XD', 'commit-graphs')
    if (-not $rc.Ok) { throw "snapshot of .git\objects failed (robocopy $($rc.ExitCode)): $($rc.Errors -join ' | ')" }

    # the snapshot's configuration is written here, never copied: only the format version and the objectFormat /
    # refStorage extensions of the project's config (Read-GitFormat)
    $fmt = Read-GitFormat (Join-Path $srcGit 'config')
    $null = Write-GitConfig $snap $fmt.Version $fmt.Extensions ([ordered]@{ 'core.logAllRefUpdates' = 'false' })

    # 2. the vault repository: created once; its whole config is rewritten from this template whenever it differs, so no
    #    key planted while the vault was writable (include.path, core.alternateRefsCommand, ...) survives
    if (-not (Test-Path -LiteralPath (Join-Path $bare 'HEAD'))) {
        $r = Invoke-Git @('init', '--bare', '--quiet', $bare)
        if ($r.ExitCode -ne 0) { throw "git init --bare failed: $($r.StdErr.Trim())" }
        Say '보관소 git 저장소를 만들었습니다' "created the vault repository $bare"
    }
    $settings = [ordered]@{
        'core.logAllRefUpdates' = 'always'; 'gc.reflogExpire' = 'never'; 'gc.reflogExpireUnreachable' = 'never'
        'gc.pruneExpire' = 'never'; 'gc.worktreePruneExpire' = 'never'; 'gc.auto' = '0'; 'gc.autoDetach' = 'false'
        'maintenance.auto' = 'false'; 'fetch.prune' = 'false'; 'fetch.pruneTags' = 'false'
        'receive.denyDeletes' = 'true'; 'receive.denyNonFastForwards' = 'true'
    }
    $bfmt = Read-GitFormat (Join-Path $bare 'config')
    if (Write-GitConfig $bare $bfmt.Version $bfmt.Extensions $settings) { Write-Log 'INFO' "git: wrote the vault repository's config from its template" }

    # 3. fetch everything, forced, never pruned
    $snapRefs = Get-RepoRefs $snap
    $specs = @('+refs/heads/*:refs/heads/*', '+refs/tags/*:refs/tags/*', '+refs/posekiosk-vault/*:refs/posekiosk-vault/*')
    if ($snapRefs.ContainsKey('refs/stash')) { $specs += '+refs/stash:refs/posekiosk-vault/stash' }
    $r = Invoke-Git (@("--git-dir=$bare", 'fetch', '--no-prune', '--no-prune-tags', '--no-write-fetch-head', '--no-auto-maintenance', $snap) + $specs) 3600
    if ($r.ExitCode -ne 0) { throw "git fetch failed ($($r.ExitCode)): $(($r.StdErr + $r.StdOut).Trim())" }
    $res.updated = @(($r.StdErr -split "`r?`n") | Where-Object { $_ -match '->' } | ForEach-Object { $_.Trim() })
    if ($mainHead -match '^ref:\s*(refs/heads/\S+)$') {
        $target = $Matches[1]
        if ($snapRefs.ContainsKey($target)) { $null = Invoke-Git @("--git-dir=$bare", 'symbolic-ref', 'HEAD', $target) }
    }

    # 4. verify: every ref of the snapshot is in the vault with the same commit
    $bareRefs = Get-RepoRefs $bare
    $missing = @()
    foreach ($k in $snapRefs.Keys) {
        $want = if ($k -eq 'refs/stash') { 'refs/posekiosk-vault/stash' } else { $k }
        if (-not $bareRefs.ContainsKey($want) -or $bareRefs[$want] -ne $snapRefs[$k]) { $missing += $k }
    }
    $res.heads = @($bareRefs.Keys | Where-Object { $_ -like 'refs/heads/*' }).Count
    $res.tags = @($bareRefs.Keys | Where-Object { $_ -like 'refs/tags/*' }).Count
    $res.other_refs = @($bareRefs.Keys | Where-Object { $_ -like 'refs/posekiosk-vault/*' }).Count
    # compare with the live project (read from files): deleted there = kept here; moved during this run = next run
    $live = Get-GitDirRefs $srcGit
    foreach ($k in @($bareRefs.Keys | Where-Object { $_ -match '^refs/(heads|tags)/' })) { if (-not $live.ContainsKey($k)) { $res.kept_deleted_at_source++ } }
    foreach ($k in @($live.Keys | Where-Object { $_ -match '^refs/(heads|tags)/' })) { if ($bareRefs.ContainsKey($k) -and $bareRefs[$k] -ne $live[$k]) { $res.changed_during_run++ } }
    if ($missing.Count) { throw ('verification failed, not in the vault: ' + ($missing -join ', ')) }

    # 5. full fsck once a day (or with -Fsck); a problem is reported, nothing is repaired or deleted
    $stamp = Join-Path $script:P.Logs 'last_fsck.json'
    $due = $Fsck
    if (-not $due) {
        $due = $true
        if (Test-Path -LiteralPath $stamp) {
            try { $last = [datetime]::Parse((Get-Content -LiteralPath $stamp -Raw | ConvertFrom-Json).time); $due = ((Get-Date) - $last).TotalHours -ge 23 } catch { $due = $true }
        }
    }
    if ($due) {
        $f = Invoke-Git @("--git-dir=$bare", 'fsck', '--no-progress', '--no-dangling') 7200
        $res.fsck = if ($f.ExitCode -eq 0) { 'ok' } else { "FAILED ($($f.ExitCode))" }
        $info = [ordered]@{ time = (Get-Date).ToString('o'); exit_code = $f.ExitCode; output = (($f.StdOut + $f.StdErr).Trim() -split "`r?`n" | Select-Object -First 40) }
        [System.IO.File]::WriteAllText($stamp, (ConvertTo-Json -InputObject $info -Depth 4), $script:Utf8)
        if ($f.ExitCode -ne 0) { $script:Problems.Add("git fsck of the vault repository reported problems (see $stamp)") }
    }
    $res.bytes_after = (Get-TreeStats $bare).Bytes
    $res.ok = $true
    return $res
}

# ------------------------------------------------------------------------------------------------ step: files

function Get-TreeStats {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return [pscustomobject]@{ Files = 0; Bytes = [int64]0 } }
    # (Measure-Object returns no Sum for an empty folder, which strict mode turns into an error)
    $files = @(Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue)
    $sum = [int64]0
    foreach ($f in $files) { $sum += $f.Length }
    return [pscustomobject]@{ Files = $files.Count; Bytes = $sum }
}

function Get-TreeOptions {
    <# Additive copy options: /E (subfolders), /XJ (no junctions), /XX (files only in the vault are left alone).
       Deliberately no /PURGE and no /MIR: the vault never loses a file because the project lost it. #>
    param([string[]]$ExcludeDirs)
    $o = @('/E', '/XJ', '/COPY:DAT', '/DCOPY:DAT', '/XX')
    if (@($ExcludeDirs).Count) { $o += @('/XD') + $ExcludeDirs }
    # live SQLite files are saved by the database step (consistent, dated); a raw copy of them would be torn
    $o += @('/XF') + $script:DbFileExcludes
    return $o
}

function Get-PendingCopies {
    <# Files robocopy WOULD copy (list mode, Unicode log so non-ASCII names survive): @{ Path; Bytes }. #>
    param([string]$From, [string]$To, [string[]]$Options)
    $list = Join-Path $script:P.Tmp ('list_' + [System.IO.Path]::GetRandomFileName() + '.txt')
    try {
        $r = Invoke-Native (Get-Robocopy) (@($From, $To) + $Options + @('/L', '/R:0', '/W:0', '/NP', '/NDL', '/NJH', '/NJS', '/NC', '/FP', '/BYTES', "/UNILOG:$list")) 3600
        if ($r.ExitCode -ge 8) { throw "robocopy /L failed with exit code $($r.ExitCode)" }
        $out = @()
        if (Test-Path -LiteralPath $list) {
            foreach ($l in [System.IO.File]::ReadAllLines($list, [System.Text.Encoding]::Unicode)) {
                if ($l -match '^\s*(\d+)\s+(\S.*?)\s*$') {
                    $p = $Matches[2]
                    if ($p.StartsWith($From + '\', [StringComparison]::OrdinalIgnoreCase)) { $out += [pscustomobject]@{ Path = $p; Bytes = [int64]$Matches[1] } }
                }
            }
        }
        return $out
    } finally {
        # our own temporary list file inside <vault>\tmp, never project data
        if (Test-Path -LiteralPath $list) { Remove-Item -LiteralPath $list -Force -ErrorAction SilentlyContinue }
    }
}

function Test-SameContent {
    <# True when two files have the same length and SHA-256 (a file rewritten with identical bytes needs no history). #>
    param([string]$A, [string]$B)
    try {
        if ((Get-Item -LiteralPath $A -Force).Length -ne (Get-Item -LiteralPath $B -Force).Length) { return $false }
        return ((Get-FileHash -LiteralPath $A -Algorithm SHA256).Hash -eq (Get-FileHash -LiteralPath $B -Algorithm SHA256).Hash)
    } catch { return $false }
}

function Test-NoHistory {
    <# Files whose previous versions are not worth keeping: logs (append-only, rotated) and the given folders. #>
    param([string]$Path, [string[]]$Dirs)
    if ([System.IO.Path]::GetFileName($Path) -match '(?i)\.log(\.\d+)?$') { return $true }
    foreach ($d in @($Dirs)) { if ($d -and $Path.StartsWith($d + '\', [StringComparison]::OrdinalIgnoreCase)) { return $true } }
    return $false
}

function Sync-Tree {
    <# Additive copy $From -> $To; vault files about to be overwritten are first kept under superseded\ (unless their
       content is unchanged, or they are logs / in a -NoHistoryDirs folder: then only the newest version is kept). #>
    param([string]$Label, [string]$From, [string]$To, [string[]]$ExcludeDirs, [string[]]$NoHistoryDirs = @())
    $opts = Get-TreeOptions $ExcludeDirs
    $pending = @(Get-PendingCopies $From $To $opts)
    $supRoot = Join-Path $script:P.Superseded ((Get-Date).ToString('yyyy-MM-dd') + '\' + (Get-Date).ToString('HHmmss') + '\' + $Label)
    $supFiles = 0; $supBytes = [int64]0; $lines = @(); $sameFiles = 0
    foreach ($item in $pending) {
        $rel = $item.Path.Substring($From.Length + 1)
        $dest = Join-Path $To $rel
        $kind = 'new'
        if (Test-Path -LiteralPath $dest -PathType Leaf) {
            if (Test-NoHistory $item.Path $NoHistoryDirs) {
                $kind = 'changed (log / screenshot: newest version only)'
            } elseif (Test-SameContent $item.Path $dest) {
                $kind = 'touched (same content: nothing to keep)'; $sameFiles++
            } else {
                $keep = Join-Path $supRoot $rel
                $kd = Split-Path -Parent $keep
                if (-not (Test-Path -LiteralPath $kd)) { New-Item -ItemType Directory -Path $kd -Force | Out-Null }
                Copy-Item -LiteralPath $dest -Destination $keep -Force
                $supFiles++; $supBytes += (Get-Item -LiteralPath $keep -Force).Length
                $kind = 'changed (previous vault copy kept in superseded)'
            }
        }
        $lines += ((Get-Date).ToString('s'), $Label, $kind, $item.Bytes, $rel) -join "`t"
    }
    if ($lines.Count -and $script:ChangedLog) { try { [System.IO.File]::AppendAllText($script:ChangedLog, (($lines -join "`r`n") + "`r`n"), $script:Utf8) } catch { } }
    $rc = Invoke-RobocopyQuiet $From $To (@($opts) + @('/MT:4'))
    $pendingBytes = [int64]0; foreach ($i in $pending) { $pendingBytes += $i.Bytes }
    return [pscustomobject][ordered]@{
        label = $Label; from = $From; to = $To; robocopy_exit = $rc.ExitCode; ok = $rc.Ok
        files_seen = $rc.Summary.FilesTotal; files_copied = $rc.Summary.FilesCopied; files_failed = $rc.Summary.FilesFailed
        bytes_copied = $rc.Summary.BytesCopied; listed = $pending.Count; listed_bytes = $pendingBytes
        superseded_files = $supFiles; superseded_bytes = $supBytes; same_content = $sameFiles; errors = $rc.Errors
    }
}

function Get-TreeExcludes {
    # caches are rebuilt on demand (the OpenVINO cache is even known to go stale); copying them would only grow the vault.
    # node_modules (research\demo_video\film: Remotion and its headless browser, ~660 MB) is reinstalled by `npm install`.
    return @((Join-Path $SourceRoot '.git'), (Join-Path $SourceRoot '.venv'), (Join-Path $SourceRoot '.claude\worktrees'),
        (Join-Path $SourceRoot 'research\tmp'), (Join-Path $SourceRoot 'var\sim'),
        (Join-Path $SourceRoot 'var\ov_cache'), (Join-Path $SourceRoot 'var\cache'),
        '.git', '__pycache__', '.pytest_cache', '.ruff_cache', '.mypy_cache', 'node_modules')
}

function Get-DataRootExcludes {
    param([string]$Root)
    return @((Join-Path $Root 'ov_cache'), (Join-Path $Root 'cache'), '__pycache__')
}

function Get-DataRoots {
    <# Existing data roots that are plain folders. A junction / symbolic link is refused: any user may create
       C:\ProgramData\POSEKIOSK, and as a junction to a protected folder it would make the SYSTEM task copy that folder into
       the vault, where every user can read it. #>
    $out = @(); $i = 0
    foreach ($d in $DataRoot) {
        $i++
        if (-not $d -or -not (Test-Path -LiteralPath $d -PathType Container)) { continue }
        $full = [System.IO.Path]::GetFullPath($d).TrimEnd('\')
        if (($full + '\').StartsWith($VaultRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { continue }
        if (Test-ReparsePoint $full) {
            if ($script:RefusedRoots -notcontains $full) {
                $script:RefusedRoots += $full
                $script:Problems.Add("data root $full is a junction or symbolic link: not copied (it could point at any folder)")
            }
            continue
        }
        $label = if ($i -eq 1) { 'data-root' } else { 'data-root-' + $i }
        $out += [pscustomobject]@{ Label = $label; Path = $full }
    }
    return $out
}

function Sync-Files {
    $res = [ordered]@{ ok = $true; trees = @() }
    if (-not $script:ProjectMissing) {
        $t = Sync-Tree 'working-tree' $SourceRoot $script:P.Tree (Get-TreeExcludes) @((Join-Path $SourceRoot 'var\shots'), (Join-Path $SourceRoot 'var\log'))
        $res.trees += $t
        if (-not $t.ok) { $res.ok = $false }
    }
    foreach ($d in @(Get-DataRoots)) {
        $t = Sync-Tree $d.Label $d.Path (Join-Path $script:P.DataCopy $d.Label) (Get-DataRootExcludes $d.Path) @((Join-Path $d.Path 'log'))
        $res.trees += $t
        if (-not $t.ok) { $res.ok = $false }
    }
    if (-not $res.ok) { throw ('robocopy reported failures: ' + ((@($res.trees | ForEach-Object { "$($_.label) exit $($_.robocopy_exit), $($_.files_failed) failed $($_.errors -join ' | ')" })) -join '; ')) }
    return $res
}

# ------------------------------------------------------------------------------------------------ step: databases

$script:BackupCode = @'
import sqlite3, sys, json, os, pathlib
src, dst = sys.argv[1], sys.argv[2]
def sig(p):
    try:
        st = os.stat(p)
        return [st.st_size, st.st_mtime_ns]
    except FileNotFoundError:
        return None
# No -wal / -journal next to the database: no connection is writing it. It is then read as immutable, so that this
# reader creates no -shm / -wal files in the kiosk's folder (they would belong to SYSTEM), and checked afterwards to be
# unchanged. Otherwise the online backup API reads it consistently while the writer keeps going.
before = [sig(src), sig(src + '-wal'), sig(src + '-journal')]
idle = before[1] is None and before[2] is None
s = sqlite3.connect(pathlib.Path(src).absolute().as_uri() + ('?mode=ro&immutable=1' if idle else '?mode=ro'), uri=True, timeout=60)
d = sqlite3.connect(dst)
s.backup(d)
s.close()
stable = (not idle) or [sig(src), sig(src + '-wal'), sig(src + '-journal')] == before
d.execute('PRAGMA journal_mode=DELETE')
qc = d.execute('PRAGMA quick_check').fetchone()[0]
pages = d.execute('PRAGMA page_count').fetchone()[0]
d.close()
print(json.dumps({'ok': qc == 'ok' and stable, 'quick_check': qc, 'pages': pages, 'bytes': os.path.getsize(dst), 'idle': idle, 'stable': stable}))
'@

function Get-DbRoots {
    <# The working tree (same exclusions as the file copy, so var\sim and research\tmp are skipped) and the data roots. #>
    $roots = @()
    if (-not $script:ProjectMissing) { $roots += [pscustomobject]@{ Label = 'project'; Path = $SourceRoot; Exclude = (Get-TreeExcludes) } }
    foreach ($d in @(Get-DataRoots)) { $roots += [pscustomobject]@{ Label = $d.Label; Path = $d.Path; Exclude = (Get-DataRootExcludes $d.Path) } }
    return $roots
}

function Test-SqliteHeader {
    param([string]$Path)
    try {
        $fs = [System.IO.File]::Open($Path, 'Open', 'Read', ([System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete))
        try { $buf = New-Object byte[] 16; $n = $fs.Read($buf, 0, 16) } finally { $fs.Dispose() }
        return ($n -eq 16 -and [System.Text.Encoding]::ASCII.GetString($buf, 0, 15) -eq 'SQLite format 3' -and $buf[15] -eq 0)
    } catch { return $false }
}

function Find-Databases {
    <# Every *.sqlite / *.sqlite3 / *.db below the roots (directory walk that never enters excluded folders or
       junctions). IsSqlite = the file starts with the SQLite header; other files of these names are copied as files. #>
    $out = @()
    foreach ($root in @(Get-DbRoots)) {
        if (-not (Test-Path -LiteralPath $root.Path -PathType Container)) { continue }
        $xdPaths = @($root.Exclude | Where-Object { $_ -match '^[A-Za-z]:\\' })
        $xdNames = @($root.Exclude | Where-Object { $_ -notmatch '^[A-Za-z]:\\' })
        $stack = New-Object System.Collections.Generic.Stack[string]
        $stack.Push($root.Path)
        while ($stack.Count -gt 0) {
            $di = New-Object System.IO.DirectoryInfo($stack.Pop())
            try { $subs = @($di.GetDirectories()); $files = @($di.GetFiles()) } catch { continue }
            foreach ($f in $files) {
                if (([int]$f.Attributes -band [int][System.IO.FileAttributes]::ReparsePoint) -ne 0) { continue }  # a link could name any file
                if ($f.Name -match '(?i)\.(sqlite|sqlite3|db)$') { $out += [pscustomobject]@{ Label = $root.Label; Root = $root.Path; File = $f; IsSqlite = (Test-SqliteHeader $f.FullName) } }
            }
            foreach ($s in $subs) {
                if (($s.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { continue }
                if ($xdNames -contains $s.Name) { continue }
                if (@($xdPaths | Where-Object { $_ -ieq $s.FullName }).Count) { continue }
                $stack.Push($s.FullName)
            }
        }
    }
    return $out
}

function Get-DbSignature {
    <# Change detector: size + write time of the database and its WAL (the -shm changes on every read). #>
    param([string]$Path)
    $parts = @()
    foreach ($p in @($Path, ($Path + '-wal'))) {
        if (Test-Path -LiteralPath $p) { $i = Get-Item -LiteralPath $p -Force; $parts += ('{0}:{1}' -f $i.Length, $i.LastWriteTimeUtc.Ticks) } else { $parts += '-' }
    }
    return ($parts -join '|')
}

function Copy-SharedFile {
    <# Copy a file that another process may hold open for writing (SQLite shares read/write/delete). #>
    param([string]$From, [string]$To)
    $in = [System.IO.File]::Open($From, 'Open', 'Read', ([System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete))
    try {
        $out = [System.IO.File]::Open($To, 'Create', 'Write', 'None')
        try { $in.CopyTo($out) } finally { $out.Dispose() }
    } finally { $in.Dispose() }
}

function Save-DbByCopy {
    <# Database + -wal + -shm together, repeated until the sources did not change while being copied. #>
    param([string]$From, [string]$ToDir)
    $names = @('', '-wal', '-shm')
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        $before = @($names | ForEach-Object { $p = $From + $_; if (Test-Path -LiteralPath $p) { $i = Get-Item -LiteralPath $p -Force; "$($i.Length):$($i.LastWriteTimeUtc.Ticks)" } else { '-' } })
        $bytes = [int64]0
        foreach ($n in $names) {
            $p = $From + $n
            if (Test-Path -LiteralPath $p) { $t = Join-Path $ToDir ((Split-Path -Leaf $From) + $n); Copy-SharedFile $p $t; $bytes += (Get-Item -LiteralPath $t -Force).Length }
        }
        $after = @($names | ForEach-Object { $p = $From + $_; if (Test-Path -LiteralPath $p) { $i = Get-Item -LiteralPath $p -Force; "$($i.Length):$($i.LastWriteTimeUtc.Ticks)" } else { '-' } })
        if (($before -join '|') -eq ($after -join '|')) { return [pscustomobject]@{ Consistent = $true; Attempts = $attempt; Bytes = $bytes } }
        Start-Sleep -Seconds 2
    }
    return [pscustomobject]@{ Consistent = $false; Attempts = 3; Bytes = $bytes }
}

function Sync-Databases {
    $res = [ordered]@{ ok = $true; method = $(if ($script:Python) { 'sqlite backup API (' + $script:Python + ')' } else { 'file copy with -wal/-shm' }); found = 0; saved = @(); unchanged = 0; failed = 0 }
    $stateFile = Join-Path $script:P.Logs 'db_state.json'
    $state = @{}
    if (Test-Path -LiteralPath $stateFile) {
        try { $o = Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json; foreach ($p in $o.PSObject.Properties) { $state[$p.Name] = [string]$p.Value } } catch { }
    }
    $dbs = @(Find-Databases)
    $res.found = $dbs.Count
    $dayDir = Join-Path $script:P.Db ((Get-Date).ToString('yyyy-MM-dd') + '\' + (Get-Date).ToString('HHmmss'))
    foreach ($db in $dbs) {
        $src = $db.File.FullName
        $sig = Get-DbSignature $src
        if ($state.ContainsKey($src) -and $state[$src] -eq $sig) { $res.unchanged++; continue }
        $rel = $src.Substring($db.Root.Length + 1)
        $dest = Join-Path (Join-Path $dayDir $db.Label) $rel
        $dd = Split-Path -Parent $dest
        if (-not (Test-Path -LiteralPath $dd)) { New-Item -ItemType Directory -Path $dd -Force | Out-Null }
        $entry = [ordered]@{ source = $src; dest = $dest; method = ''; ok = $false; bytes = 0; detail = '' }
        try {
            if ($script:Python -and $db.IsSqlite) {
                $entry.method = 'backup-api'
                $r = Invoke-Native $script:Python @('-I', '-S', '-B', '-c', $script:BackupCode, $src, $dest) 1800
                $last = @(($r.StdOut -split "`r?`n") | Where-Object { $_.Trim() }) | Select-Object -Last 1
                if ($r.ExitCode -ne 0 -or -not $last) { throw "python backup exit $($r.ExitCode): $($r.StdErr.Trim())" }
                $j = $last | ConvertFrom-Json
                $entry.bytes = [int64]$j.bytes; $entry.detail = "quick_check=$($j.quick_check), pages=$($j.pages), idle=$($j.idle), unchanged_during_copy=$($j.stable)"
                $entry.ok = [bool]$j.ok
            } else {
                $entry.method = 'file-copy'
                $c = Save-DbByCopy $src $dd
                $entry.bytes = $c.Bytes; $entry.detail = "consistent=$($c.Consistent), attempts=$($c.Attempts)"
                $entry.ok = $true
                if (-not $c.Consistent) { $script:Problems.Add("database $src kept changing during the copy; the snapshot may be inconsistent") }
            }
        } catch { $entry.detail = $_.Exception.Message }
        if ($entry.ok) { $state[$src] = $sig } else { $res.failed++; $res.ok = $false }
        $res.saved += [pscustomobject]$entry
        if ($script:ChangedLog) {
            $line = ((Get-Date).ToString('s'), 'database', $entry.method, $entry.bytes, $src, $entry.detail) -join "`t"
            try { [System.IO.File]::AppendAllText($script:ChangedLog, $line + "`r`n", $script:Utf8) } catch { }
        }
    }
    $o = New-Object psobject
    foreach ($k in $state.Keys) { Add-Member -InputObject $o -NotePropertyName $k -NotePropertyValue $state[$k] }
    [System.IO.File]::WriteAllText($stateFile, (ConvertTo-Json -InputObject $o -Depth 3), $script:Utf8)
    if (-not $res.ok) { throw ("{0} database snapshot(s) failed: {1}" -f $res.failed, ((@($res.saved | Where-Object { -not $_.ok } | ForEach-Object { "$($_.source): $($_.detail)" })) -join '; ')) }
    return $res
}

# ------------------------------------------------------------------------------------------------ retention

function Get-ExpiredFolders {
    <# Dated folders (yyyy-MM-dd) directly under $Dir that are older than $Days, never one of the $MinKeep newest. #>
    param([string]$Dir, [int]$Days, [int]$MinKeep = 7)
    if (-not (Test-Path -LiteralPath $Dir)) { return @() }
    $dated = @(Get-ChildItem -LiteralPath $Dir -Directory -Force | Where-Object { $_.Name -match '^\d{4}-\d{2}-\d{2}$' } | Sort-Object Name -Descending)
    $cut = (Get-Date).Date.AddDays(-$Days)
    $out = @()
    for ($i = $MinKeep; $i -lt $dated.Count; $i++) {
        $d = [datetime]::ParseExact($dated[$i].Name, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
        if ($d -lt $cut) { $out += $dated[$i] }
    }
    return $out
}

function Get-RetentionPlan {
    <# Folders retention may thin out: database snapshots (-KeepDays) and, only when -SupersededKeepDays is given,
       previous file versions. Everything else in the vault is kept forever. #>
    param([switch]$All)
    $plan = @()
    if ($All -or $script:RunSteps -contains 'db') { $plan += [pscustomobject]@{ Dir = $script:P.Db; Days = $KeepDays } }
    if ($SupersededKeepDays -gt 0 -and ($All -or $script:RunSteps -contains 'files')) { $plan += [pscustomobject]@{ Dir = $script:P.Superseded; Days = $SupersededKeepDays } }
    return $plan
}

function Invoke-Retention {
    param([switch]$All)
    $res = [ordered]@{ ok = $true; removed = @() }
    foreach ($entry in @(Get-RetentionPlan -All:$All)) {
        $dir = $entry.Dir
        foreach ($f in @(Get-ExpiredFolders $dir $entry.Days)) {
            # only a dated folder directly inside the vault's db\ or files\superseded\ is ever removed
            if ($f.Parent.FullName.TrimEnd('\') -ne $dir.TrimEnd('\') -or -not $f.FullName.StartsWith($VaultRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { continue }
            Remove-Item -LiteralPath $f.FullName -Recurse -Force
            $res.removed += $f.FullName
            Write-Log 'INFO' "retention: removed $($f.FullName) (older than $($entry.Days) days)"
        }
    }
    return $res
}

# ================================================================================================ main

$script:RunSteps = @($Steps | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ } | ForEach-Object { $_.ToLowerInvariant() })
$badSteps = @($script:RunSteps | Where-Object { @('git', 'files', 'db') -notcontains $_ })
if ($badSteps.Count -or -not $script:RunSteps.Count) { Say '알 수 없는 단계' "unknown step(s) '$($badSteps -join ',')': use git, files, db" 'ERROR'; exit 32 }
$DataRoot = @($DataRoot | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

$script:ProjectMissing = $null
$script:RefusedRoots = @()
if (-not $SourceRoot) {
    $guess = Split-Path -Parent $PSScriptRoot
    if (Test-Path -LiteralPath (Join-Path $guess '.git') -PathType Container) { $SourceRoot = $guess }
}
if (-not $SourceRoot) {
    Say '원본 프로젝트(.git 이 있는 폴더)를 찾을 수 없습니다. -SourceRoot 를 지정하세요' "project not found (a folder with .git); pass -SourceRoot" 'ERROR'
    exit 32
}
$SourceRoot = [System.IO.Path]::GetFullPath($SourceRoot).TrimEnd('\')
$VaultRoot = [System.IO.Path]::GetFullPath($VaultRoot).TrimEnd('\')
if (($VaultRoot + '\').StartsWith($SourceRoot + '\', [StringComparison]::OrdinalIgnoreCase) -or ($SourceRoot + '\').StartsWith($VaultRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
    Say '보관소와 원본은 서로 안에 있을 수 없습니다' "the vault ($VaultRoot) and the project ($SourceRoot) must not contain each other" 'ERROR'
    exit 32
}

$script:P = [ordered]@{
    Bare = (Join-Path $VaultRoot 'git\posekiosk.git'); Snap = (Join-Path $VaultRoot 'git\snapshot.git')
    Tree = (Join-Path $VaultRoot 'files\working-tree'); DataCopy = (Join-Path $VaultRoot 'files\data-root')
    Superseded = (Join-Path $VaultRoot 'files\superseded'); Db = (Join-Path $VaultRoot 'db')
    Logs = (Join-Path $VaultRoot 'logs'); Tmp = (Join-Path $VaultRoot 'tmp'); Lock = (Join-Path $VaultRoot 'vault_sync.lock')
}
$script:BareFwd = $script:P.Bare.Replace('\', '/')
$script:SnapFwd = $script:P.Snap.Replace('\', '/')
# below the lock file, which an -Apply run holds open exclusively before any git command: no hook can exist there
$script:NoHooks = ($script:P.Lock + '\no-hooks').Replace('\', '/')
# git: no system / global configuration, no prompts, English messages, never a lazy fetch from a promisor remote
$env:GIT_CONFIG_NOSYSTEM = '1'; $env:GIT_CONFIG_GLOBAL = 'NUL'; $env:GIT_TERMINAL_PROMPT = '0'; $env:LC_ALL = 'C'; $env:GIT_NO_LAZY_FETCH = '1'

$who = [Security.Principal.WindowsIdentity]::GetCurrent().Name
Write-Log 'INFO' ('POSEKIOSK vault sync - {0} - run {1} as {2}{3}' -f $(if ($Apply) { 'APPLY' } else { 'DRY RUN (nothing will be written)' }), $script:RunId, $who, $(if ($script:IsSystem) { ' (SYSTEM)' } else { '' }))
Write-Log 'INFO' ("project {0} -> vault {1}; steps {2}; keep database snapshots {3} days, previous file versions {4}" -f $SourceRoot, $VaultRoot, ($script:RunSteps -join ','), $KeepDays, $(if ($SupersededKeepDays -gt 0) { "$SupersededKeepDays days" } else { 'forever' }))

# The project: gone, replaced by a junction, or without .git. Its copies in the vault stay untouched; the data roots are
# still copied. A folder without .git is accepted only if it is the project the vault copied last time (a project that
# lost its .git), so a wrong -SourceRoot can never pull a whole drive into the vault.
$lastSource = $null
try { $lastSource = [string]((Get-Content -LiteralPath (Join-Path $script:P.Logs 'last_run.json') -Raw -Encoding UTF8 | ConvertFrom-Json).source) } catch { }
if (-not (Test-Path -LiteralPath $SourceRoot -PathType Container)) { $script:ProjectMissing = "the project folder $SourceRoot does not exist" }
elseif (Test-ReparsePoint $SourceRoot) { $script:ProjectMissing = "the project folder $SourceRoot is a junction or symbolic link (refused: it could point at any folder)" }
elseif (-not (Test-Path -LiteralPath (Join-Path $SourceRoot '.git') -PathType Container) -and $lastSource -ine $SourceRoot) { $script:ProjectMissing = "$SourceRoot has no .git folder and is not the project this vault copied before (pass the project folder as -SourceRoot)" }
if ($script:ProjectMissing) {
    Say '원본 프로젝트를 복사할 수 없습니다 (보관소의 기존 복사본은 그대로, 데이터 폴더는 계속 복사)' ("project NOT copied: $($script:ProjectMissing). The vault keeps everything it already has; data roots are still copied.") 'ERROR'
    if (-not @(Get-DataRoots).Count) { Say '복사할 것이 없습니다' ("nothing to copy: no data root present either ({0})" -f ($DataRoot -join ', ')) 'ERROR'; exit 32 }
}

# SYSTEM must never run code that a normal user could have changed
if ($script:IsSystem) {
    $w = @(Get-UntrustedWriters $PSScriptRoot) + @(Get-UntrustedWriters $PSCommandPath)
    if ($w.Count) {
        Say 'SYSTEM 실행 거부: 이 스크립트 폴더를 일반 사용자가 바꿀 수 있습니다 (vault_setup.ps1 실행)' ("refusing to run as SYSTEM from a folder non-administrators can modify: $($w -join '; ') - run vault_setup.ps1") 'ERROR'
        exit 32
    }
    if ($Apply -and (Test-Path -LiteralPath $VaultRoot)) {
        $wv = @()
        foreach ($d in @($VaultRoot, (Join-Path $VaultRoot 'git'), $script:P.Bare, $script:P.Snap)) {
            if (Test-Path -LiteralPath $d) { $wv += @(Get-UntrustedWriters $d | ForEach-Object { "${d}: $_" }) }
        }
        if ($wv.Count) { Say 'SYSTEM 실행 거부: 보관소가 보호되어 있지 않습니다' ("refusing to write an unprotected vault as SYSTEM: $($wv -join '; ') - run vault_setup.ps1") 'ERROR'; exit 32 }
    }
}

$script:Git = $null; $script:GitNotes = @(); $script:Python = $null
if ($script:RunSteps -contains 'git') {
    $t = Resolve-Tool 'git'; $script:Git = $t.Path; $script:GitNotes = $t.Notes
    foreach ($n in $t.Notes) { Write-Log 'WARN' $n }
    Write-Log 'INFO' ('git: ' + $(if ($script:Git) { $script:Git } else { 'NONE USABLE' }))
}
if ($script:RunSteps -contains 'db') {
    $t = Resolve-Tool 'python'; $script:Python = $t.Path
    foreach ($n in $t.Notes) { Write-Log 'WARN' $n }
    Write-Log 'INFO' ('database method: ' + $(if ($script:Python) { "SQLite backup API via $($script:Python)" } else { 'copy of the database with its -wal/-shm (no PSF-signed interpreter usable here)' }))
}

function Get-FreeGb { return [math]::Round((New-Object System.IO.DriveInfo([System.IO.Path]::GetPathRoot($VaultRoot))).AvailableFreeSpace / 1GB, 1) }
$freeGb = Get-FreeGb
Write-Log 'INFO' ("free space on {0}: {1} GB (minimum {2} GB)" -f [System.IO.Path]::GetPathRoot($VaultRoot), $freeGb, $MinFreeGB)

# ------------------------------------------------------------------------------------------------ dry run
if (-not $Apply) {
    if ($freeGb -lt $MinFreeGB) { Say '디스크 여유 공간 부족: 실제 실행은 보관 기간 정리 후에도 부족하면 멈춥니다' ("below the minimum free space: -Apply would first apply retention and copy nothing if that is not enough") 'WARN' }
    if ($script:ProjectMissing) { Write-Log 'WARN' "project skipped: $($script:ProjectMissing)" }
    foreach ($r in $script:RefusedRoots) { Write-Log 'WARN' "data root refused (junction / symbolic link): $r" }
    if ($script:RunSteps -contains 'git' -and -not $script:ProjectMissing -and (Test-Path -LiteralPath (Join-Path $SourceRoot '.git') -PathType Container)) {
        $live = Get-GitDirRefs (Join-Path $SourceRoot '.git')
        $vault = if (Test-Path -LiteralPath (Join-Path $script:P.Bare 'HEAD')) { Get-GitDirRefs $script:P.Bare } else { @{} }
        $heads = @($live.Keys | Where-Object { $_ -like 'refs/heads/*' })
        $new = @($live.Keys | Where-Object { $_ -match '^refs/(heads|tags)/' -and -not $vault.ContainsKey($_) })
        $moved = @($live.Keys | Where-Object { $_ -match '^refs/(heads|tags)/' -and $vault.ContainsKey($_) -and $vault[$_] -ne $live[$_] })
        $kept = @($vault.Keys | Where-Object { $_ -match '^refs/(heads|tags)/' -and -not $live.ContainsKey($_) })
        Say 'git: 모든 브랜치와 태그를 가져옵니다(강제 갱신, 삭제 없음)' ("git: project has {0} branch(es), {1} tag(s); vault repository {2}; would add {3}, update {4}, keep {5} deleted at source" -f $heads.Count, @($live.Keys | Where-Object { $_ -like 'refs/tags/*' }).Count, $(if ($vault.Count) { 'exists' } else { 'would be created' }), $new.Count, $moved.Count, $kept.Count)
        foreach ($h in ($heads | Sort-Object)) { Write-Log 'INFO' ("  {0} {1}" -f $live[$h].Substring(0, 9), $h) }
    }
    if ($script:RunSteps -contains 'files') {
        $trees = @()
        if (-not $script:ProjectMissing) { $trees += [pscustomobject]@{ Label = 'working-tree'; From = $SourceRoot; To = $script:P.Tree; Xd = (Get-TreeExcludes) } }
        foreach ($d in @(Get-DataRoots)) { $trees += [pscustomobject]@{ Label = $d.Label; From = $d.Path; To = (Join-Path $script:P.DataCopy $d.Label); Xd = (Get-DataRootExcludes $d.Path) } }
        foreach ($t in $trees) {
            $r = Invoke-Native (Get-Robocopy) (@($t.From, $t.To) + (Get-TreeOptions $t.Xd) + @('/L', '/R:0', '/W:0', '/NP', '/NFL', '/NDL', '/NJH', '/BYTES')) 3600
            $s = Get-RobocopySummary $r.StdOut
            Say "파일: $($t.Label) 복사 예정" ("files: {0} -> {1}: would copy {2} of {3} file(s), {4} (vault copies that would be overwritten are kept in superseded\)" -f $t.From, $t.To, $s.FilesCopied, $s.FilesTotal, (Format-Bytes $s.BytesCopied))
        }
        if (-not @(Get-DataRoots).Count) { Write-Log 'INFO' ("files: no data root present ({0})" -f ($DataRoot -join ', ')) }
    }
    if ($script:RunSteps -contains 'db') {
        $dbs = @(Find-Databases)
        Say "데이터베이스: $($dbs.Count)개" ("databases: {0} found under {1}" -f $dbs.Count, ((@(Get-DbRoots) | ForEach-Object { $_.Path }) -join ', '))
        foreach ($d in $dbs) { Write-Log 'INFO' ("  {0} ({1})" -f $d.File.FullName, (Format-Bytes $d.File.Length)) }
    }
    foreach ($entry in @(Get-RetentionPlan)) {
        foreach ($f in @(Get-ExpiredFolders $entry.Dir $entry.Days)) { Write-Log 'INFO' "retention would remove $($f.FullName)" }
    }
    Say '모의 실행: 아무것도 쓰지 않았습니다. 실제 실행은 -Apply' 'DRY RUN: nothing was written. Re-run with -Apply to copy.'
    exit 0
}

# ------------------------------------------------------------------------------------------------ apply
try {
    foreach ($d in @($VaultRoot, $script:P.Logs, $script:P.Tmp)) { if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null } }
} catch {
    Say '보관소 폴더를 만들 수 없습니다' ("cannot create the vault folders: $($_.Exception.Message)") 'ERROR'
    exit 32
}
$lock = $null
try {
    $lock = [System.IO.File]::Open($script:P.Lock, 'OpenOrCreate', 'ReadWrite', 'None')
} catch {
    $base = $_.Exception.GetBaseException()
    if ($base -is [System.UnauthorizedAccessException]) {
        Say '보관소에 쓸 권한이 없습니다 (보호됨: 관리자/SYSTEM 작업만 씀)' "the vault is not writable for $who (protected vault: only the SYSTEM task / administrators write): $($base.Message)" 'ERROR'
        exit 32
    }
    Say '다른 보관소 동기화가 실행 중입니다' "another vault_sync run holds $($script:P.Lock); nothing done" 'WARN'
    exit 16
}

$exitCode = 0
$summary = [ordered]@{ run_id = $script:RunId; started = $script:Started.ToString('o'); finished = $null; seconds = 0; user = $who; system = $script:IsSystem
    source = $SourceRoot; vault = $VaultRoot; steps = [ordered]@{}; retention = $null; sizes = [ordered]@{}; free_gb = 0; problems = @(); exit_code = 0 }
try {
    $info = [System.Text.Encoding]::ASCII.GetBytes(("pid {0} since {1}`r`n" -f $PID, $script:Started.ToString('s')))
    $lock.SetLength(0); $lock.Write($info, 0, $info.Length); $lock.Flush()
    $script:LogFile = Join-Path $script:P.Logs ('vault_sync_' + $script:Started.ToString('yyyy-MM') + '.log')
    $script:ChangedLog = Join-Path $script:P.Logs ('changed_' + $script:Started.ToString('yyyy-MM-dd') + '.log')
    Write-Log 'INFO' ("=== run {0} start (as {1}; git {2}; python {3})" -f $script:RunId, $who, $script:Git, $script:Python)
    if ($script:ProjectMissing) {
        $exitCode = $exitCode -bor 32
        $script:Problems.Add("project not copied: $($script:ProjectMissing)")
    }

    # nearly full disk: thin out what retention allows first (old database snapshots), then give up rather than fill
    # the system drive; nothing else is ever removed to make room
    $skipSteps = $false
    if ($freeGb -lt $MinFreeGB) {
        Say '디스크 여유 공간 부족: 보관 기간이 지난 DB 스냅숏을 먼저 정리합니다' ("only $freeGb GB free (minimum $MinFreeGB GB): applying retention first") 'WARN'
        try { $summary.retention = Invoke-Retention -All } catch { $script:Problems.Add("retention: $($_.Exception.Message)") }
        $freeGb = Get-FreeGb
        if ($freeGb -lt $MinFreeGB) {
            Say '디스크 여유 공간이 부족해서 이번에는 복사하지 않습니다' ("still only $freeGb GB free (minimum $MinFreeGB GB): nothing copied this run; free disk space (the vault itself is never thinned beyond its retention)") 'ERROR'
            $exitCode = $exitCode -bor 32; $skipSteps = $true
        }
    }

    $bits = @{ git = 1; files = 2; db = 4 }
    foreach ($step in @('git', 'files', 'db')) {
        if ($skipSteps -or $script:RunSteps -notcontains $step) { continue }
        if ($step -eq 'git' -and $script:ProjectMissing) { $summary.steps[$step] = [ordered]@{ ok = $false; seconds = 0; error = "skipped: $($script:ProjectMissing)"; detail = $null }; continue }
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $r = [ordered]@{ ok = $false; seconds = 0; error = $null; detail = $null }
        try {
            $r.detail = switch ($step) { 'git' { Sync-Git } 'files' { Sync-Files } 'db' { Sync-Databases } }
            $r.ok = $true
        } catch {
            $r.error = $_.Exception.Message
            $exitCode = $exitCode -bor $bits[$step]
        }
        $r.seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1)
        $summary.steps[$step] = $r
        if ($r.ok) {
            switch ($step) {
                'git' {
                    $g = $r.detail
                    Say "git: 완료 ($($r.seconds)초)" ("git: {0} branch(es), {1} tag(s), {2} extra ref(s) in the vault; {3} ref update(s); {4} kept although deleted at source; {5} stale snapshot ref(s) corrected; fsck {6}; repository {7} ({8} s)" -f $g.heads, $g.tags, $g.other_refs, @($g.updated).Count, $g.kept_deleted_at_source, $g.stale_refs_corrected, $g.fsck, (Format-Bytes $g.bytes_after), $r.seconds)
                    foreach ($u in @($g.updated)) { Write-Log 'INFO' "  $u" }
                }
                'files' {
                    foreach ($t in $r.detail.trees) {
                        Say "파일: $($t.label) 완료" ("files: {0}: {1} copied ({2}) of {3} seen, {4} superseded copies kept ({5}), {6} rewritten with the same content, robocopy exit {7}" -f $t.label, $t.files_copied, (Format-Bytes $t.bytes_copied), $t.files_seen, $t.superseded_files, (Format-Bytes $t.superseded_bytes), $t.same_content, $t.robocopy_exit)
                    }
                    Write-Log 'INFO' ("files: {0} s" -f $r.seconds)
                }
                'db' {
                    $d = $r.detail
                    Say "데이터베이스: 완료" ("databases: {0} found, {1} saved, {2} unchanged; method {3} ({4} s)" -f $d.found, @($d.saved).Count, $d.unchanged, $d.method, $r.seconds)
                    foreach ($s in @($d.saved)) { Write-Log 'INFO' ("  {0} -> {1} [{2}, {3}, {4}]" -f $s.source, $s.dest, $s.method, (Format-Bytes $s.bytes), $s.detail) }
                }
            }
        } else {
            Say "$step 단계 실패" ("$step step FAILED after $($r.seconds) s: $($r.error)") 'ERROR'
        }
    }

    if (-not $skipSteps) {
        try { $summary.retention = Invoke-Retention }
        catch { $exitCode = $exitCode -bor 8; $script:Problems.Add("retention: $($_.Exception.Message)") }
    }

    foreach ($k in @('Bare', 'Snap', 'Tree', 'DataCopy', 'Superseded', 'Db', 'Logs')) {
        $s = Get-TreeStats $script:P[$k]
        $summary.sizes[$k.ToLowerInvariant()] = [ordered]@{ files = $s.Files; bytes = $s.Bytes }
    }
    $total = [int64]0; foreach ($v in $summary.sizes.Values) { $total += $v.bytes }
    $summary.sizes['total_bytes'] = $total
    $summary.free_gb = [math]::Round((New-Object System.IO.DriveInfo([System.IO.Path]::GetPathRoot($VaultRoot))).AvailableFreeSpace / 1GB, 1)
    Write-Log 'INFO' ("sizes: git {0}, snapshot {1}, working tree {2}, data root {3}, superseded {4}, databases {5}; total {6}; free {7} GB" -f (Format-Bytes $summary.sizes.bare.bytes), (Format-Bytes $summary.sizes.snap.bytes), (Format-Bytes $summary.sizes.tree.bytes), (Format-Bytes $summary.sizes.datacopy.bytes), (Format-Bytes $summary.sizes.superseded.bytes), (Format-Bytes $summary.sizes.db.bytes), (Format-Bytes $total), $summary.free_gb)
} catch {
    $exitCode = $exitCode -bor 8
    $script:Problems.Add("unexpected: $($_.Exception.Message)")
} finally {
    # (not "$p": variable names ignore case, and at script level $p IS $script:P, the path table used just below)
    if ($script:Problems.Count) { $exitCode = $exitCode -bor 8; foreach ($problem in $script:Problems) { Write-Log 'WARN' $problem } }
    $summary.problems = @($script:Problems)
    $summary.exit_code = $exitCode
    $summary.finished = (Get-Date).ToString('o')
    $summary.seconds = [math]::Round(((Get-Date) - $script:Started).TotalSeconds, 1)
    try { [System.IO.File]::WriteAllText((Join-Path $script:P.Logs 'last_run.json'), (ConvertTo-Json -InputObject $summary -Depth 8), $script:Utf8) } catch { $exitCode = $exitCode -bor 8 }
    if ($exitCode -eq 0) { Say "보관소 동기화 완료 ($($summary.seconds)초)" "vault sync finished OK in $($summary.seconds) s (exit 0)" }
    else { Say "보관소 동기화 문제 있음 (종료 코드 $exitCode)" "vault sync finished with problems in $($summary.seconds) s (exit $exitCode; bits: 1 git, 2 files, 4 databases, 8 verification/retention/log, 32 project missing / disk full)" 'WARN' }
    if ($lock) { $lock.Dispose() }
}
exit $exitCode
