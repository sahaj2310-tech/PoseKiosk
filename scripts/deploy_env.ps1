#requires -Version 5.1
<#
.SYNOPSIS
    Build the delivered POSEKIOSK runtime environment under a target folder (default C:\POSEKIOSK) - DRY RUN by default.

.DESCRIPTION
    Steps with -Apply (each one is reported; the first failure stops the run):
      1. check the base interpreter: python.org CPython 3.13.x, python.exe and python3xx.dll Authenticode-signed by
         the Python Software Foundation, and NOT inside a user profile (the kiosk account could not read it; install
         python.org 3.13 "for all users", e.g. C:\Program Files\Python313 - R6 3.9a);
      2. create a fresh venv <Target>\.venv (an existing one is renamed to .venv.old-<time> with -Force, never deleted);
      3. pip install --no-deps --only-binary=:all: -r requirements-runtime.txt (pinned allow-list; -WheelHouse for
         an offline install with --isolated --no-index --find-links, verbose pip log in deploy\pip_install.log) and
         verify that exactly the allow-listed distributions are present;
      4. delete the GPL-only / unused Qt binaries, QML directories and plugins listed in config\kiosk_provisioning.json
         (R7 2.2, L1 5.4) and the unused pip console-script launchers; write deploy\removed_files.json (+ .csv) with
         path, size, SHA-256 and signer of everything removed;
      5. OpenVINO telemetry: verify openvino_telemetry is NOT installed and write the documented opt-out consent file
         (%LOCALAPPDATA%\Intel Corporation\openvino_telemetry = "0") for the deploying user;
      6. copy the application from the allow-list (posekiosk, config, library, models\ov, scripts, docs) and precompile it;
      7. licences: every licence file of the installed distributions, CPython LICENSE.txt, the font licences, the
         LGPL/GPL texts from -LicenceTextsDir (reported MISSING otherwise) and a generated THIRD_PARTY_NOTICES.txt;
      8. Get-AuthenticodeSignature on every .dll/.pyd/.exe of the venv and the base interpreter:
         deploy\signatures.csv and deploy\unsigned_binaries.txt = exactly what Smart App Control must trust by
         reputation (or what POSEKIOSK must sign, R6 3.7);
      9. deploy\deploy_report.json.

    Without -Apply: prints the plan, checks the base interpreter and requirements, previews the Qt removal list
    against the development venv, and (with -PreviewSignatures) the unsigned set; writes nothing.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\deploy_env.ps1
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\deploy_env.ps1 -BasePython "C:\Program Files\Python313\python.exe" -LicenceTextsDir D:\licences -Apply
#>
[CmdletBinding()]
param(
    [string]$Target = 'C:\POSEKIOSK',
    [string]$BasePython,
    [string]$Requirements,
    [string]$SourceRoot,
    [string]$WheelHouse,
    [string]$LicenceTextsDir,
    [string]$ConfigPath,
    [switch]$Apply,
    [switch]$Force,
    [switch]$AllowUserProfilePython,
    [switch]$KeepPip,
    [switch]$SkipAppCopy,
    [switch]$PreviewSignatures
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'kiosk_common.psm1') -Force -DisableNameChecking

if (-not $SourceRoot) { $SourceRoot = Split-Path -Parent $PSScriptRoot }
if (-not $Requirements) { $Requirements = Join-Path $SourceRoot 'requirements-runtime.txt' }
$Target = $Target.TrimEnd('\')
$config = Read-PosekioskConfig $ConfigPath
$deploy = $config.deploy
$signerPattern = [string]$config.preflight.psf_signer_pattern
$venv = Join-Path $Target '.venv'
$sitePackages = Join-Path $venv 'Lib\site-packages'
$reportDir = Join-Path $Target 'deploy'
$stamp = (Get-Date).ToString('yyyyMMddTHHmmss')

function Write-Step([string]$Text) { Write-Host ''; Write-Host ('== ' + $Text) }
function Fail([string]$Text) { Write-Host "FAILED: $Text"; exit 1 }

function Get-NormalizedName([string]$Name) { return ($Name.ToLowerInvariant() -replace '[-_.]+', '-') }

function Read-Requirements([string]$Path) {
    $list = @()
    foreach ($raw in [System.IO.File]::ReadAllLines($Path)) {
        $line = ($raw -replace '#.*$', '').Trim()
        if (-not $line) { continue }
        if ($line -notmatch '^([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.+!-]+)$') { throw "requirements line is not 'name==version': $raw" }
        $list += [pscustomobject]@{ Name = $Matches[1]; Norm = (Get-NormalizedName $Matches[1]); Version = $Matches[2] }
    }
    return $list
}

function Find-BasePython {
    $candidates = @()
    if ($BasePython) { $candidates += $BasePython }
    else {
        $candidates += (Join-Path $env:ProgramFiles 'Python313\python.exe')
        $candidates += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe')
    }
    foreach ($c in $candidates) { if (Test-Path -LiteralPath $c) { return (Resolve-Path -LiteralPath $c).Path } }
    return $null
}

function Get-QtRemovalList([string]$PySideDir) {
    <# Expand the qt_remove patterns against a PySide6 folder: @{ Path; Reason; IsDir } #>
    $out = @()
    if (-not (Test-Path -LiteralPath $PySideDir)) { return $out }
    foreach ($group in @($deploy.qt_remove)) {
        foreach ($pat in @($group.patterns)) {
            $rel = [string]$pat
            $parent = Join-Path $PySideDir (Split-Path -Parent $rel)
            $leaf = Split-Path -Leaf $rel
            if (-not (Test-Path -LiteralPath $parent)) { continue }
            foreach ($m in @(Get-ChildItem -LiteralPath $parent -Filter $leaf -Force -ErrorAction SilentlyContinue)) {
                $out += [pscustomobject]@{ Path = $m.FullName; Reason = [string]$group.reason; IsDir = $m.PSIsContainer }
            }
        }
    }
    # unique by path
    $seen = @{}; $uniq = @()
    foreach ($o in $out) { if (-not $seen.ContainsKey($o.Path)) { $seen[$o.Path] = $true; $uniq += $o } }
    return $uniq
}

function Get-ScriptsRemovalList([string]$ScriptsDir) {
    $keep = @($deploy.venv_scripts_keep)
    $out = @()
    if (-not (Test-Path -LiteralPath $ScriptsDir)) { return $out }
    foreach ($f in @(Get-ChildItem -LiteralPath $ScriptsDir -File -Force)) {
        if ($keep -notcontains $f.Name) { $out += [pscustomobject]@{ Path = $f.FullName; Reason = 'pip console-script launcher, unused by the kiosk (unsigned)'; IsDir = $false } }
    }
    return $out
}

function Get-NativeFiles([string[]]$Roots) {
    $files = @()
    foreach ($r in $Roots) {
        if (-not (Test-Path -LiteralPath $r)) { continue }
        # (-Include is ignored together with -LiteralPath in Windows PowerShell 5.1: filter by extension instead)
        $files += @(Get-ChildItem -LiteralPath $r -Recurse -File -Force -ErrorAction SilentlyContinue | Where-Object { $_.Extension -match '^\.(dll|pyd|exe)$' })
    }
    return $files
}

function Get-PackageOf([string]$Path) {
    $sp = $sitePackages + '\'
    if ($Path.StartsWith($sp, [StringComparison]::OrdinalIgnoreCase)) { return ($Path.Substring($sp.Length) -split '\\')[0] }
    if ($Path.StartsWith($venv + '\', [StringComparison]::OrdinalIgnoreCase)) { return 'venv' }
    return 'interpreter'
}

function Get-SignatureTable([System.IO.FileInfo[]]$Files) {
    $rows = @()
    foreach ($f in $Files) {
        $s = Get-PosekioskSignature $f.FullName
        $rows += [pscustomobject]@{ Package = (Get-PackageOf $f.FullName); Path = $f.FullName; Bytes = $f.Length; Status = $s.Status; Signer = $s.Signer }
    }
    return $rows
}

# ---------------------------------------------------------------------------------------------- plan / checks
Write-Host ("POSEKIOSK runtime environment - {0}" -f $(if ($Apply) { 'APPLY' } else { 'DRY RUN (nothing will be written)' }))
Write-Host "source $SourceRoot -> target $Target"

Write-Step 'Requirements (allow-list)'
$reqs = @(Read-Requirements $Requirements)
$allowed = @($deploy.allowed_packages | ForEach-Object { Get-NormalizedName $_ })
$bad = @($reqs | Where-Object { $allowed -notcontains $_.Norm })
foreach ($r in $reqs) { Write-Host ("  {0,-22} {1}" -f $r.Name, $r.Version) }
if ($bad.Count) { Fail ("not on the allow-list: " + (($bad | ForEach-Object { $_.Name }) -join ', ')) }
$missingAllowed = @($allowed | Where-Object { @($reqs | ForEach-Object { $_.Norm }) -notcontains $_ })
if ($missingAllowed.Count) { Write-Host ("  note: allow-listed but not requested: " + ($missingAllowed -join ', ')) }

Write-Step 'Base interpreter'
$base = Find-BasePython
if (-not $base) { Fail 'no python.org CPython 3.13 found; pass -BasePython (install it for all users from python.org)' }
$baseHome = Split-Path -Parent $base
$baseVersion = (Get-Item -LiteralPath $base).VersionInfo.ProductVersion
$baseDll = @(Get-ChildItem -LiteralPath $baseHome -Filter 'python3*.dll' | Where-Object { $_.Name -match '^python3\d+\.dll$' })
$sigExe = Get-PosekioskSignature $base
$sigDll = if ($baseDll.Count) { Get-PosekioskSignature $baseDll[0].FullName } else { $null }
$inProfile = $baseHome.StartsWith([Environment]::ExpandEnvironmentVariables('%SystemDrive%\Users\'), [StringComparison]::OrdinalIgnoreCase)
Write-Host "  $base"
Write-Host ("  version {0}; python.exe {1} ({2}); {3} {4} ({5})" -f $baseVersion, $sigExe.Status, $sigExe.Signer, $(if ($sigDll) { Split-Path -Leaf $sigDll.Path } else { 'python3xx.dll' }), $(if ($sigDll) { $sigDll.Status } else { 'MISSING' }), $(if ($sigDll) { $sigDll.Signer } else { '' }))
$baseOk = ($sigExe.Status -eq 'Valid' -and $sigExe.Subject -match $signerPattern -and $sigDll -and $sigDll.Status -eq 'Valid' -and $sigDll.Subject -match $signerPattern)
if (-not [string]$baseVersion -or -not ([string]$baseVersion).StartsWith([string]$deploy.python_version_prefix)) { Write-Host "  PROBLEM: version $baseVersion is not $($deploy.python_version_prefix)x"; $baseOk = $false }
if (-not $baseOk) { Write-Host '  PROBLEM: the base interpreter is not the PSF-signed python.org build' }
if ($inProfile) { Write-Host "  PROBLEM: $baseHome is inside a user profile; the kiosk account cannot read it (install for all users or pass -AllowUserProfilePython for a test build)" }

Write-Step 'Target'
$venvExists = Test-Path -LiteralPath $venv
Write-Host ("  {0} exists: {1}; venv exists: {2}{3}" -f $Target, (Test-Path -LiteralPath $Target), $venvExists, $(if ($venvExists -and $Force) { ' -> will be renamed to .venv.old-' + $stamp } elseif ($venvExists) { ' -> refused without -Force' } else { '' }))

Write-Step 'Qt removal (preview against the development venv)'
$devPySide = Join-Path $SourceRoot '.venv\Lib\site-packages\PySide6'
$preview = @(Get-QtRemovalList $devPySide)
$preview | Group-Object Reason | ForEach-Object { Write-Host ("  {0,4} item(s): {1}" -f $_.Count, $_.Name) }
$scriptsPreview = @(Get-ScriptsRemovalList (Join-Path $SourceRoot '.venv\Scripts'))
Write-Host ("  plus pip console-script launchers in .venv\Scripts (dev venv has {0}, incl. tools not in the runtime set)" -f $scriptsPreview.Count)

Write-Step 'Application copy'
foreach ($c in @($deploy.app_copy)) {
    $src = Join-Path $SourceRoot ([string]$c.from)
    $exists = Test-Path -LiteralPath $src
    $opt = [bool](Get-PosekioskProp $c 'optional' $false)
    Write-Host ("  {0,-26} {1}" -f $c.from, $(if ($exists) { 'present' } elseif ($opt) { 'absent (optional)' } else { 'MISSING' }))
}

Write-Step 'Licence texts'
foreach ($n in @($deploy.licence_texts_required)) {
    $found = $false
    if ($LicenceTextsDir -and (Test-Path -LiteralPath $LicenceTextsDir)) { $found = @(Get-ChildItem -LiteralPath $LicenceTextsDir -File -Filter "$n*").Count -gt 0 }
    Write-Host ("  {0,-10} {1}" -f $n, $(if ($found) { 'found' } else { 'MISSING (pass -LicenceTextsDir with ' + $n + '.txt)' }))
}

if ($PreviewSignatures) {
    Write-Step 'Unsigned binaries (preview: development venv, runtime packages only, after Qt removal)'
    $roots = @('numpy', 'numpy.libs', 'openvino', 'PySide6', 'shiboken6', 'comtypes') | ForEach-Object { Join-Path $SourceRoot ".venv\Lib\site-packages\$_" }
    $remove = @{}; foreach ($p in $preview) { $remove[$p.Path] = $true }
    $files = @(Get-NativeFiles $roots | Where-Object { $f = $_.FullName; -not @($remove.Keys | Where-Object { $f -eq $_ -or $f.StartsWith($_ + '\') }).Count })
    $sitePackages = Join-Path $SourceRoot '.venv\Lib\site-packages'
    $table = @(Get-SignatureTable $files)
    $table | Group-Object Package | ForEach-Object {
        $u = @($_.Group | Where-Object { $_.Status -ne 'Valid' }).Count
        Write-Host ("  {0,-12} {1,4} native files, {2,4} not validly signed" -f $_.Name, $_.Count, $u)
    }
    foreach ($r in @($table | Where-Object { $_.Status -ne 'Valid' })) { Write-Host ("    {0}  {1}" -f $r.Status, $r.Path.Substring($sitePackages.Length + 1)) }
    $sitePackages = Join-Path $venv 'Lib\site-packages'
}

if (-not $Apply) {
    Write-Host ''
    Write-Host 'DRY RUN: nothing was written. Re-run with -Apply to build the environment.'
    if (-not $baseOk -or ($inProfile -and -not $AllowUserProfilePython)) { Write-Host '-Apply would be REFUSED: fix the base interpreter first.' }
    exit 0
}

# ---------------------------------------------------------------------------------------------- apply
if (-not $baseOk) { Fail 'base interpreter check failed (see above)' }
if ($inProfile -and -not $AllowUserProfilePython) { Fail "base interpreter inside a user profile: $baseHome" }
if ($venvExists -and -not $Force) { Fail "$venv exists; pass -Force to rename it and build a fresh one" }

New-Item -ItemType Directory -Path $reportDir -Force | Out-Null
$report = [ordered]@{ started = (Get-Date).ToString('o'); computer = $env:COMPUTERNAME; target = $Target; base_python = $base; base_version = $baseVersion }

Write-Step '1-2. venv'
if ($venvExists) { Rename-Item -LiteralPath $venv -NewName (".venv.old-" + $stamp); Write-Host "  previous venv renamed to .venv.old-$stamp" }
$r = Invoke-PosekioskProcess $base (ConvertTo-PosekioskArgumentString @('-m', 'venv', $venv)) 600
if ($r.ExitCode -ne 0) { Fail "python -m venv: $($r.StdOut)$($r.StdErr)" }
$py = Join-Path $venv 'Scripts\python.exe'
$vinfo = Get-PosekioskVenvInfo $venv $signerPattern
if (-not $vinfo.launcher_signed) { Fail ('venv launcher not PSF-signed: ' + ($vinfo.problems -join '; ')) }
Write-Host "  created $venv (launcher PSF-signed)"

Write-Step '3. packages'
$pipArgs = @('-m', 'pip', 'install', '--no-deps', '--only-binary=:all:', '--no-cache-dir', '--disable-pip-version-check', '--no-input', '-r', $Requirements)
$pipLog = $null
if ($WheelHouse) {
    # offline: --no-index and only the wheel folder; --isolated ignores pip.ini and PIP_* variables of this PC (a
    # configured find-links URL would otherwise still be contacted); the verbose pip log is kept as evidence
    $pipLog = Join-Path $reportDir 'pip_install.log'
    if (Test-Path -LiteralPath $pipLog) { Remove-Item -LiteralPath $pipLog -Force }
    $pipArgs += @('--isolated', '--no-index', '--find-links', $WheelHouse, '--log', $pipLog)
}
$r = Invoke-PosekioskProcess $py (ConvertTo-PosekioskArgumentString $pipArgs) 3600
Write-Host ($r.StdOut.Trim() -split "`n" | Select-Object -Last 3 | Out-String).Trim()
if ($r.ExitCode -ne 0) { Fail "pip install: $($r.StdErr)" }
if ($pipLog -and (Test-Path -LiteralPath $pipLog)) {
    # pip names the index it skips ("Ignoring indexes: https://pypi.org/simple"): that line is the --no-index proof,
    # not a connection; any other URL or a urllib3 "Starting new HTTP(S) connection" would be one
    $logLines = [System.IO.File]::ReadAllLines($pipLog)
    $netLines = @($logLines | Where-Object { $_ -match '(?i)Starting new HTTPS? connection' -or ($_ -match '(?i)https?://' -and $_ -notmatch 'Ignoring indexes:') })
    $ignored = @($logLines | Where-Object { $_ -match 'Ignoring indexes:' }).Count -gt 0
    $report.pip_offline = [ordered]@{ log = 'deploy\pip_install.log'; no_index = $ignored; network_lines = $netLines.Count }
    Write-Host ("  offline install from {0}: index ignored {1}; network lines in deploy\pip_install.log: {2}" -f $WheelHouse, $ignored, $netLines.Count)
    foreach ($n in @($netLines | Select-Object -First 5)) { Write-Host "    $n" }
}
$dists = @(Get-ChildItem -LiteralPath $sitePackages -Directory -Filter '*.dist-info' | ForEach-Object { if ($_.Name -match '^(.+?)-([^-]+)\.dist-info$') { [pscustomobject]@{ Norm = (Get-NormalizedName $Matches[1]); Version = $Matches[2] } } })
$extra = @($dists | Where-Object { $allowed -notcontains $_.Norm -and $_.Norm -ne 'pip' })
if ($extra.Count) { Fail ('unexpected distributions installed: ' + (($extra | ForEach-Object { $_.Norm }) -join ', ')) }
foreach ($q in $reqs) {
    $d = @($dists | Where-Object { $_.Norm -eq $q.Norm })
    if (-not $d.Count -or $d[0].Version -ne $q.Version) { Fail "$($q.Name)==$($q.Version) not installed as pinned" }
}
$report.packages = @($dists | ForEach-Object { [ordered]@{ name = $_.Norm; version = $_.Version } })
Write-Host '  installed set matches the allow-list'

Write-Step '4. remove GPL-only / unused Qt parts and unused launchers'
$removeList = @(Get-QtRemovalList (Join-Path $sitePackages 'PySide6')) + @(Get-ScriptsRemovalList (Join-Path $venv 'Scripts'))
$manifest = @()
foreach ($item in $removeList) {
    $files = if ($item.IsDir) { @(Get-ChildItem -LiteralPath $item.Path -Recurse -File -Force) } else { @(Get-Item -LiteralPath $item.Path -Force) }
    foreach ($f in $files) {
        $sig = if ($f.Extension -match '^\.(dll|pyd|exe)$') { Get-PosekioskSignature $f.FullName } else { $null }
        $manifest += [pscustomobject][ordered]@{
            path = $f.FullName.Substring($Target.Length + 1); bytes = $f.Length
            sha256 = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash
            signature = $(if ($sig) { $sig.Status } else { '' }); signer = $(if ($sig) { $sig.Signer } else { '' }); reason = $item.Reason
        }
    }
    Remove-Item -LiteralPath $item.Path -Recurse -Force
}
[System.IO.File]::WriteAllText((Join-Path $reportDir 'removed_files.json'), (ConvertTo-Json -InputObject @($manifest) -Depth 4), (New-Object System.Text.UTF8Encoding($false)))
$manifest | Export-Csv -LiteralPath (Join-Path $reportDir 'removed_files.csv') -NoTypeInformation -Encoding UTF8
$report.removed = [ordered]@{ entries = $removeList.Count; files = $manifest.Count; bytes = ($manifest | Measure-Object bytes -Sum).Sum; manifest = 'deploy\removed_files.json' }
Write-Host ("  removed {0} entries ({1} files); manifest deploy\removed_files.json" -f $removeList.Count, $manifest.Count)
if (-not $KeepPip) {
    $r = Invoke-PosekioskProcess $py '-m pip uninstall -y --disable-pip-version-check pip' 600
    Write-Host ("  pip removed from the runtime venv: exit {0}" -f $r.ExitCode)
}

Write-Step '5. OpenVINO telemetry'
if (Test-Path -LiteralPath (Join-Path $sitePackages 'openvino_telemetry')) { Fail 'openvino_telemetry is installed; it must not ship' }
$consentDir = Join-Path $env:LOCALAPPDATA 'Intel Corporation'
New-Item -ItemType Directory -Path $consentDir -Force | Out-Null
[System.IO.File]::WriteAllText((Join-Path $consentDir 'openvino_telemetry'), '0', [System.Text.Encoding]::ASCII)
$report.telemetry = 'openvino_telemetry not installed; opt-out consent file "0" written for the deploying user (format of openvino_telemetry 2025.2.0, opt_in_checker.py)'
Write-Host '  openvino_telemetry absent; opt-out consent file written for this user'

if (-not $SkipAppCopy) {
    Write-Step '6. application'
    foreach ($c in @($deploy.app_copy)) {
        $src = Join-Path $SourceRoot ([string]$c.from)
        if (-not (Test-Path -LiteralPath $src)) { if ([bool](Get-PosekioskProp $c 'optional' $false)) { continue } else { Fail "missing $src" } }
        $dst = Join-Path $Target ([string]$c.from)
        if (Test-Path -LiteralPath $src -PathType Leaf) { Copy-Item -LiteralPath $src -Destination $dst -Force; continue }
        $exDirs = @(Get-PosekioskProp $c 'exclude_dirs' @()); $exFiles = @(Get-PosekioskProp $c 'exclude_files' @())
        foreach ($f in @(Get-ChildItem -LiteralPath $src -Recurse -File -Force)) {
            $rel = $f.FullName.Substring($src.Length + 1)
            $parts = $rel -split '\\'
            if (@($parts[0..([Math]::Max(0, $parts.Count - 2))] | Where-Object { $exDirs -contains $_ }).Count -and $parts.Count -gt 1) { continue }
            $skip = $false; foreach ($pat in $exFiles) { if ($f.Name -like $pat) { $skip = $true } }
            if ($skip) { continue }
            $out = Join-Path $dst $rel
            $od = Split-Path -Parent $out
            if (-not (Test-Path -LiteralPath $od)) { New-Item -ItemType Directory -Path $od -Force | Out-Null }
            Copy-Item -LiteralPath $f.FullName -Destination $out -Force
        }
        Write-Host "  copied $($c.from)"
    }
    $r = Invoke-PosekioskProcess $py (ConvertTo-PosekioskArgumentString @('-m', 'compileall', '-q', '-j', '2', (Join-Path $Target 'posekiosk'))) 1200
    Write-Host ("  compileall exit {0}" -f $r.ExitCode)
}

Write-Step '7. licences and notices'
$licDir = Join-Path $Target 'licenses'
New-Item -ItemType Directory -Path $licDir -Force | Out-Null
$notice = New-Object System.Text.StringBuilder
[void]$notice.AppendLine('PoseKiosk - THIRD-PARTY NOTICES')
[void]$notice.AppendLine("Generated by scripts\deploy_env.ps1 on $((Get-Date).ToString('s')) for $Target. Licence texts: licenses\<component>\.")
[void]$notice.AppendLine('')
[void]$notice.AppendLine('This product uses Qt for Python (PySide6, shiboken6) and Qt 6.12 libraries under the GNU Lesser General Public')
[void]$notice.AppendLine('License version 3 (LGPL-3.0), and FFmpeg (inside Qt Multimedia) under the LGPL version 2.1 or later. They are')
[void]$notice.AppendLine('dynamically linked DLLs in .venv\Lib\site-packages\PySide6 and may be replaced by the owner (a rebuilt DLL must be')
[void]$notice.AppendLine('signed, or Smart App Control on this PC will refuse it). Source code of these libraries: see licenses\SOURCE_OFFER.txt.')
[void]$notice.AppendLine('Portions of this software are copyright (c) The FreeType Project (www.freetype.org). All rights reserved.')
[void]$notice.AppendLine('')
foreach ($di in @(Get-ChildItem -LiteralPath $sitePackages -Directory -Filter '*.dist-info')) {
    $meta = Join-Path $di.FullName 'METADATA'
    $name = $di.Name -replace '\.dist-info$', ''
    $lic = ''; $url = ''
    if (Test-Path -LiteralPath $meta) {
        foreach ($l in [System.IO.File]::ReadAllLines($meta)) {
            if (-not $lic -and $l -match '^License-Expression:\s*(.+)$') { $lic = $Matches[1] }
            if (-not $lic -and $l -match '^License:\s*(.+)$') { $lic = $Matches[1] }
            if (-not $url -and $l -match '^(Home-page|Project-URL):\s*(?:[^,]+,\s*)?(https?://\S+)') { $url = $Matches[2] }
            if ($l -eq '') { break }
        }
    }
    $dest = Join-Path $licDir $name
    $copied = 0
    foreach ($f in @(Get-ChildItem -LiteralPath $di.FullName -Recurse -File | Where-Object { $_.Name -match '(?i)^(licen[cs]e|copying|notice|authors)|third-party|LicenseRef' -or $_.FullName -match '\\licenses\\' })) {
        $rel = $f.FullName.Substring($di.FullName.Length + 1)
        $o = Join-Path $dest $rel
        New-Item -ItemType Directory -Path (Split-Path -Parent $o) -Force | Out-Null
        Copy-Item -LiteralPath $f.FullName -Destination $o -Force
        $copied++
    }
    [void]$notice.AppendLine(("{0}`n    licence: {1}`n    source: {2}`n    texts: licenses\{0} ({3} file(s))" -f $name, $lic, $url, $copied))
}
$pyLic = Join-Path $baseHome 'LICENSE.txt'
if (Test-Path -LiteralPath $pyLic) {
    New-Item -ItemType Directory -Path (Join-Path $licDir 'CPython') -Force | Out-Null
    Copy-Item -LiteralPath $pyLic -Destination (Join-Path $licDir 'CPython\LICENSE.txt') -Force
    [void]$notice.AppendLine("CPython $baseVersion (python.org Windows build)`n    licence: PSF-2.0 plus the bundled components listed in licenses\CPython\LICENSE.txt")
}
$fontLic = @(Get-ChildItem -LiteralPath (Join-Path $SourceRoot 'posekiosk\app\assets\fonts') -Filter 'OFL*.txt' -ErrorAction SilentlyContinue)
foreach ($f in $fontLic) {
    New-Item -ItemType Directory -Path (Join-Path $licDir 'fonts') -Force | Out-Null
    Copy-Item -LiteralPath $f.FullName -Destination (Join-Path $licDir ('fonts\' + $f.Name)) -Force
    [void]$notice.AppendLine("Pretendard font (unmodified)`n    licence: SIL Open Font License 1.1 - licenses\fonts\$($f.Name)")
}
$missingTexts = @()
foreach ($n in @($deploy.licence_texts_required)) {
    # @(...) around the whole statement: an 'if' assigned to a variable unrolls a one-item array to the item itself,
    # whose .Count fails under StrictMode 2.0 (found by the installer's end-to-end test, 2026-11-16)
    $src = @(if ($LicenceTextsDir) { Get-ChildItem -LiteralPath $LicenceTextsDir -File -Filter "$n*" -ErrorAction SilentlyContinue })
    if ($src.Count) { Copy-Item -LiteralPath $src[0].FullName -Destination (Join-Path $licDir $src[0].Name) -Force }
    else { $missingTexts += $n }
}
[void]$notice.AppendLine('')
[void]$notice.AppendLine('Models: see the model manifest shipped with models\ (licence, source URL, SHA-256 per file).')
[System.IO.File]::WriteAllText((Join-Path $Target 'THIRD_PARTY_NOTICES.txt'), $notice.ToString(), (New-Object System.Text.UTF8Encoding($false)))
$offer = "Written offer: POSEKIOSK will provide the complete corresponding source code of Qt 6.12.0 (qt-everywhere-src-6.12.0), PySide6 6.12.0 and the FFmpeg 9.0.1 tree used by Qt Multimedia on request for at least three years after the last delivery of this product. Contact: <POSEKIOSK contact to be filled in before delivery>.`r`n"
[System.IO.File]::WriteAllText((Join-Path $licDir 'SOURCE_OFFER.txt'), $offer, [System.Text.Encoding]::ASCII)
$report.licences = [ordered]@{ notices = 'THIRD_PARTY_NOTICES.txt'; missing_texts = $missingTexts; note = [string]$deploy.licence_texts_note }
Write-Host ("  THIRD_PARTY_NOTICES.txt written; missing licence texts: {0}" -f $(if ($missingTexts.Count) { $missingTexts -join ', ' } else { 'none' }))

Write-Step '8. signature report'
$skipBase = @(((Join-Path $baseHome 'Lib\site-packages') + '\'), ((Join-Path $baseHome 'Scripts') + '\'))
$native = @(Get-NativeFiles @($venv, $baseHome) | Where-Object { $p = $_.FullName; -not @($skipBase | Where-Object { $p.StartsWith($_, [StringComparison]::OrdinalIgnoreCase) }).Count })
$table = @(Get-SignatureTable $native)
$table | Export-Csv -LiteralPath (Join-Path $reportDir 'signatures.csv') -NoTypeInformation -Encoding UTF8
$unsigned = @($table | Where-Object { $_.Status -ne 'Valid' })
$lines = @("Native binaries of $Target that are NOT validly Authenticode-signed ($($unsigned.Count) of $($table.Count)).",
    'Smart App Control admits these only by cloud reputation (expires ~24 h offline, R6 3.5) - sign them (catalog or embedded, R6 3.7) or keep the kiosk online daily.', '')
$lines += @($unsigned | Sort-Object Package, Path | ForEach-Object { "{0,-12} {1,-14} {2}" -f $_.Package, $_.Status, $_.Path })
[System.IO.File]::WriteAllLines((Join-Path $reportDir 'unsigned_binaries.txt'), $lines, (New-Object System.Text.UTF8Encoding($false)))
$report.signatures = [ordered]@{ native_files = $table.Count; not_valid = $unsigned.Count
    by_package = @($unsigned | Group-Object Package | ForEach-Object { [ordered]@{ package = $_.Name; unsigned = $_.Count } }) }
$table | Group-Object Package | ForEach-Object { Write-Host ("  {0,-12} {1,4} native, {2,4} not validly signed" -f $_.Name, $_.Count, @($_.Group | Where-Object { $_.Status -ne 'Valid' }).Count) }
Write-Host '  deploy\signatures.csv, deploy\unsigned_binaries.txt'

$report.finished = (Get-Date).ToString('o')
[System.IO.File]::WriteAllText((Join-Path $reportDir 'deploy_report.json'), (ConvertTo-Json -InputObject $report -Depth 6), (New-Object System.Text.UTF8Encoding($false)))
Write-Host ''
Write-Host "Done. Report: $reportDir\deploy_report.json. Next: offline_trust_test.ps1 -Phase Record, then kiosk_apply.ps1 (dry run)."
exit 0
