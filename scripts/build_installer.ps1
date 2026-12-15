#requires -Version 5.1
<#
.SYNOPSIS
    Build the POSEKIOSK offline installer zip for identical kiosk PCs - DRY RUN by default, -Apply builds.

.DESCRIPTION
    Output: <Desktop>\POSEKIOSK_Installer_<yyyy-MM-dd>.zip (or -OutZip), built in a staging folder under
    research\tmp\installer\ (git-ignored). Nothing is installed on this PC and nothing is uploaded; downloads come
    from the official sources only (python.org, pypi.org / files.pythonhosted.org, gnu.org, apache.org) and are cached
    in research\tmp\installer\downloads and \wheelhouse-cache for the next build.

    Zip layout (INSTALL.cmd at the root):
      INSTALL.cmd, UNINSTALL.cmd           elevated launchers (one Windows prompt)
      README_INSTALL.ko.txt / .en.txt      operator instructions (Korean first), version and git commit
      VERSION.txt                          git commit, build date, Python / OpenVINO / PySide6 / NumPy versions
      MANIFEST.sha256                      SHA-256 of every other file (checked by the installer before it starts)
      installer\                           install.ps1, uninstall.ps1, selfcheck.py
      app\                                 the code at the git commit (git archive, NOT the working tree): posekiosk,
                                           library, config, scripts, pyproject.toml, requirements-runtime.txt,
                                           operator docs; plus models\ov (the BlazePose IR models the engine loads,
                                           MODEL_MANIFEST.json with SHA-256, Apache-2.0 text)
      python\python-<ver>-amd64.exe        official python.org installer (Authenticode: Python Software Foundation)
      wheelhouse\                          the pinned runtime wheels (requirements-runtime.txt), cp313 win_amd64
      licence_texts\                       LGPL-3.0, GPL-3.0, LGPL-2.1 from gnu.org (deploy_env.ps1 -LicenceTextsDir)

    Excluded on purpose: research\, tests\ (the runtime venv has no pytest; installer\selfcheck.py is the
    post-install check), docs\INVENTION_DISCLOSURE.md, docs\MASTER_BUILD_PROMPT.md, docs\build_prompt\, *.docx,
    _reference\, var\, .git, .claude, databases, recordings, logs, screenshots, the vault, OpenVINO caches, the
    MediaPipe .task / .tflite sources (models\src).

    The installer templates are read from scripts\installer\ of THIS working tree (so they can be fixed without a
    commit); the application code always comes from -Ref (default HEAD). VERSION.txt notes when the working tree
    differs from the commit.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_installer.ps1
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -Apply
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -Apply -Force -OutZip D:\POSEKIOSK_Installer.zip
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -Apply -Overlay scripts/deploy_env.ps1
    Exception path: takes the named TRACKED files from the working tree instead of the commit (an urgent fix not yet
    committed). Every overlay is listed with both SHA-256 values in VERSION.txt and the READMEs. Rebuild without
    -Overlay once the fix is committed.
#>
[CmdletBinding()]
param(
    [switch]$Apply,
    [string]$Ref = 'HEAD',
    [string[]]$Overlay = @(),
    [string]$OutZip,
    [string]$WorkRoot,
    [string]$PythonVersion = '3.13.17',
    [string]$ToolPython,
    [switch]$AllowVersionDrift,
    [switch]$Force
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem

$Project = Split-Path -Parent $PSScriptRoot
$Templates = Join-Path $PSScriptRoot 'installer'
if (-not $WorkRoot) { $WorkRoot = Join-Path $Project 'research\tmp\installer' }
$WorkRoot = $WorkRoot.TrimEnd('\')
$BuildDate = (Get-Date).ToString('yyyy-MM-dd')
$Name = "POSEKIOSK_Installer_$BuildDate"
if (-not $OutZip) { $OutZip = Join-Path ([Environment]::GetFolderPath('Desktop')) "$Name.zip" }
$Stage = Join-Path $WorkRoot "stage\$Name"
$Downloads = Join-Path $WorkRoot 'downloads'
$WheelCache = Join-Path $WorkRoot 'wheelhouse-cache'
$ToolEnv = Join-Path $WorkRoot 'toolenv'
$PsfPattern = 'Python Software Foundation'
$Utf8Bom = New-Object System.Text.UTF8Encoding($true)
$Utf8 = New-Object System.Text.UTF8Encoding($false)

# What the package takes from the commit (paths missing at the commit are skipped and reported).
$ArchivePaths = @('posekiosk', 'library', 'config', 'scripts', 'pyproject.toml', 'requirements-runtime.txt',
    'docs/HANDOVER.md', 'docs/HANDOVER.ko.md', 'docs/KPI_PROTOCOL.md', 'docs/LIVE_PERSON_TEST.md', 'docs/LIVE_PERSON_TEST.ko.md')
# Never in the package, whatever the commit contains.
$Forbidden = '(?i)(^|\\)(research|tests|_reference|var|\.git|\.claude|\.venv|__pycache__|ov_cache|build_prompt)(\\|$)|INVENTION_DISCLOSURE|MASTER_BUILD_PROMPT|\.(docx|pptx|sqlite3?|sqlite-wal|sqlite-shm|db|log|npy|mp4|avi|mkv|pyc)$'
# The networks the runtime loads (posekiosk\perception\blazepose.py: blazepose_detector.xml and
# blazepose_<variant>_landmarks.xml, variants lite | full | heavy - posekiosk\engine\__main__.py --variant).
$ModelFiles = @('blazepose_detector', 'blazepose_lite_landmarks', 'blazepose_full_landmarks', 'blazepose_heavy_landmarks') |
    ForEach-Object { "$_.xml"; "$_.bin" }
$LicenceTexts = [ordered]@{
    'LGPL-3.0.txt' = @{ Url = 'https://www.gnu.org/licenses/lgpl-3.0.txt'; Must = 'GNU LESSER GENERAL PUBLIC LICENSE\s+Version 3, 29 June 2007' }
    'GPL-3.0.txt'  = @{ Url = 'https://www.gnu.org/licenses/gpl-3.0.txt'; Must = 'GNU GENERAL PUBLIC LICENSE\s+Version 3, 29 June 2007' }
    'LGPL-2.1.txt' = @{ Url = 'https://www.gnu.org/licenses/old-licenses/lgpl-2.1.txt'; Must = 'GNU LESSER GENERAL PUBLIC LICENSE\s+Version 2.1, February 1999' }
}
$ApacheUrl = 'https://www.apache.org/licenses/LICENSE-2.0.txt'
$PythonUrl = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-amd64.exe"

function Write-Step([string]$Text) { Write-Host ''; Write-Host ('== ' + $Text) }
function Fail([string]$Text) { Write-Host "FAILED: $Text"; exit 1 }
function Get-Sha256([string]$Path) { return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Get-NormalizedName([string]$Name) { return ($Name.ToLowerInvariant() -replace '[-_.]+', '-') }
function Invoke-Git([string[]]$GitArgs) {
    $out = & git -C $Project @GitArgs
    if ($LASTEXITCODE -ne 0) { Fail ("git " + ($GitArgs -join ' ') + " exit $LASTEXITCODE") }
    return $out
}
function Assert-Inside([string]$Path, [string]$Root) {
    $full = [IO.Path]::GetFullPath($Path); $r = [IO.Path]::GetFullPath($Root).TrimEnd('\') + '\'
    if (-not $full.StartsWith($r, [StringComparison]::OrdinalIgnoreCase)) { Fail "refusing to touch $full (outside $r)" }
}
function Save-Download([string]$Url, [string]$Dest) {
    if (Test-Path -LiteralPath $Dest) { return $false }
    New-Item -ItemType Directory -Path (Split-Path -Parent $Dest) -Force | Out-Null
    $tmp = "$Dest.part"
    Write-Host "  downloading $Url"
    Invoke-WebRequest -Uri $Url -OutFile $tmp -UseBasicParsing
    Move-Item -LiteralPath $tmp -Destination $Dest -Force
    return $true
}
function Write-TextFile([string]$Path, [string]$Text, [System.Text.Encoding]$Encoding) {
    $t = $Text -replace "`r?`n", "`r`n"
    New-Item -ItemType Directory -Path (Split-Path -Parent $Path) -Force | Out-Null
    [IO.File]::WriteAllText($Path, $t, $Encoding)
}
function Read-Requirements([string]$Path) {
    $list = @()
    foreach ($raw in [IO.File]::ReadAllLines($Path)) {
        $line = ($raw -replace '#.*$', '').Trim()
        if (-not $line) { continue }
        if ($line -notmatch '^([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.+!-]+)$') { Fail "requirements line is not 'name==version': $raw" }
        $list += [pscustomobject]@{ Name = $Matches[1]; Norm = (Get-NormalizedName $Matches[1]); Version = $Matches[2] }
    }
    return $list
}
function Find-ToolPython {
    $c = @()
    if ($ToolPython) { $c += $ToolPython }
    $c += (Join-Path $env:ProgramFiles 'Python313\python.exe')
    $c += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe')
    foreach ($p in $c) {
        if (-not (Test-Path -LiteralPath $p)) { continue }
        $s = Get-AuthenticodeSignature -LiteralPath $p
        if ($s.Status -eq 'Valid' -and $s.SignerCertificate -and $s.SignerCertificate.Subject -match $PsfPattern) { return (Resolve-Path -LiteralPath $p).Path }
    }
    return $null
}

# ---------------------------------------------------------------------------------------------- plan
$commit = (Invoke-Git @('rev-parse', '--verify', "$Ref^{commit}")) | Select-Object -First 1
$commitShort = $commit.Substring(0, 7)
$commitDate = (Invoke-Git @('show', '-s', '--format=%ci', $commit)) | Select-Object -First 1
$commitSubject = (Invoke-Git @('show', '-s', '--format=%s', $commit)) | Select-Object -First 1
$dirty = @(Invoke-Git @('status', '--porcelain', '--untracked-files=no'))
$tracked = @(Invoke-Git @('ls-tree', '-r', '--name-only', $commit))
$paths = @($ArchivePaths | Where-Object { $p = $_; @($tracked | Where-Object { $_ -eq $p -or $_.StartsWith($p + '/') }).Count -gt 0 })
$missingPaths = @($ArchivePaths | Where-Object { $paths -notcontains $_ })
$legal = @($tracked | Where-Object { $_ -notmatch '/' -and $_ -match '(?i)^(licen[cs]e|notice|copying)' })
$paths += $legal
$Overlay = @($Overlay | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() -replace '\\', '/' } | Where-Object { $_ })
$overlayRows = @()
foreach ($o in $Overlay) {
    if ($tracked -notcontains $o) { Fail "-Overlay $o is not a tracked file of the commit" }
    if (-not @($paths | Where-Object { $o -eq $_ -or $o.StartsWith($_ + '/') }).Count) { Fail "-Overlay $o is not part of the package" }
    $wt = Join-Path $Project ($o -replace '/', '\')
    if (-not (Test-Path -LiteralPath $wt -PathType Leaf)) { Fail "-Overlay $o is missing in the working tree" }
    $blob = (Invoke-Git @('rev-parse', "$($commit):$o")) | Select-Object -First 1
    $overlayRows += [pscustomobject]@{ Path = $o; WorkTree = $wt; CommitBlob = $blob }
}

Write-Host ("POSEKIOSK installer build - {0}" -f $(if ($Apply) { 'APPLY' } else { 'DRY RUN (nothing will be written or downloaded)' }))
Write-Host "project $Project; commit $commit ($commitDate) '$commitSubject'"
if ($dirty.Count) { Write-Host ("  note: {0} tracked file(s) differ from the commit in the working tree - the package uses the COMMIT" -f $dirty.Count) }
Write-Host "staging $Stage"
Write-Host "output  $OutZip$(if (Test-Path -LiteralPath $OutZip) { ' (exists: ' + $(if ($Force) { 'will be replaced' } else { 'refused without -Force' }) + ')' })"

Write-Step 'Code (git archive of the commit)'
foreach ($p in $paths) { Write-Host ("  {0,-30} {1} file(s)" -f $p, @($tracked | Where-Object { $_ -eq $p -or $_.StartsWith($p + '/') }).Count) }
foreach ($p in $missingPaths) { Write-Host "  $p - not in the commit, skipped" }
if (-not $legal.Count) { Write-Host '  (no LICENSE / NOTICE file at the repository root; font licence posekiosk\app\assets\fonts\OFL.txt is inside posekiosk)' }
foreach ($o in $overlayRows) { Write-Host "  OVERLAY from the working tree (not in the commit): $($o.Path)" }

Write-Step 'Models (models\ov)'
$modelDir = Join-Path $Project 'models\ov'
foreach ($m in $ModelFiles) {
    $p = Join-Path $modelDir $m
    Write-Host ("  {0,-34} {1}" -f $m, $(if (Test-Path -LiteralPath $p) { '{0:N0} bytes' -f (Get-Item -LiteralPath $p).Length } else { 'MISSING' }))
}
$extraModel = @(Get-ChildItem -LiteralPath $modelDir -Force -ErrorAction SilentlyContinue | Where-Object { $ModelFiles -notcontains $_.Name })
if ($extraModel.Count) { Write-Host ("  not packaged: " + (($extraModel | ForEach-Object { $_.Name }) -join ', ')) }

Write-Step 'Downloads (cached)'
$pySetup = Join-Path $Downloads "python-$PythonVersion-amd64.exe"
Write-Host ("  python.org installer   {0}" -f $(if (Test-Path -LiteralPath $pySetup) { "cached $pySetup" } else { "to download: $PythonUrl" }))
foreach ($k in $LicenceTexts.Keys) { $p = Join-Path $Downloads "licence_texts\$k"; Write-Host ("  {0,-22} {1}" -f $k, $(if (Test-Path -LiteralPath $p) { 'cached' } else { 'to download: ' + $LicenceTexts[$k].Url })) }
$apache = Join-Path $Downloads 'licence_texts\Apache-2.0.txt'
Write-Host ("  {0,-22} {1}" -f 'Apache-2.0.txt', $(if (Test-Path -LiteralPath $apache) { 'cached' } else { "to download: $ApacheUrl" }))
$tool = Find-ToolPython
Write-Host ("  wheel download tool    {0}" -f $(if ($tool) { "venv of $tool -> $ToolEnv (never the project .venv)" } else { 'NO PSF-signed python.org 3.13 found (pass -ToolPython)' }))
Write-Host "  wheel cache            $WheelCache"

Write-Step 'Installer templates (working tree)'
foreach ($n in @('INSTALL.cmd', 'UNINSTALL.cmd', 'install.ps1', 'uninstall.ps1', 'selfcheck.py', 'README_INSTALL.ko.txt', 'README_INSTALL.en.txt')) {
    Write-Host ("  {0,-24} {1}" -f $n, $(if (Test-Path -LiteralPath (Join-Path $Templates $n)) { 'present' } else { 'MISSING' }))
}

if (-not $Apply) {
    Write-Host ''
    Write-Host 'DRY RUN: nothing was written or downloaded. Re-run with -Apply to build the zip.'
    exit 0
}

# ---------------------------------------------------------------------------------------------- apply
if ((Test-Path -LiteralPath $OutZip) -and -not $Force) { Fail "$OutZip exists; pass -Force to replace it" }
if (-not $tool) { Fail 'no PSF-signed python.org CPython 3.13 for the wheel download tool (pass -ToolPython)' }
foreach ($m in $ModelFiles) { if (-not (Test-Path -LiteralPath (Join-Path $modelDir $m))) { Fail "model missing: $modelDir\$m" } }
foreach ($n in @('INSTALL.cmd', 'UNINSTALL.cmd', 'install.ps1', 'uninstall.ps1', 'selfcheck.py', 'README_INSTALL.ko.txt', 'README_INSTALL.en.txt')) {
    if (-not (Test-Path -LiteralPath (Join-Path $Templates $n))) { Fail "installer template missing: $Templates\$n" }
}
New-Item -ItemType Directory -Path $WorkRoot, $Downloads, $WheelCache -Force | Out-Null
if (Test-Path -LiteralPath $Stage) { Assert-Inside $Stage $WorkRoot; Remove-Item -LiteralPath $Stage -Recurse -Force }
New-Item -ItemType Directory -Path $Stage -Force | Out-Null
$app = Join-Path $Stage 'app'

Write-Step '1. code: git archive'
$srcZip = Join-Path $WorkRoot "src_$commitShort.zip"
if (Test-Path -LiteralPath $srcZip) { Remove-Item -LiteralPath $srcZip -Force }
Invoke-Git (@('archive', '--format=zip', '-o', $srcZip, $commit, '--') + $paths) | Out-Null
[IO.Compression.ZipFile]::ExtractToDirectory($srcZip, $app)
Remove-Item -LiteralPath $srcZip -Force
$overlayNotes = @()
foreach ($o in $overlayRows) {
    $dst = Join-Path $app ($o.Path -replace '/', '\')
    $before = Get-Sha256 $dst
    Copy-Item -LiteralPath $o.WorkTree -Destination $dst -Force
    $after = Get-Sha256 $dst
    if ($before -eq $after) { Write-Host "  overlay $($o.Path): identical to the commit, nothing changed"; continue }
    $overlayNotes += ("{0} taken from the working tree (commit blob {1}; SHA-256 commit {2} -> packaged {3})" -f $o.Path, $o.CommitBlob.Substring(0, 12), $before, $after)
    Write-Host "  OVERLAY $($overlayNotes[-1])"
}
$appFiles = @(Get-ChildItem -LiteralPath $app -Recurse -File -Force)
$bad = @($appFiles | Where-Object { $_.FullName.Substring($app.Length + 1) -match $Forbidden })
if ($bad.Count) { Fail ('forbidden files in the archive: ' + (($bad | Select-Object -First 10 | ForEach-Object { $_.FullName.Substring($app.Length + 1) }) -join ', ')) }
Write-Host ("  {0} files from {1}" -f $appFiles.Count, $commitShort)

Write-Step '2. models'
$mdir = Join-Path $app 'models\ov'
New-Item -ItemType Directory -Path $mdir -Force | Out-Null
$bp = [IO.File]::ReadAllText((Join-Path $app 'posekiosk\perception\blazepose.py'))
if ($bp -notmatch 'blazepose_detector\.xml' -or $bp -notmatch 'blazepose_\{cfg\.variant\}_landmarks\.xml') { Fail 'posekiosk\perception\blazepose.py no longer names the model files this script packages; update $ModelFiles' }
$entries = @()
foreach ($m in $ModelFiles) {
    $src = Join-Path $modelDir $m
    Copy-Item -LiteralPath $src -Destination (Join-Path $mdir $m)
    $entries += [ordered]@{ name = $m; bytes = (Get-Item -LiteralPath $src).Length; sha256 = (Get-Sha256 $src) }
    Write-Host ("  {0,-34} {1}" -f $m, $entries[-1].sha256)
}
[void](Save-Download $ApacheUrl $apache)
if ([IO.File]::ReadAllText($apache) -notmatch 'Apache License\s+Version 2\.0, January 2004') { Fail "$apache is not the Apache-2.0 text" }
Copy-Item -LiteralPath $apache -Destination (Join-Path $mdir 'LICENSE-Apache-2.0.txt')
$modelManifest = [ordered]@{
    about = 'BlazePose GHUM 3D networks (Google MediaPipe Pose Landmarker), converted to OpenVINO IR for POSEKIOSK. Loaded by posekiosk\perception\blazepose.py: blazepose_detector + blazepose_<variant>_landmarks (variant lite | full | heavy; the kiosk default is full).'
    licence = 'Apache-2.0 (LICENSE-Apache-2.0.txt); model card: MediaPipe BlazePose GHUM 3D'
    sources = @('https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task',
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task')
    note = 'No OpenVINO cache is shipped: compiled-model caches are device- and driver-specific (and the GPU cache must never be enabled).'
    built_from_commit = $commit
    files = $entries
}
Write-TextFile (Join-Path $mdir 'MODEL_MANIFEST.json') (ConvertTo-Json -InputObject $modelManifest -Depth 5) $Utf8

Write-Step '3. python.org installer'
[void](Save-Download $PythonUrl $pySetup)
$sig = Get-AuthenticodeSignature -LiteralPath $pySetup
if ($sig.Status -ne 'Valid' -or -not $sig.SignerCertificate -or $sig.SignerCertificate.Subject -notmatch $PsfPattern) { Fail "$pySetup is not validly signed by the PSF ($($sig.Status))" }
$pyVer = [string](Get-Item -LiteralPath $pySetup).VersionInfo.ProductVersion
if ((Get-Item -LiteralPath $pySetup).Length -lt 20MB) { Fail "$pySetup is too small to be the full offline installer" }
$pyHash = Get-Sha256 $pySetup
New-Item -ItemType Directory -Path (Join-Path $Stage 'python') -Force | Out-Null
Copy-Item -LiteralPath $pySetup -Destination (Join-Path $Stage 'python')
Write-Host ("  {0}: Authenticode {1} ({2}); file version {3}; SHA-256 {4}" -f (Split-Path -Leaf $pySetup), $sig.Status, $sig.SignerCertificate.Subject, $pyVer, $pyHash)

Write-Step '4. wheelhouse'
$reqs = @(Read-Requirements (Join-Path $app 'requirements-runtime.txt'))
$toolPy = Join-Path $ToolEnv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $toolPy)) {
    Write-Host "  creating the download tool environment $ToolEnv from $tool"
    & $tool -m venv $ToolEnv
    if ($LASTEXITCODE -ne 0) { Fail 'python -m venv (tool environment) failed' }
}
$pipVer = (& $toolPy -m pip --version) -join ' '
Write-Host "  $pipVer"
& $toolPy -m pip download --isolated --disable-pip-version-check --no-input --only-binary=:all: --no-deps --dest $WheelCache -r (Join-Path $app 'requirements-runtime.txt') | Out-Host
if ($LASTEXITCODE -ne 0) { Fail 'pip download failed' }
$devPy = Join-Path $Project '.venv\Scripts\python.exe'
$devVersions = @{}
if (Test-Path -LiteralPath $devPy) {
    $code = 'import importlib.metadata as m, json, sys; print(json.dumps({n: (m.version(n) if any(True for _ in m.distributions(name=n)) else None) for n in sys.argv[1:]}))'
    $json = & $devPy -I -c $code @($reqs | ForEach-Object { $_.Name })
    $o = $json | ConvertFrom-Json
    foreach ($r in $reqs) { $devVersions[$r.Norm] = [string]$o.($r.Name) }
}
$whDir = Join-Path $Stage 'wheelhouse'
New-Item -ItemType Directory -Path $whDir -Force | Out-Null
$wheelRows = @()
foreach ($r in $reqs) {
    $cands = @(Get-ChildItem -LiteralPath $WheelCache -Filter '*.whl' | Where-Object {
            $parts = $_.BaseName -split '-'
            (Get-NormalizedName $parts[0]) -eq $r.Norm -and $parts[1] -eq $r.Version })
    if ($cands.Count -ne 1) { Fail ("{0}=={1}: expected exactly one wheel in the cache, found {2}" -f $r.Name, $r.Version, $cands.Count) }
    $w = $cands[0]
    $parts = $w.BaseName -split '-'
    $plat = $parts[-1]; $abi = $parts[-2]; $pyTag = $parts[-3]
    if ($plat -notmatch '^(win_amd64|any)$' -or $abi -notmatch '^(cp313|abi3|none)$' -or $pyTag -notmatch '^(cp313|cp3\d+|py3)$') { Fail "$($w.Name) is not for cp313 win_amd64" }
    $hash = Get-Sha256 $w.FullName
    $pypi = $null
    try {
        $meta = Invoke-RestMethod -Uri ("https://pypi.org/pypi/{0}/{1}/json" -f $r.Name, $r.Version) -UseBasicParsing
        $u = @($meta.urls | Where-Object { $_.filename -eq $w.Name })
        if ($u.Count) { $pypi = [string]$u[0].digests.sha256 }
    } catch { Write-Host "  note: PyPI JSON for $($r.Name) not readable ($($_.Exception.Message))" }
    if ($pypi -and $pypi -ne $hash) { Fail "$($w.Name): SHA-256 differs from PyPI ($pypi)" }
    $dev = if ($devVersions.ContainsKey($r.Norm)) { $devVersions[$r.Norm] } else { '' }
    if ($dev -and $dev -ne $r.Version -and -not $AllowVersionDrift) { Fail "$($r.Name): requirements pin $($r.Version) but the development .venv has $dev (pass -AllowVersionDrift to accept)" }
    Copy-Item -LiteralPath $w.FullName -Destination $whDir
    $wheelRows += [pscustomobject]@{ Name = $r.Name; Version = $r.Version; Wheel = $w.Name; Bytes = $w.Length; Sha256 = $hash; PyPI = $(if ($pypi) { 'match' } else { 'not checked' }); DevVenv = $dev }
    Write-Host ("  {0,-20} {1,-10} {2}  PyPI sha256 {3}; dev .venv {4}" -f $r.Name, $r.Version, $w.Name, $(if ($pypi) { 'match' } else { 'not checked' }), $(if ($dev) { $dev } else { '-' }))
}

Write-Step '5. licence texts'
$ltDir = Join-Path $Stage 'licence_texts'
New-Item -ItemType Directory -Path $ltDir -Force | Out-Null
foreach ($k in $LicenceTexts.Keys) {
    $p = Join-Path $Downloads "licence_texts\$k"
    [void](Save-Download $LicenceTexts[$k].Url $p)
    if ([IO.File]::ReadAllText($p) -notmatch $LicenceTexts[$k].Must) { Fail "$p does not look like the official $k text" }
    Copy-Item -LiteralPath $p -Destination $ltDir
    Write-Host ("  {0,-14} {1}  {2}" -f $k, (Get-Sha256 $p), $LicenceTexts[$k].Url)
}

Write-Step '6. installer files, README, VERSION'
$version = @{}
foreach ($r in $reqs) { $version[$r.Norm] = $r.Version }
$tokens = [ordered]@{
    '@@COMMIT@@' = $commit; '@@COMMIT_SHORT@@' = $commitShort; '@@COMMIT_DATE@@' = $commitDate; '@@BUILD_DATE@@' = $BuildDate
    '@@PYTHON@@' = $PythonVersion; '@@OPENVINO@@' = $version['openvino']; '@@PYSIDE6@@' = $version['pyside6-essentials']
    '@@NUMPY@@' = $version['numpy']; '@@ZIPNAME@@' = (Split-Path -Leaf $OutZip); '@@ZIPBASE@@' = [IO.Path]::GetFileNameWithoutExtension($OutZip)
    '@@OVERLAY@@' = $(if ($overlayNotes.Count) { ($overlayNotes | ForEach-Object { "  + overlay   : $_" }) -join "`n" } else { '  + overlay   : none (the code is exactly the commit)' })
}
foreach ($n in @('INSTALL.cmd', 'UNINSTALL.cmd')) {
    $t = [IO.File]::ReadAllText((Join-Path $Templates $n))
    if ($t -match '[^\x00-\x7F]') { Fail "$n must be ASCII (cmd.exe reads it in the OEM code page)" }
    Write-TextFile (Join-Path $Stage $n) $t ([System.Text.Encoding]::ASCII)
}
New-Item -ItemType Directory -Path (Join-Path $Stage 'installer') -Force | Out-Null
foreach ($n in @('install.ps1', 'uninstall.ps1')) { Write-TextFile (Join-Path $Stage "installer\$n") ([IO.File]::ReadAllText((Join-Path $Templates $n), [System.Text.Encoding]::UTF8)) $Utf8Bom }
Write-TextFile (Join-Path $Stage 'installer\selfcheck.py') ([IO.File]::ReadAllText((Join-Path $Templates 'selfcheck.py'), [System.Text.Encoding]::UTF8)) $Utf8
foreach ($n in @('README_INSTALL.ko.txt', 'README_INSTALL.en.txt')) {
    $t = [IO.File]::ReadAllText((Join-Path $Templates $n), [System.Text.Encoding]::UTF8)
    foreach ($k in $tokens.Keys) { $t = $t.Replace($k, [string]$tokens[$k]) }
    if ($t -match '@@[A-Z_]+@@') { Fail "$n has an unknown token: $($Matches[0])" }
    Write-TextFile (Join-Path $Stage $n) $t $Utf8Bom
}
$v = New-Object System.Text.StringBuilder
[void]$v.AppendLine('PoseKiosk - offline installer (AI 인체 골격 추정 인터랙티브 교육 디바이스)')
[void]$v.AppendLine("package        : $Name")
[void]$v.AppendLine("built          : $((Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz')) on $env:COMPUTERNAME by scripts\build_installer.ps1")
[void]$v.AppendLine("git commit     : $commit")
[void]$v.AppendLine("commit date    : $commitDate")
[void]$v.AppendLine("commit subject : $commitSubject")
[void]$v.AppendLine("code source    : git archive of the commit (uncommitted working-tree changes are NOT included$(if ($dirty.Count) { "; $($dirty.Count) tracked file(s) differed at build time" }))")
foreach ($n in $overlayNotes) { [void]$v.AppendLine("overlay        : $n") }
if (-not $overlayNotes.Count) { [void]$v.AppendLine('overlay        : none') }
[void]$v.AppendLine("Python         : CPython $PythonVersion 64-bit, python.org installer python\$(Split-Path -Leaf $pySetup) (file version $pyVer, Authenticode: Python Software Foundation, SHA-256 $pyHash)")
foreach ($w in $wheelRows) { [void]$v.AppendLine(("{0,-15}: {1} ({2})" -f $w.Name, $w.Version, $w.Wheel)) }
[void]$v.AppendLine("models         : BlazePose GHUM 3D lite/full/heavy + detector, OpenVINO IR (app\models\ov\MODEL_MANIFEST.json)")
[void]$v.AppendLine("target         : GMKtec K17 class PCs - Intel Core Ultra 5 226V, Arc 130V GPU, Intel AI Boost NPU, 16 GB, Windows 11 Pro 24H2+")
Write-TextFile (Join-Path $Stage 'VERSION.txt') $v.ToString() $Utf8Bom

Write-Step '7. MANIFEST.sha256'
$all = @(Get-ChildItem -LiteralPath $Stage -Recurse -File -Force | Sort-Object FullName)
$lines = foreach ($f in $all) { "{0}  {1}" -f (Get-Sha256 $f.FullName), ($f.FullName.Substring($Stage.Length + 1) -replace '\\', '/') }
Write-TextFile (Join-Path $Stage 'MANIFEST.sha256') (($lines -join "`n") + "`n") $Utf8
$bytes = ($all | Measure-Object Length -Sum).Sum
Write-Host ("  {0} files, {1:N0} bytes" -f $all.Count, $bytes)

Write-Step '8. zip'
$tmpZip = "$OutZip.part"
if (Test-Path -LiteralPath $tmpZip) { Remove-Item -LiteralPath $tmpZip -Force }
New-Item -ItemType Directory -Path (Split-Path -Parent $OutZip) -Force | Out-Null
# entries added one by one with '/' separators (ZipFile.CreateFromDirectory of .NET Framework in Windows PowerShell 5.1
# writes '\', which other unzip tools turn into file names containing backslashes)
$fs = [IO.File]::Open($tmpZip, [IO.FileMode]::CreateNew)
try {
    $archive = New-Object IO.Compression.ZipArchive($fs, [IO.Compression.ZipArchiveMode]::Create, $false)
    try {
        foreach ($f in @(Get-ChildItem -LiteralPath $Stage -Recurse -File -Force | Sort-Object FullName)) {
            $entryName = $f.FullName.Substring($Stage.Length + 1) -replace '\\', '/'
            [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $f.FullName, $entryName, [IO.Compression.CompressionLevel]::Optimal)
        }
    } finally { $archive.Dispose() }
} finally { $fs.Dispose() }
# verify: every entry hashed straight from the zip against the manifest
$manifestMap = @{}
foreach ($l in [IO.File]::ReadAllLines((Join-Path $Stage 'MANIFEST.sha256'))) { if ($l -match '^([0-9a-f]{64})  (.+)$') { $manifestMap[$Matches[2]] = $Matches[1] } }
$zip = [IO.Compression.ZipFile]::OpenRead($tmpZip)
$seen = 0; $zipProblems = @()
try {
    $sha = [Security.Cryptography.SHA256]::Create()
    foreach ($e in $zip.Entries) {
        if ($e.FullName.EndsWith('/')) { continue }
        if ($e.FullName -match '\\') { $zipProblems += "backslash in entry $($e.FullName)" }
        if ($e.FullName -eq 'MANIFEST.sha256') { continue }
        $s = $e.Open(); try { $h = (($sha.ComputeHash($s) | ForEach-Object { $_.ToString('x2') }) -join '') } finally { $s.Dispose() }
        if (-not $manifestMap.ContainsKey($e.FullName)) { $zipProblems += "not in manifest: $($e.FullName)" }
        elseif ($manifestMap[$e.FullName] -ne $h) { $zipProblems += "hash differs: $($e.FullName)" }
        $seen++
    }
} finally { $zip.Dispose() }
if ($seen -ne $manifestMap.Count) { $zipProblems += "zip has $seen files, manifest $($manifestMap.Count)" }
if ($zipProblems.Count) { Fail ('zip verification: ' + (($zipProblems | Select-Object -First 5) -join '; ')) }
Move-Item -LiteralPath $tmpZip -Destination $OutZip -Force
$zipHash = Get-Sha256 $OutZip
Write-TextFile (Join-Path $WorkRoot "$(Split-Path -Leaf $OutZip).sha256") ("{0}  {1}`n" -f $zipHash, (Split-Path -Leaf $OutZip)) $Utf8
Write-Host ("  {0}: {1:N0} bytes, {2} files verified against MANIFEST.sha256; SHA-256 {3}" -f $OutZip, (Get-Item -LiteralPath $OutZip).Length, $seen, $zipHash)
Write-Host ''
Write-Host "Done. Staging folder kept for inspection: $Stage"
exit 0
