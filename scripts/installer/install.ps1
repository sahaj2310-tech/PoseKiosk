#requires -Version 5.1
<#
.SYNOPSIS
    POSEKIOSK 오프라인 설치 / POSEKIOSK offline installer for identical kiosk PCs. Started by INSTALL.cmd (elevated).

.DESCRIPTION
    Runs from the extracted installer package (this file is <package>\installer\install.ps1). Steps:
      1. pre-flight: elevated, 64-bit Windows, free disk space, MANIFEST.sha256 of the whole package verified, the
         Mark-of-the-Web removed from the package files (Unblock-File), no POSEKIOSK process running from the target;
      2. Python: an existing python.org CPython 3.13 for all users (Authenticode-signed by the Python Software
         Foundation) is used; otherwise the bundled python.org 3.13 installer (signature checked first) is run silently
         for all users into C:\Program Files\Python313 (no PATH change, no file associations, no py launcher);
      3. upgrade in place: the previous application folders of the target are moved aside (.old-app-<time>);
         C:\ProgramData\POSEKIOSK (settings, calibration, records, logs) is never touched;
      4. scripts\deploy_env.ps1 -Apply -Force from the package, offline: -WheelHouse <package>\wheelhouse,
         -LicenceTextsDir <package>\licence_texts (a fresh .venv; the previous one is renamed .venv.old-<time>);
      5. VERSION.txt, README_INSTALL.*.txt and installer\ (selfcheck.py, uninstall.ps1, UNINSTALL.cmd) into the
         target; the moved-aside application folders are deleted; of the old venvs only the newest is kept;
      6. shortcuts: desktop of the installing administrator and the all-users Start menu folder "POSEKIOSK";
      7. self-check (installer\selfcheck.py: imports, models, OpenVINO devices incl. NPU, engine start-up self-test,
         application smoke test; no camera);
      8. summary and the next steps (kiosk lock-down tiers and vault are NOT applied by this installer).
    Everything is logged to C:\ProgramData\POSEKIOSK-Install\logs\install_<time>.log (plus the self-check JSON).

    Exit codes: 0 installed and self-check passed, 1 installation failed, 2 installed but the self-check failed,
    3 refused by the pre-flight, 4 not elevated.

    Test switches (not used by INSTALL.cmd): -Target, -DataDir, -LogDir, -BasePython, -AllowUserProfilePython,
    -SkipElevationCheck, -DesktopDir, -StartMenuDir, -NoShortcuts, -SkipSelfCheck, -NoPythonSetup (never run the
    bundled Python installer: stop instead), -NoPause.
#>
[CmdletBinding()]
param(
    [string]$Target = 'C:\POSEKIOSK',
    [string]$DataDir = (Join-Path $env:ProgramData 'POSEKIOSK'),
    [string]$LogDir = (Join-Path $env:ProgramData 'POSEKIOSK-Install\logs'),
    [string]$BasePython,
    [switch]$AllowUserProfilePython,
    [switch]$SkipElevationCheck,
    [string]$DesktopDir,
    [string]$StartMenuDir,
    [switch]$NoShortcuts,
    [switch]$SkipSelfCheck,
    [switch]$NoPythonSetup,
    [switch]$NoPause
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$Package = Split-Path -Parent $PSScriptRoot
$Target = $Target.TrimEnd('\')
$Stamp = (Get-Date).ToString('yyyyMMddTHHmmss')
$Ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$PsfPattern = 'Python Software Foundation'
$AppItems = @('posekiosk', 'config', 'library', 'models', 'scripts', 'docs', 'licenses', 'installer', 'requirements-runtime.txt',
    'THIRD_PARTY_NOTICES.txt', 'VERSION.txt', 'README_INSTALL.ko.txt', 'README_INSTALL.en.txt')
$script:Problems = New-Object System.Collections.Generic.List[string]

function Say([string]$Ko, [string]$En) { Write-Host $Ko; if ($En) { Write-Host ('    ' + $En) } }
function Write-Section([string]$Title) { Write-Host ''; Write-Host ('== ' + $Title + ' ' + ('=' * [Math]::Max(3, 96 - $Title.Length))) }
function Test-Elevated { return (New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator) }

function Stop-Install([int]$Code, [string]$Ko, [string]$En) {
    Write-Host ''
    Say ('중단: ' + $Ko) ('STOPPED: ' + $En)
    Write-Host ''
    Write-Host "log: $script:LogFile"
    try { Stop-Transcript | Out-Null } catch { }
    exit $Code
}

function Get-PsfInfo([string]$Exe) {
    <# python.exe and its python3xx.dll: version and whether both are validly signed by the PSF. #>
    if (-not $Exe -or -not (Test-Path -LiteralPath $Exe)) { return $null }
    $dir = Split-Path -Parent $Exe
    $ver = [string](Get-Item -LiteralPath $Exe).VersionInfo.ProductVersion
    $dll = @(Get-ChildItem -LiteralPath $dir -Filter 'python3*.dll' -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^python3\d+\.dll$' })
    $signed = $true
    foreach ($f in @($Exe) + @($dll | ForEach-Object { $_.FullName })) {
        $s = Get-AuthenticodeSignature -LiteralPath $f
        if ($s.Status -ne 'Valid' -or -not $s.SignerCertificate -or $s.SignerCertificate.Subject -notmatch $PsfPattern) { $signed = $false }
    }
    if (-not $dll.Count) { $signed = $false }
    $users = [Environment]::ExpandEnvironmentVariables('%SystemDrive%\Users\')
    return [pscustomobject]@{ Path = (Resolve-Path -LiteralPath $Exe).Path; Version = $ver; Signed = $signed; InProfile = $dir.StartsWith($users, [StringComparison]::OrdinalIgnoreCase) }
}

function Remove-Tree([string]$Path) {
    <# Remove-Item, then rd /s /q with the \\?\ prefix: Windows PowerShell 5.1 cannot delete paths over 260 characters
       (the deepest PySide6 file is 196 characters below the install root, inside a .venv.old-<time>). #>
    try { Remove-Item -LiteralPath $Path -Recurse -Force -ErrorAction Stop; return }
    catch { $first = $_.Exception.Message }
    $full = [IO.Path]::GetFullPath($Path)
    $p = Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\cmd.exe') -ArgumentList ('/d /c rd /s /q "\\?\' + $full + '" 2>nul') -Wait -NoNewWindow -PassThru
    if (Test-Path -LiteralPath $Path) { throw "$first (rd /s /q exit $($p.ExitCode))" }
}

function Find-AllUsersPython {
    $c = @()
    if ($BasePython) { $c += $BasePython }
    foreach ($view in @('Registry64', 'Registry32')) {
        try {
            $base = [Microsoft.Win32.RegistryKey]::OpenBaseKey([Microsoft.Win32.RegistryHive]::LocalMachine, [Microsoft.Win32.RegistryView]::$view)
            $k = $base.OpenSubKey('SOFTWARE\Python\PythonCore\3.13\InstallPath')
            if ($k) { $e = [string]$k.GetValue('ExecutablePath'); if (-not $e) { $e = Join-Path ([string]$k.GetValue('')) 'python.exe' }; $c += $e; $k.Close() }
        } catch { }
    }
    $c += (Join-Path $env:ProgramFiles 'Python313\python.exe')
    foreach ($p in $c) {
        $i = Get-PsfInfo $p
        if ($i -and $i.Signed -and $i.Version.StartsWith('3.13.') -and ($AllowUserProfilePython -or -not $i.InProfile)) { return $i }
    }
    return $null
}

function New-Shortcut([string]$Path, [string]$Arguments, [string]$Description, [int]$WindowStyle) {
    # WScript.Shell saves through the ANSI code page: a Korean file name would become '????'. Save under an ASCII name,
    # then rename with PowerShell (Unicode).
    $tmp = Join-Path (Split-Path -Parent $Path) ('posekiosk-shortcut-' + [guid]::NewGuid().ToString('N') + '.lnk')
    $shell = New-Object -ComObject WScript.Shell
    $lnk = $shell.CreateShortcut($tmp)
    $lnk.TargetPath = $Ps
    $lnk.Arguments = $Arguments
    $lnk.WorkingDirectory = $Target
    $lnk.Description = $Description
    $lnk.WindowStyle = $WindowStyle
    # The POSEKIOSK icon (Midnight Champagne, research\branding\make_app_icon.py); older packages fall back to Python's.
    $icon = Join-Path $Target 'posekiosk\app\assets\posekiosk.ico'
    if (-not (Test-Path -LiteralPath $icon)) { $icon = Join-Path $Target '.venv\Scripts\pythonw.exe' }
    if (Test-Path -LiteralPath $icon) { $lnk.IconLocation = "$icon,0" }
    $lnk.Save()
    Move-Item -LiteralPath $tmp -Destination $Path -Force
    Write-Host "  $Path"
}

# ---------------------------------------------------------------------------------------------- log
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$script:LogFile = Join-Path $LogDir "install_$Stamp.log"
Start-Transcript -LiteralPath $script:LogFile -Force | Out-Null

$version = if (Test-Path -LiteralPath (Join-Path $Package 'VERSION.txt')) { (Get-Content -LiteralPath (Join-Path $Package 'VERSION.txt') -Encoding UTF8) -join "`n" } else { '(VERSION.txt missing)' }
Write-Host 'POSEKIOSK 오프라인 설치 / POSEKIOSK offline installer'
Write-Host ("package {0} -> target {1}; data {2} (kept); computer {3}; user {4}\{5}" -f $Package, $Target, $DataDir, $env:COMPUTERNAME, $env:USERDOMAIN, $env:USERNAME)
Write-Host $version

# ---------------------------------------------------------------------------------------------- 1. pre-flight
Write-Section '1. 사전 점검 / Pre-flight'
if (-not $SkipElevationCheck -and -not (Test-Elevated)) { Stop-Install 4 '관리자 권한이 필요합니다. INSTALL.cmd 를 실행하세요.' 'needs elevation: run INSTALL.cmd (it asks Windows once).' }
if (-not [Environment]::Is64BitOperatingSystem) { Stop-Install 3 '64비트 Windows 가 필요합니다.' 'needs 64-bit Windows.' }
$os = Get-CimInstance Win32_OperatingSystem
Write-Host ("  Windows {0} build {1}" -f $os.Caption, $os.BuildNumber)
if ([int]$os.BuildNumber -lt 26100) { Write-Host '  WARNING: built and tested on Windows 11 build 26100+ (24H2 or later)' }
$drive = Split-Path -Qualifier $Target
$free = [Math]::Round((Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$drive'").FreeSpace / 1GB, 1)
Write-Host "  free space on $drive : $free GB"
if ($free -lt 5) { Stop-Install 3 "$drive 의 여유 공간이 5 GB 미만입니다." "less than 5 GB free on $drive." }

# Mark-of-the-Web: files that came through a browser or e-mail carry it; Smart App Control judges them more strictly.
$pkgFiles = @(Get-ChildItem -LiteralPath $Package -Recurse -File -Force)
$unblocked = 0
foreach ($f in $pkgFiles) {
    if (Get-Item -LiteralPath $f.FullName -Stream 'Zone.Identifier' -ErrorAction SilentlyContinue) {
        try { Unblock-File -LiteralPath $f.FullName -ErrorAction Stop; $unblocked++ } catch { }
    }
}
Write-Host "  Mark-of-the-Web removed from $unblocked package file(s)"

$manifest = Join-Path $Package 'MANIFEST.sha256'
if (-not (Test-Path -LiteralPath $manifest)) { Stop-Install 3 'MANIFEST.sha256 가 없습니다. 압축을 다시 풀어 주세요.' 'MANIFEST.sha256 missing: extract the zip again.' }
$bad = @(); $listed = 0
foreach ($line in [System.IO.File]::ReadAllLines($manifest)) {
    if ($line -notmatch '^([0-9a-fA-F]{64}) [ *](.+)$') { continue }
    $listed++
    $p = Join-Path $Package ($Matches[2] -replace '/', '\')
    if (-not (Test-Path -LiteralPath $p)) { $bad += "missing $($Matches[2])"; continue }
    if ((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -ne $Matches[1].ToUpperInvariant()) { $bad += "changed $($Matches[2])" }
}
if ($bad.Count -or $listed -eq 0) {
    $badText = if ($bad.Count) { (@($bad | Select-Object -First 5) -join ', ') } else { 'no entries' }
    Stop-Install 3 "패키지가 손상되었습니다 ($badText). zip 을 다시 복사하세요." "package damaged ($badText): copy the zip again and extract it to a local folder."
}
Write-Host "  MANIFEST.sha256: $listed files verified"

$running = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($Target + '\', [StringComparison]::OrdinalIgnoreCase) })
if ($running.Count) {
    foreach ($r in $running) { Write-Host ("  running: pid {0} {1}" -f $r.ProcessId, $r.CommandLine) }
    Stop-Install 3 'POSEKIOSK 이 실행 중입니다. 관리자 PIN 으로 키오스크를 끝내거나 kiosk 사용자를 로그아웃한 뒤 다시 실행하세요.' 'POSEKIOSK is running from the target: stop the kiosk (admin PIN -> stop, or sign the kiosk user out) and run INSTALL.cmd again.'
}
Write-Host '  no POSEKIOSK process running from the target'

# ---------------------------------------------------------------------------------------------- 2. Python
Write-Section '2. Python 3.13 (python.org, all users)'
$py = Find-AllUsersPython
if ($py) {
    Write-Host ("  using the installed {0} ({1}), PSF-signed" -f $py.Path, $py.Version)
} elseif ($NoPythonSetup) {
    Stop-Install 3 '사용할 Python 3.13 이 없고 -NoPythonSetup 이 지정되었습니다.' 'no usable PSF-signed Python 3.13 and -NoPythonSetup was given: the bundled Python installer is not run.'
} else {
    $setup = @(Get-ChildItem -LiteralPath (Join-Path $Package 'python') -Filter 'python-3.13.*-amd64.exe' -File)
    if (-not $setup.Count) { Stop-Install 1 '패키지에 Python 설치 파일이 없습니다.' 'no python-3.13.*-amd64.exe in the package python folder.' }
    $sig = Get-AuthenticodeSignature -LiteralPath $setup[0].FullName
    if ($sig.Status -ne 'Valid' -or -not $sig.SignerCertificate -or $sig.SignerCertificate.Subject -notmatch $PsfPattern) { Stop-Install 1 'Python 설치 파일의 서명이 올바르지 않습니다.' "the Python installer is not validly signed by the PSF ($($sig.Status))." }
    $pyLog = Join-Path $LogDir "python_setup_$Stamp.log"
    $dir = Join-Path $env:ProgramFiles 'Python313'
    $setupArgs = '/quiet InstallAllUsers=1 TargetDir="' + $dir + '" PrependPath=0 AssociateFiles=0 Shortcuts=0 Include_launcher=0 Include_doc=0 Include_test=0 Include_tcltk=0 Include_pip=1 /log "' + $pyLog + '"'
    Say "  $($setup[0].Name) 를 모든 사용자용으로 설치합니다 (1-3분)..." "installing $($setup[0].Name) for all users into $dir (1-3 min)..."
    $p = Start-Process -FilePath $setup[0].FullName -ArgumentList $setupArgs -Wait -PassThru
    Write-Host ("  Python setup exit code {0} (log {1})" -f $p.ExitCode, $pyLog)
    if ($p.ExitCode -notin @(0, 3010)) { Stop-Install 1 "Python 설치 실패 (코드 $($p.ExitCode))." "Python setup failed with exit code $($p.ExitCode); see $pyLog." }
    if ($p.ExitCode -eq 3010) { $script:Problems.Add('Python setup asked for a restart (3010): restart Windows after this installer.') }
    $py = Find-AllUsersPython
    if (-not $py) {
        Stop-Install 1 'Python 이 모든 사용자용으로 설치되지 않았습니다. 같은 버전이 이 사용자 전용으로 이미 설치되어 있으면 설정 > 앱 에서 그 Python 3.13 을 제거한 뒤 다시 실행하세요.' 'Python did not end up installed for all users. If the same version is already installed for this user only, remove that Python 3.13 in Settings > Apps and run INSTALL.cmd again.'
    }
    Write-Host ("  installed {0} ({1}), PSF-signed" -f $py.Path, $py.Version)
}

# ---------------------------------------------------------------------------------------------- 3. upgrade in place
Write-Section '3. 기존 설치 정리 / Previous installation'
$aside = Join-Path $Target ".old-app-$Stamp"
$moved = @()
if (Test-Path -LiteralPath $Target) {
    $existing = @($AppItems | Where-Object { Test-Path -LiteralPath (Join-Path $Target $_) })
    if ($existing.Count) {
        New-Item -ItemType Directory -Path $aside -Force | Out-Null
        try {
            foreach ($n in $existing) { Move-Item -LiteralPath (Join-Path $Target $n) -Destination (Join-Path $aside $n) -Force; $moved += $n }
        } catch {
            foreach ($n in $moved) { try { Move-Item -LiteralPath (Join-Path $aside $n) -Destination (Join-Path $Target $n) -Force } catch { } }
            Stop-Install 1 "기존 파일을 옮길 수 없습니다: $($_.Exception.Message). 열려 있는 탐색기 창이나 프로그램을 닫고 다시 실행하세요." "cannot move the previous application files aside: $($_.Exception.Message). Close Explorer windows / programs using $Target and retry."
        }
        Write-Host ("  previous version moved aside: {0} -> {1}" -f ($moved -join ', '), $aside)
    } else { Write-Host "  $Target exists without application files" }
} else { Write-Host "  new installation into $Target" }
Write-Host "  kept: $DataDir (settings, calibration, exercises, records, logs) and $Target\.venv until step 4 renames it"

# ---------------------------------------------------------------------------------------------- 4. deploy_env
Write-Section '4. 실행 환경 / Runtime environment (scripts\deploy_env.ps1, offline)'
$deploy = Join-Path $Package 'app\scripts\deploy_env.ps1'
$dargs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $deploy, '-Target', $Target, '-BasePython', $py.Path,
    '-WheelHouse', (Join-Path $Package 'wheelhouse'), '-LicenceTextsDir', (Join-Path $Package 'licence_texts'), '-Apply', '-Force')
if ($AllowUserProfilePython) { $dargs += '-AllowUserProfilePython' }
Write-Host ("> powershell {0}" -f ($dargs -join ' '))
& $Ps @dargs | Out-Host
$deployCode = $LASTEXITCODE
if ($deployCode -ne 0) {
    Stop-Install 1 "deploy_env.ps1 실패 (코드 $deployCode). 이전 파일: $aside 와 $Target\.venv.old-*. 원인을 고친 뒤 INSTALL.cmd 를 다시 실행하세요." "deploy_env.ps1 failed (exit $deployCode). Previous files: $aside and $Target\.venv.old-*. Fix the cause and run INSTALL.cmd again."
}

# ---------------------------------------------------------------------------------------------- 5. finish files
Write-Section '5. 설치 마무리 / Finishing'
foreach ($n in @('VERSION.txt', 'README_INSTALL.ko.txt', 'README_INSTALL.en.txt')) {
    $s = Join-Path $Package $n
    if (Test-Path -LiteralPath $s) { Copy-Item -LiteralPath $s -Destination (Join-Path $Target $n) -Force }
}
$inst = Join-Path $Target 'installer'
New-Item -ItemType Directory -Path $inst -Force | Out-Null
foreach ($n in @('installer\selfcheck.py', 'installer\uninstall.ps1', 'UNINSTALL.cmd')) {
    Copy-Item -LiteralPath (Join-Path $Package $n) -Destination (Join-Path $inst (Split-Path -Leaf $n)) -Force
}
Copy-Item -LiteralPath (Join-Path $Package 'MANIFEST.sha256') -Destination (Join-Path $inst 'PACKAGE_MANIFEST.sha256') -Force
Write-Host "  VERSION.txt, README_INSTALL.*.txt, installer\ (selfcheck.py, uninstall.ps1, UNINSTALL.cmd)"
if ($moved.Count) {
    try { Remove-Tree $aside; Write-Host "  removed the previous application files ($aside)" }
    catch { $script:Problems.Add("could not delete $aside ($($_.Exception.Message)); delete it later") }
}
$old = @(Get-ChildItem -LiteralPath $Target -Directory -Force -Filter '.venv.old-*' | Sort-Object Name -Descending)
foreach ($o in @($old | Select-Object -Skip 1)) {
    try { Remove-Tree $o.FullName; Write-Host "  removed the older runtime $($o.Name)" }
    catch { $script:Problems.Add("could not delete $($o.FullName): $($_.Exception.Message)") }
}
if ($old.Count) { Write-Host "  kept the previous runtime $($old[0].Name) (rollback: rename it back to .venv)" }

# ---------------------------------------------------------------------------------------------- 6. shortcuts
Write-Section '6. 바로 가기 / Shortcuts'
if ($NoShortcuts) { Write-Host '  skipped (-NoShortcuts)' }
else {
    if (-not $DesktopDir) { $DesktopDir = [Environment]::GetFolderPath('Desktop') }
    if (-not $StartMenuDir) { $StartMenuDir = Join-Path ([Environment]::GetFolderPath('CommonPrograms')) 'POSEKIOSK' }
    New-Item -ItemType Directory -Path $DesktopDir, $StartMenuDir -Force | Out-Null
    $q = { param($s) "'" + ($s -replace "'", "''") + "'" }
    $runDev = Join-Path $Target 'scripts\run_dev.ps1'
    $runKiosk = Join-Path $Target 'scripts\run_kiosk.ps1'
    # Shortcut names of older packages, replaced by this one: removed so an upgrade leaves no stale duplicate.
    foreach ($old in @('POSEKIOSK 키오스크 (전체 화면).lnk')) {
        foreach ($dir in @($DesktopDir, $StartMenuDir)) {
            $p = Join-Path $dir $old
            if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force; Write-Host "  removed old $p" }
        }
    }
    $links = @(
        # The main "run the application" icon: the kiosk as the visitors see it (full screen, run_kiosk.ps1, as at the
        # kiosk sign-in; stop it with the admin PIN). Older packages called it 'POSEKIOSK 키오스크 (전체 화면)'.
        @{ Name = 'POSEKIOSK 실행 (Run POSEKIOSK)'; Style = 7; Desc = 'Run POSEKIOSK: the kiosk full screen, as visitors see it (run_kiosk.ps1); stop with the admin PIN'
           Args = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + $runKiosk + '" -DataDir "' + $DataDir + '"' },
        @{ Name = 'POSEKIOSK 키오스크 (창 모드)'; Style = 7; Desc = 'POSEKIOSK kiosk in a window (supervisor + engine + app, camera, data in ' + $DataDir + ')'
           Args = '-NoProfile -ExecutionPolicy Bypass -File "' + $runDev + '" -Mode supervisor -DataDir "' + $DataDir + '"' },
        @{ Name = 'POSEKIOSK 시뮬레이터'; Style = 7; Desc = 'POSEKIOSK simulator (no camera, no engine; own data in %LOCALAPPDATA%\POSEKIOSK\simulator)'
           Args = '-NoProfile -ExecutionPolicy Bypass -Command "& ' + (& $q $runDev) + ' -Mode app -Sim tour -DataDir (Join-Path $env:LOCALAPPDATA ''POSEKIOSK\simulator'')"' }
    )
    foreach ($l in $links) {
        foreach ($dir in @($DesktopDir, $StartMenuDir)) { New-Shortcut (Join-Path $dir ($l.Name + '.lnk')) $l.Args $l.Desc $l.Style }
    }
    $sc = '-NoProfile -ExecutionPolicy Bypass -NoExit -Command "& ' + (& $q (Join-Path $Target '.venv\Scripts\python.exe')) + ' -I -X faulthandler ' + (& $q (Join-Path $Target 'installer\selfcheck.py')) + ' --root ' + (& $q $Target) + '"'
    New-Shortcut (Join-Path $StartMenuDir 'POSEKIOSK 자가 진단 (self-check).lnk') $sc 'POSEKIOSK post-install self-check (no camera needed)' 1
}

# ---------------------------------------------------------------------------------------------- 7. self-check
Write-Section '7. 자가 진단 / Self-check'
$selfOk = $true
if ($SkipSelfCheck) { Write-Host '  skipped (-SkipSelfCheck)' }
else {
    $json = Join-Path $LogDir "selfcheck_$Stamp.json"
    $venvPy = Join-Path $Target '.venv\Scripts\python.exe'
    & $venvPy -I -X faulthandler (Join-Path $Target 'installer\selfcheck.py') --root $Target --json $json | Out-Host
    $selfOk = ($LASTEXITCODE -eq 0)
    Write-Host "  report: $json"
}

# ---------------------------------------------------------------------------------------------- 8. summary
Write-Section '요약 / Summary'
$pyV = $py.Version
Write-Host ("  installed : {0} (Python {1} from {2})" -f $Target, $pyV, (Split-Path -Parent $py.Path))
Write-Host ("  reports   : {0}\deploy\ (deploy_report.json, signatures.csv, unsigned_binaries.txt, removed_files.json)" -f $Target)
Write-Host ("  log       : {0}" -f $script:LogFile)
foreach ($pr in $script:Problems) { Write-Host "  NOTE: $pr" }
Write-Host ("  self-check: {0}" -f $(if ($SkipSelfCheck) { 'skipped' } elseif ($selfOk) { 'PASS' } else { 'FAILED - see above and README_INSTALL troubleshooting' }))
Write-Host ''
Say '다음 단계 (이 설치 프로그램은 키오스크 잠금과 보관소를 적용하지 않습니다 - docs\HANDOVER.ko.md 5장):' 'Next steps (this installer applies NO kiosk lock-down and NO vault - docs\HANDOVER.md section 5):'
Say '  1. 관리자 계정에 암호를 설정합니다 (설정 > 계정 > 로그인 옵션 > 암호).' '1. Give the administrator account a password (Settings > Accounts > Sign-in options > Password).'
Say "  2. 상태 확인: powershell -NoProfile -ExecutionPolicy Bypass -File $Target\scripts\kiosk_status.ps1" "2. Status: powershell -NoProfile -ExecutionPolicy Bypass -File $Target\scripts\kiosk_status.ps1"
Say "  3. 바탕 화면 'POSEKIOSK 키오스크 (창 모드)' 로 카메라, 보정, 체험 구역을 맞춥니다 (안내서 3장). 프로그램 실행은 'POSEKIOSK 실행 (Run POSEKIOSK)'." "3. Use the desktop shortcut 'POSEKIOSK 키오스크 (창 모드)' to set up the camera, calibration and play zone (guide section 3). To run the application: 'POSEKIOSK 실행 (Run POSEKIOSK)'."
Say "  4. 키오스크 잠금 - 가장 쉬운 방법: $Target\scripts\POSEKIOSK_Kiosk_Lockdown.cmd 더블클릭 (먼저 1번의 관리자 암호, POSEKIOSK_Kiosk_Lockdown_README.txt)." "4. Kiosk lock-down - easiest: double-click $Target\scripts\POSEKIOSK_Kiosk_Lockdown.cmd (administrator password of step 1 first; POSEKIOSK_Kiosk_Lockdown_README.txt)."
Say "     직접 하려면 (관리자 PowerShell): powershell -NoProfile -ExecutionPolicy Bypass -File $Target\scripts\kiosk_apply.ps1 -Tier 2 (미리 보기) 후 같은 명령에 -Apply" "   By hand (elevated PowerShell): powershell -NoProfile -ExecutionPolicy Bypass -File $Target\scripts\kiosk_apply.ps1 -Tier 2 (dry run), then the same with -Apply"
Say '     안내서 5.3 순서: kiosk 로 한 번 로그인/로그아웃, Autologon, 스마트 앱 컨트롤 끄기(5.4), 재시작, 오프라인 시작 시험(5.5).' '   Guide 5.3: sign in/out once as kiosk, Autologon, Smart App Control off (5.4), restart, offline start test (5.5).'
Say "  5. 보호 보관소(선택): powershell -NoProfile -ExecutionPolicy Bypass -File $Target\scripts\vault_setup.ps1 - 안내서 5.7." "5. Protected vault (optional): powershell -NoProfile -ExecutionPolicy Bypass -File $Target\scripts\vault_setup.ps1 - guide 5.7."
try { Stop-Transcript | Out-Null } catch { }
if (-not $selfOk) { exit 2 }
exit 0
