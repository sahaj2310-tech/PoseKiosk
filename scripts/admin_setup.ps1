#requires -Version 5.1
<#
.SYNOPSIS
    POSEKIOSK 아침 관리자 설정 / POSEKIOSK morning administrator setup - DRY RUN unless -Apply.
    The desktop launcher POSEKIOSK_admin_setup.cmd runs it elevated (one Windows prompt) with -Apply.

.DESCRIPTION
    Owner decisions 2026-11-15: "Protected vault" and "Dedicate the PC now" (kiosk provisioning Tier 1 now; the full
    lock-down - kiosk account, auto-logon, shell - stays at handover). Steps with -Apply, in an elevated PowerShell,
    everything logged to <vault>\logs\admin_setup_<time>.log:

      a. password check: the administrator running this must have a password - it is the escape hatch of the kiosk
         lock-down (Shift at sign-in -> administrator). Without one the run stops and explains how to set it.
         (One sign-in attempt with an empty password; Windows answers "blank password" or "wrong password".)
      b. deploy_env.ps1 -Apply: installs the current build into C:\POSEKIOSK with the PSF-signed python.org 3.13 interpreter.
         pip installs the pinned allow-list (requirements-runtime.txt) from PyPI - that is deploy_env's design - or
         offline from -WheelHouse. An existing C:\POSEKIOSK\.venv is renamed (.venv.old-<time>), never deleted.
      c. vault_setup.ps1 -Apply: protected vault C:\POSEKIOSK-Vault, SYSTEM task "POSEKIOSK Vault Sync" (hourly + start-up).
      d. kiosk_apply.ps1 -Tier 1 -Apply -Skip windows_update_schedule: no sleep, power button = clean shut-down, no
         pop-ups, crash dumps, the undo launcher on the desktop. The Windows Update 03:00 schedule is skipped for now (an
         update restart at 03:00 would cut overnight development jobs); it is applied at handover together with Tier 2.
      e. kiosk_status.ps1: the report, plus JSON in the log folder.
    Then a summary; the window waits for Enter. Steps b-e run even if an earlier one failed, except that (d) uses the
    project's own scripts folder when C:\POSEKIOSK was not deployed. Exit code: 0 all OK, 10 no password (nothing done),
    4 not elevated, otherwise 1.

    Undo: kiosk_undo.ps1 (or "POSEKIOSK kiosk undo.cmd" on the desktop, as administrator) restores every Tier 1 setting;
    vault_setup.ps1 -Undo -Apply removes the vault task (the vault data stays). C:\POSEKIOSK is left in place.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\admin_setup.ps1
    Dry run: shows the plan and the commands. Changes nothing (and does not test the password).
#>
[CmdletBinding()]
param(
    [switch]$Apply,
    [switch]$NoPrompt,
    [switch]$NoPause,
    [string]$SourceRoot,
    [string]$VaultRoot = 'C:\POSEKIOSK-Vault',
    [string]$InstallRoot = 'C:\POSEKIOSK',
    [string]$BasePython,
    [string]$WheelHouse,
    [string]$LicenceTextsDir,
    [string[]]$SkipKioskActions = @('windows_update_schedule')
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

if (-not $SourceRoot) { $SourceRoot = Split-Path -Parent $PSScriptRoot }
$SourceRoot = $SourceRoot.TrimEnd('\')
$InstallRoot = $InstallRoot.TrimEnd('\')
$VaultRoot = $VaultRoot.TrimEnd('\')
$SkipKioskActions = @($SkipKioskActions | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })
$Ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$Stamp = (Get-Date).ToString('yyyyMMddTHHmmss')
$LogDir = Join-Path $VaultRoot 'logs'
$Me = "$env:USERDOMAIN\$env:USERNAME"

function Say([string]$Ko, [string]$En) { Write-Host $Ko; Write-Host ('    ' + $En) }
function Write-Section([string]$Title) { Write-Host ''; Write-Host ('== ' + $Title + ' ' + ('=' * [Math]::Max(3, 90 - $Title.Length))) }
function Test-Elevated { return (New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator) }
function Wait-Enter([string]$Ko, [string]$En) {
    if ($NoPause) { return }
    try { $null = Read-Host ("$Ko / $En") } catch { }
}

function Get-PsfSigned([string]$Path) {
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return $false }
    $s = Get-AuthenticodeSignature -LiteralPath $Path
    return ($s.Status -eq 'Valid' -and $s.SignerCertificate -and $s.SignerCertificate.Subject -match 'Python Software Foundation')
}

function Find-BasePython {
    <# python.org CPython 3.13, PSF-signed: all-users install first (what the kiosk account can read), else the
       current user's install (good for Tier 1; the handover needs the all-users one - deploy_env.ps1 says so). #>
    $c = @()
    if ($BasePython) { $c += $BasePython }
    $c += (Join-Path $env:ProgramFiles 'Python313\python.exe')
    $c += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe')
    foreach ($p in $c) {
        if ((Get-PsfSigned $p) -and ([string](Get-Item -LiteralPath $p).VersionInfo.ProductVersion).StartsWith('3.13.')) {
            $users = [Environment]::ExpandEnvironmentVariables('%SystemDrive%\Users\')
            return [pscustomobject]@{ Path = (Resolve-Path -LiteralPath $p).Path; InProfile = $p.StartsWith($users, [StringComparison]::OrdinalIgnoreCase) }
        }
    }
    return $null
}

function Get-PasswordState {
    <# 'set' | 'blank' | 'unknown (<error>)' for the account running this script: one LogonUser attempt with an empty
       password. 1327 = account restriction (blank passwords are limited to the console) -> blank; 1326 = wrong
       password -> a password exists. Run only with -Apply: every call is one failed sign-in for Windows. #>
    if (-not ('PosekioskAdminSetup.Native' -as [type])) {
        Add-Type -Namespace PosekioskAdminSetup -Name Native -MemberDefinition @'
[DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
public static extern bool LogonUser(string user, string domain, string password, int logonType, int provider, out System.IntPtr token);
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool CloseHandle(System.IntPtr handle);
'@
    }
    $tok = [IntPtr]::Zero
    $ok = [PosekioskAdminSetup.Native]::LogonUser($env:USERNAME, '.', '', 2, 0, [ref]$tok)
    $err = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
    if ($ok) { [void][PosekioskAdminSetup.Native]::CloseHandle($tok); return 'blank' }
    if ($err -eq 1327) { return 'blank' }
    if ($err -eq 1326) { return 'set' }
    return ("unknown ({0}: {1})" -f $err, (New-Object ComponentModel.Win32Exception $err).Message)
}

function Get-FolderTrustProblem([string]$Path) {
    <# Why an existing folder (and the files directly in it) can not be trusted by an elevated script: a junction, or a
       non-administrator owner / write right. $null when it is missing or administrator-only. #>
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return $null }
    $item = Get-Item -LiteralPath $Path -Force
    if (([int]$item.Attributes -band [int][System.IO.FileAttributes]::ReparsePoint) -ne 0) { return "$Path is a junction or symbolic link" }
    $trusted = @('S-1-5-18', 'S-1-5-32-544', 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')
    $mask = 0x2 -bor 0x4 -bor 0x40 -bor 0x10000 -bor 0x40000 -bor 0x80000 -bor 0x10000000 -bor 0x40000000
    foreach ($p in @($Path) + @(Get-ChildItem -LiteralPath $Path -File -Force | ForEach-Object { $_.FullName })) {
        $acl = Get-Acl -LiteralPath $p
        $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value
        if ($trusted -notcontains $owner) { return "$p is owned by $owner" }
        foreach ($r in @($acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))) {
            if ([string]$r.AccessControlType -ne 'Allow' -or $trusted -contains $r.IdentityReference.Value) { continue }
            if (([int]$r.PropagationFlags -band [int][Security.AccessControl.PropagationFlags]::InheritOnly) -ne 0) { continue }
            if (([int64]$r.FileSystemRights -band $mask) -ne 0) { return "$p is writable by $($r.IdentityReference.Value)" }
        }
    }
    return $null
}

function Invoke-Child([string]$Script, [string[]]$Arguments) {
    <# Runs one of the POSEKIOSK scripts in its own PowerShell (its 'exit' ends only that process); output goes to the
       console and into the transcript. Returns the exit code. #>
    Write-Host ("> {0} -File {1} {2}" -f $Ps, $Script, ($Arguments -join ' '))
    & $Ps -NoProfile -ExecutionPolicy Bypass -File $Script @Arguments | Out-Host
    return $LASTEXITCODE
}

$py = Find-BasePython
$wheels = if ($WheelHouse -and (Test-Path -LiteralPath $WheelHouse)) { $WheelHouse } else { $null }
$phraseTemplate = 'APPLY POSEKIOSK KIOSK ON {computer}'
$journalDir = Join-Path $env:ProgramData 'POSEKIOSK-Provisioning'
try {
    $provisioning = Get-Content -LiteralPath (Join-Path $SourceRoot 'config\kiosk_provisioning.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $phraseTemplate = [string]$provisioning.confirmation.apply
    if ($provisioning.journal_path) { $journalDir = Split-Path -Parent ([Environment]::ExpandEnvironmentVariables([string]$provisioning.journal_path)) }
} catch { }
$phrase = $phraseTemplate.Replace('{computer}', $env:COMPUTERNAME)

# ------------------------------------------------------------------------------------------------ plan
Write-Host ("POSEKIOSK morning administrator setup - {0}" -f $(if ($Apply) { 'APPLY' } else { 'DRY RUN (nothing will be changed)' }))
Write-Host ("computer {0}, user {1}, elevated {2}; project {3}" -f $env:COMPUTERNAME, $Me, (Test-Elevated), $SourceRoot)
Write-Section 'Plan / 계획'
Say 'a. 관리자 암호 확인 (키오스크 잠금의 비상 출구)' "a. check that $Me has a password (escape hatch of the kiosk lock-down); stop if not"
Say 'b. 현재 빌드를 C:\POSEKIOSK 에 설치 (deploy_env.ps1)' ("b. deploy_env.ps1 -Apply -> {0}; interpreter {1}; packages {2}" -f $InstallRoot, $(if ($py) { $py.Path + $(if ($py.InProfile) { ' (current user install: fine for Tier 1, the handover needs python.org 3.13 for all users)' } else { '' }) } else { 'NOT FOUND (install python.org 3.13)' }), $(if ($wheels) { "offline from $wheels" } else { 'pinned allow-list from PyPI (internet needed)' }))
Say 'c. 보호 보관소 설정 (vault_setup.ps1)' "c. vault_setup.ps1 -Apply: protect $VaultRoot, SYSTEM task 'POSEKIOSK Vault Sync' hourly + at start-up"
Say ('d. 키오스크 Tier 1 적용, 제외: ' + ($SkipKioskActions -join ', ')) ("d. kiosk_apply.ps1 -Tier 1 -Apply -Skip {0} (Windows Update 03:00 schedule waits for handover)" -f ($SkipKioskActions -join ','))
$jp = Get-FolderTrustProblem $journalDir
Write-Host ("   kiosk journal folder {0}: {1}" -f $journalDir, $(if ($jp) { "NOT TRUSTED ($jp): step d would be refused" } elseif (Test-Path -LiteralPath $journalDir) { 'administrator-only' } else { 'absent (kiosk_apply creates it administrator-only)' }))
Say 'e. 상태 보고 (kiosk_status.ps1)' "e. kiosk_status.ps1, JSON copy in $LogDir"

if (-not $Apply) {
    Write-Host ''
    Write-Host 'Dry run: nothing was changed (the password is only tested with -Apply).'
    Write-Host 'To run it: double-click POSEKIOSK_admin_setup.cmd on the desktop, or in an elevated PowerShell:'
    Write-Host ("  powershell -NoProfile -ExecutionPolicy Bypass -File `"{0}`" -Apply" -f $PSCommandPath)
    exit 0
}
if (-not (Test-Elevated)) {
    Say '관리자 권한이 필요합니다. 바탕 화면의 POSEKIOSK_admin_setup.cmd 를 더블클릭하세요.' 'REFUSED: needs elevation. Double-click POSEKIOSK_admin_setup.cmd on the desktop (it asks Windows once).'
    Wait-Enter 'Enter 를 누르면 닫힙니다' 'Press Enter to close'
    exit 4
}

# ------------------------------------------------------------------------------------------------ apply
try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false) } catch { }
$transcript = $false
try {
    if (-not (Test-Path -LiteralPath $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }
    Start-Transcript -Path (Join-Path $LogDir ("admin_setup_{0}.log" -f $Stamp)) -Append | Out-Null
    $transcript = $true
} catch { Write-Host "note: no log file ($($_.Exception.Message))" }

$results = New-Object System.Collections.Generic.List[object]
function Add-Result([string]$Step, [string]$Result, $Code, [string]$Note) { $results.Add([pscustomobject]@{ Step = $Step; Result = $Result; Code = $Code; Note = $Note }) }
$exitCode = 0
try {
    if (-not $NoPrompt) {
        Write-Host ''
        Wait-Enter 'Enter 를 누르면 시작합니다 (취소하려면 창을 닫으세요)' 'Press Enter to start (close this window to cancel)'
    }

    # a. password
    Write-Section 'a. Administrator password / 관리자 암호'
    $pw = Get-PasswordState
    $u = $null; try { $u = Get-LocalUser -Name $env:USERNAME -ErrorAction Stop } catch { }
    Write-Host ("  {0}: {1}{2}" -f $Me, $pw, $(if ($u) { "; Windows flags: PasswordRequired=$($u.PasswordRequired), PasswordLastSet=$($u.PasswordLastSet)" } else { '' }))
    # the sign-in test could not decide (account locked, policy, ...): a local account that never had a password set
    # has no PasswordLastSet, so it is treated as having none (stop); otherwise continue with a warning
    if ($pw -like 'unknown*' -and $u -and -not $u.PasswordLastSet) { $pw = 'blank' }
    if ($pw -eq 'blank') {
        Write-Host ''
        Say "관리자 계정 $env:USERNAME 에 암호가 없습니다. 아무것도 바꾸지 않고 멈춥니다." "The administrator account $env:USERNAME has NO password. Stopping; nothing was changed."
        Write-Host ''
        Write-Host '왜 필요한가: 인수인계 때 키오스크는 일반 사용자로 자동 로그인합니다. 돌아오는 길(비상 출구)은 로그인할 때 Shift 를 누르고'
        Write-Host '  이 관리자 계정으로 로그인하는 것인데, 이것은 암호가 있어야 안전하게 동작합니다. 키오스크 스크립트도 암호 없이는 잠금을 거부합니다.'
        Write-Host '설정 방법: 시작 > 설정 > 계정 > 로그인 옵션 > 비밀번호 > 추가 > 새 비밀번호 입력(잊지 않도록 안전한 곳에 기록) > 마침.'
        Write-Host '  그다음 바탕 화면의 POSEKIOSK_admin_setup.cmd 를 다시 더블클릭하세요.'
        Write-Host ''
        Write-Host 'Why: at handover the kiosk signs in automatically as a standard user. The way back (the escape hatch) is holding Shift'
        Write-Host '  at sign-in and using this administrator account, which needs a password; the kiosk scripts refuse the lock-down without one.'
        Write-Host 'How: Start > Settings > Accounts > Sign-in options > Password > Add > type a new password (write it down somewhere safe) > Finish.'
        Write-Host '  Then double-click POSEKIOSK_admin_setup.cmd on the desktop again.'
        Add-Result 'a password' 'STOPPED' 10 'no password: set one, then run the launcher again'
        $exitCode = 10
    } else {
        if ($pw -eq 'set') { Add-Result 'a password' 'OK' 0 'the administrator has a password' }
        else { Add-Result 'a password' 'WARN' 0 "could not be tested: $pw (continuing; confirm by hand)" }
        if ($u -and -not $u.PasswordRequired) {
            Write-Host '  note: Windows still flags this account "password not required" (it was created without one). kiosk_status.ps1 may report'
            Write-Host '        admin_with_password FAIL until that flag is cleared; needed only before Tier 2 at handover (scripts\README.md, vault section).'
        }
    }
}
catch {
    Add-Result 'unexpected' 'FAILED' 1 $_.Exception.Message
    Write-Host ("FAILED: {0}" -f $_.Exception.Message)
    $exitCode = 1
}

if ($exitCode -eq 0) {
  try {
    # b. deploy
    Write-Section 'b. Deploy C:\POSEKIOSK / 설치'
    $deployOk = $false
    if (-not $py) {
        Add-Result 'b deploy_env' 'FAILED' 1 'no PSF-signed python.org 3.13 found'
        Write-Host '  no PSF-signed python.org 3.13 interpreter found: install it from python.org (for all users) and run again.'
    } else {
        $dArgs = @('-Apply', '-SourceRoot', $SourceRoot, '-Target', $InstallRoot, '-BasePython', $py.Path)
        if ($py.InProfile) { $dArgs += '-AllowUserProfilePython' }
        if (Test-Path -LiteralPath (Join-Path $InstallRoot '.venv')) { $dArgs += '-Force' }
        if ($wheels) { $dArgs += @('-WheelHouse', $wheels) }
        if ($LicenceTextsDir) { $dArgs += @('-LicenceTextsDir', $LicenceTextsDir) }
        $c = Invoke-Child (Join-Path $PSScriptRoot 'deploy_env.ps1') $dArgs
        $deployOk = ($c -eq 0)
        Add-Result 'b deploy_env' $(if ($c -eq 0) { 'OK' } else { 'FAILED' }) $c $(if ($c -ne 0) { 'C:\POSEKIOSK may be incomplete: the next steps use the project scripts' } elseif ($py.InProfile) { 'interpreter from the user profile: re-deploy with an all-users python.org 3.13 before Tier 2' } else { '' })
    }

    # c. vault
    Write-Section 'c. Protected vault / 보호 보관소'
    $c = Invoke-Child (Join-Path $PSScriptRoot 'vault_setup.ps1') @('-Apply', '-SourceRoot', $SourceRoot, '-VaultRoot', $VaultRoot)
    Add-Result 'c vault_setup' $(if ($c -eq 0) { 'OK' } elseif ($c -eq 6) { 'WARN' } else { 'FAILED' }) $c $(if ($c -eq 6) { 'set up; the first SYSTEM sync reported a problem or is still running: vault_setup.ps1 -Status' } else { '' })

    # d. kiosk Tier 1
    Write-Section 'd. Kiosk Tier 1 / 키오스크 Tier 1'
    # C:\POSEKIOSK\scripts only after a deploy that succeeded in this run (a failed one may have left a partial copy)
    $kioskScripts = if ($deployOk -and (Test-Path -LiteralPath (Join-Path $InstallRoot 'scripts\kiosk_apply.ps1'))) { Join-Path $InstallRoot 'scripts' } else { $null }
    $kArgs = @('-Tier', '1', '-Apply', '-ConfirmationText', $phrase, '-Lang', 'both')
    if ($SkipKioskActions.Count) { $kArgs += @('-Skip', ($SkipKioskActions -join ',')) }
    $note = ''
    if (-not $kioskScripts) {
        # not deployed: use the project's scripts; the desktop undo launcher then points at the project's kiosk_undo.ps1
        # (the kiosk journal is C:\ProgramData\POSEKIOSK-Provisioning\journal.json either way, so either undo restores it)
        $kioskScripts = $PSScriptRoot
        $kArgs += @('-InstallRoot', $SourceRoot)
        $note = "C:\POSEKIOSK not deployed in this run: applied from $PSScriptRoot (undo launcher points there; re-run after a successful deploy)"
    }
    # The kiosk journal decides what an elevated undo writes back. kiosk_common protects its folder only when it creates
    # it, and any user may create folders in C:\ProgramData: a folder that is already there and not administrator-only
    # (a junction, a user owner or user write rights) could carry someone else's journal. Then Tier 1 is not applied.
    $journalProblem = Get-FolderTrustProblem $journalDir
    if ($journalProblem) {
        Write-Host ("  NOT applied: {0}. The kiosk journal folder must be administrator-only (an elevated undo replays it)." -f $journalProblem)
        Write-Host ("  Check what is in {0}; if this setup did not create it, delete it in an elevated PowerShell and run the launcher again." -f $journalDir)
        Add-Result 'd kiosk Tier 1' 'FAILED' 1 "not applied: $journalProblem"
    } else {
        $c = Invoke-Child (Join-Path $kioskScripts 'kiosk_apply.ps1') $kArgs
        Add-Result 'd kiosk Tier 1' $(if ($c -eq 0) { 'OK' } else { 'FAILED' }) $c $note
    }

    # e. status
    Write-Section 'e. Status / 상태'
    $statusJson = Join-Path $LogDir ("kiosk_status_{0}.json" -f $Stamp)
    $c = Invoke-Child (Join-Path $kioskScripts 'kiosk_status.ps1') @('-OutFile', $statusJson)
    Add-Result 'e kiosk_status' $(if ($c -eq 0) { 'OK' } else { 'FAILED' }) $c $statusJson
  } catch {
    Add-Result 'unexpected' 'FAILED' 1 $_.Exception.Message
    Write-Host ("FAILED: {0}" -f $_.Exception.Message)
  }
}

Write-Section 'Summary / 요약'
$results | Format-Table -AutoSize -Wrap | Out-String -Width 200 | Write-Host
$bad = @($results | Where-Object { $_.Result -eq 'FAILED' })
if ($exitCode -eq 0 -and $bad.Count) { $exitCode = 1 }
if ($exitCode -eq 0) {
    Say '모두 끝났습니다. 이 PC는 이제 잠들지 않고, 프로젝트는 매시간 보호 보관소에 복사됩니다.' 'All done. The PC no longer sleeps, pop-ups are off, and the project is copied to the protected vault every hour.'
    Say '되돌리기: 바탕 화면의 "POSEKIOSK kiosk undo.cmd"(관리자 권한으로 실행) 또는 kiosk_undo.ps1, 보관소 작업은 vault_setup.ps1 -Undo -Apply' 'Undo: "POSEKIOSK kiosk undo.cmd" on the desktop (run as administrator) or kiosk_undo.ps1; the vault task: vault_setup.ps1 -Undo -Apply'
} elseif ($exitCode -ne 10) {
    Say '일부 단계가 실패했습니다. 위의 메시지를 확인하고 문제를 고친 뒤 다시 실행하면 됩니다 (이미 된 단계는 그대로 유지).' 'Some steps failed. Read the messages above, fix the cause and run the launcher again (finished steps are kept; every script is idempotent).'
}
if ($transcript) { Write-Host ("Log: {0}" -f (Join-Path $LogDir ("admin_setup_{0}.log" -f $Stamp))); try { Stop-Transcript | Out-Null } catch { } }
Wait-Enter 'Enter 를 누르면 창이 닫힙니다' 'Press Enter to close this window'
exit $exitCode
