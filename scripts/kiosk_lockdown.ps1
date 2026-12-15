#requires -Version 5.1
<#
.SYNOPSIS
    POSEKIOSK 키오스크 잠금 (Tier 2) 안내 실행 / guided kiosk lock-down (Tier 2). Started by POSEKIOSK_Kiosk_Lockdown.cmd.

.DESCRIPTION
    A guide around kiosk_apply.ps1 that runs the steps of docs\HANDOVER.md 5.3 in order and stops before every change:
      1. checks that it runs elevated;
      2. dry run: kiosk_apply.ps1 -Tier 2 (shows the plan, changes nothing). The pre-flight there refuses Tier 2 when
         the administrator account has no password (exit 3): this script then explains how to set one;
      3. asks "Apply? (Y/N)"; on Y runs kiosk_apply.ps1 -Tier 2 -Apply (which asks for the typed confirmation sentence
         and the new kiosk password itself);
      4. prints the next manual step: before the first sign-in of the kiosk account "sign in once as kiosk, sign out,
         run this again"; afterwards the Autologon steps, the status check, the restart and the offline test.
    Run it again at any time: kiosk_apply.ps1 is idempotent and completes the deferred settings of the kiosk user.
    Tier 3 is deliberately not offered (HANDOVER 5.6: rehearse the recovery first). Undo: kiosk_undo.ps1 -Apply.

    Exit codes: 0 done or nothing changed by choice, otherwise the exit code of kiosk_apply.ps1 (1 an action failed,
    2 configuration error, 3 refused by the pre-flight, 4 not elevated, 5 confirmation did not match).
#>
[CmdletBinding()]
param(
    [string]$InstallRoot,
    [switch]$NoPause
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

if (-not $InstallRoot) { $InstallRoot = Split-Path -Parent $PSScriptRoot }
$InstallRoot = $InstallRoot.TrimEnd('\')
$Scripts = Join-Path $InstallRoot 'scripts'
$Ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$KioskUser = 'kiosk'
try {
    $cfg = Get-Content -LiteralPath (Join-Path $InstallRoot 'config\kiosk_provisioning.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($cfg.kiosk_user) { $KioskUser = [string]$cfg.kiosk_user }
} catch { }

function Say([string]$Ko, [string]$En) { Write-Host $Ko; if ($En) { Write-Host ('    ' + $En) } }
function Write-Title([string]$Title) { Write-Host ''; Write-Host ('== ' + $Title + ' ' + ('=' * [Math]::Max(3, 96 - $Title.Length))) }
function Stop-Here([int]$Code) {
    if (-not $NoPause) { Write-Host ''; try { [void](Read-Host 'Enter = 닫기 / close') } catch { } }
    exit $Code
}
function Invoke-Script([string]$Name, [string[]]$Arguments) {
    $file = Join-Path $Scripts $Name
    if (-not (Test-Path -LiteralPath $file)) { Say "없음: $file" "missing: $file"; Stop-Here 2 }
    # Same console, not captured: kiosk_apply.ps1 reads the confirmation sentence and the kiosk password itself.
    $argString = '-NoProfile -ExecutionPolicy Bypass -File "' + $file + '"'
    if ($Arguments.Count) { $argString += ' ' + ($Arguments -join ' ') }
    $p = Start-Process -FilePath $Ps -ArgumentList $argString -NoNewWindow -PassThru
    $null = $p.Handle   # keep the handle so ExitCode is available after the wait
    $p.WaitForExit()
    return [int]$p.ExitCode
}

Write-Title 'POSEKIOSK 키오스크 잠금 (Tier 2) / POSEKIOSK kiosk lock-down (Tier 2)'
Say "컴퓨터 $env:COMPUTERNAME, 사용자 $env:USERDOMAIN\$env:USERNAME, 프로그램 $InstallRoot" "computer $env:COMPUTERNAME, user $env:USERDOMAIN\$env:USERNAME, program $InstallRoot"
Say '먼저 계획만 보여 주고, 바꾸기 전에 꼭 물어봅니다. 모든 변경은 기록되며 kiosk_undo.ps1 로 되돌릴 수 있습니다.' 'It shows the plan first and asks before changing anything. Every change is journaled and can be undone with kiosk_undo.ps1.'

# ---------------------------------------------------------------------------------------------- 1. elevation
$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Say '관리자 권한이 아닙니다. POSEKIOSK_Kiosk_Lockdown.cmd 를 더블클릭하고 Windows 확인 창에서 "예"를 누르세요.' 'Not elevated. Double-click POSEKIOSK_Kiosk_Lockdown.cmd and answer "Yes" in the Windows prompt.'
    Stop-Here 4
}
if (-not (Test-Path -LiteralPath (Join-Path $Scripts 'kiosk_apply.ps1'))) {
    Say "POSEKIOSK 이 $InstallRoot 에 설치되어 있지 않습니다. 먼저 INSTALL.cmd 로 설치하세요." "POSEKIOSK is not installed in $InstallRoot. Install it with INSTALL.cmd first."
    Stop-Here 2
}

# ---------------------------------------------------------------------------------------------- 2. dry run
Write-Title '1/3 계획 미리 보기 (아무것도 바꾸지 않음) / Plan preview (changes nothing)'
$rc = Invoke-Script 'kiosk_apply.ps1' @('-Tier', '2')
if ($rc -eq 3) {
    Write-Host ''
    Say '중단: 사전 점검이 거부했습니다 (위의 Pre-flight 줄 참고).' 'STOPPED: the pre-flight refused (see the Pre-flight lines above).'
    Say '가장 흔한 이유: 이 관리자 계정에 Windows 암호가 없습니다. 먼저 암호를 만드세요:' 'Most common reason: this administrator account has no Windows password. Set one first:'
    Say '  시작 > 설정 > 계정 > 로그인 옵션 > 비밀번호 > 추가 (안전한 곳에 적어 두기). 그다음 이 파일을 다시 실행하세요.' '  Start > Settings > Accounts > Sign-in options > Password > Add (write it down somewhere safe). Then run this file again.'
    Stop-Here 3
}
if ($rc -ne 0) { Say "미리 보기가 코드 $rc 로 끝났습니다. 위의 메시지를 확인하세요." "The preview ended with code $rc. Read the messages above."; Stop-Here $rc }

# ---------------------------------------------------------------------------------------------- 3. apply
Write-Title '2/3 적용 / Apply'
Say '위 계획(Plan)에서 SET 은 바뀔 항목, ok 는 이미 된 항목, WAIT 는 kiosk 계정에 처음 로그인한 뒤에 할 항목입니다.' 'In the plan above: SET = will be changed, ok = already done, WAIT = needs the first sign-in of the kiosk account.'
Say '적용하면: kiosk 표준 계정, 자동 시작 작업, 매일 04:00 재시작, 절전/알림 끄기 등. 다음에 확인 문장과 새 kiosk 암호(12자 이상)를 묻습니다.' 'Applying creates the standard account kiosk, the start-up task, the 04:00 restart, no sleep / no pop-ups etc. It then asks for the confirmation sentence and a new kiosk password (12+ characters).'
$answer = ''
try { $answer = Read-Host '지금 적용할까요? / Apply now? (Y/N)' } catch { }
if ($answer -notmatch '^\s*(y|yes|ㅛ)\s*$') { Say '적용하지 않았습니다. 아무것도 바뀌지 않았습니다.' 'Not applied. Nothing was changed.'; Stop-Here 0 }
$rc = Invoke-Script 'kiosk_apply.ps1' @('-Tier', '2', '-Apply')
if ($rc -eq 5) { Say '확인 문장이 맞지 않아 아무것도 바뀌지 않았습니다. 다시 실행하세요.' 'The confirmation sentence did not match: nothing was changed. Run this file again.'; Stop-Here 5 }
if ($rc -ne 0) {
    Say "적용 중 문제가 생겼습니다 (코드 $rc). 위의 FAILED 줄을 확인하세요. 그 전까지의 변경은 기록되어 있어 kiosk_undo.ps1 -Apply 로 되돌릴 수 있습니다." "Applying stopped with code $rc. Read the FAILED line above. Changes made before it are journaled and can be undone with kiosk_undo.ps1 -Apply."
    Stop-Here $rc
}

# ---------------------------------------------------------------------------------------------- 4. next step
Write-Title '3/3 다음 단계 / Next step'
$kioskProfile = @()
try { $kioskProfile = @(Get-CimInstance Win32_UserProfile -ErrorAction Stop | Where-Object { $_.LocalPath -and ((Split-Path -Leaf $_.LocalPath) -eq $KioskUser) }) } catch { $kioskProfile = @() }
if (-not $kioskProfile.Count) {
    Say "kiosk 계정에 아직 한 번도 로그인하지 않았습니다. 지금 할 일:" "The kiosk account has never signed in yet. Do this now:"
    Say "  1. 로그아웃 > '$KioskUser' 로 로그인 (방금 정한 kiosk 암호) > 바탕 화면이 나오면 로그아웃" "  1. Sign out > sign in as '$KioskUser' (the kiosk password you just chose) > when the desktop appears, sign out"
    Say '  2. 이 관리자 계정으로 다시 로그인 > POSEKIOSK_Kiosk_Lockdown.cmd 를 다시 더블클릭 (kiosk 사용자 설정을 마무리합니다)' '  2. Sign in again as this administrator > double-click POSEKIOSK_Kiosk_Lockdown.cmd again (it completes the kiosk user settings)'
    Stop-Here 0
}
Say '잠금 설정이 적용되었습니다. 남은 수동 단계:' 'The lock-down settings are applied. Remaining manual steps:'
Say '  1. 자동 로그인 (Autologon): 인터넷이 되는 다른 PC 에서 https://learn.microsoft.com/sysinternals/downloads/autologon 의 Autologon.zip 을 받아 USB 로 옮깁니다.' '  1. Automatic sign-in (Autologon): on another PC with internet, download Autologon.zip from https://learn.microsoft.com/sysinternals/downloads/autologon and bring it on a USB stick.'
Say "     Autologon64.exe > 속성 > 디지털 서명이 Microsoft Corporation 인지 확인 > 관리자 권한으로 실행: Username '$KioskUser', Domain '$env:COMPUTERNAME', Password = kiosk 암호, Enable." "     Check Autologon64.exe > Properties > Digital Signatures = Microsoft Corporation > run as administrator: Username '$KioskUser', Domain '$env:COMPUTERNAME', Password = the kiosk password, Enable."
Say '  2. 재시작: PC 가 kiosk 로 자동 로그인하고 키오스크를 시작해야 합니다. Windows 가 로그인할 때 Shift 를 누르고 있으면 관리자 계정을 고를 수 있는지 확인합니다.' '  2. Restart: the PC must sign in as kiosk by itself and start the kiosk. Check that holding Shift while Windows signs in still offers the administrator.'
Say '  3. 오프라인 시험: 네트워크를 모두 뽑고 다시 시작해 키오스크가 뜨는지 확인합니다.' '  3. Offline test: unplug every network, restart, and check that the kiosk starts.'
Say '  되돌리기: 관리자 PowerShell 에서  powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_undo.ps1 -Apply' '  Undo: elevated PowerShell:  powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_undo.ps1 -Apply'
Write-Host ''
Say '현재 상태 (스마트 앱 컨트롤 포함):' 'Current status (Smart App Control included):'
[void](Invoke-Script 'kiosk_status.ps1' ([string[]]@()))
Stop-Here 0
