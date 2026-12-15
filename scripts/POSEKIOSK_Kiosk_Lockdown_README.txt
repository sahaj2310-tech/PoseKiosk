POSEKIOSK 키오스크 잠금 (인수인계 때) / POSEKIOSK kiosk lock-down (at handover)
=====================================================================

[한국어]

!! 가장 먼저: Windows 관리자 계정에 암호를 만드세요 !!
   시작 > 설정 > 계정 > 로그인 옵션 > 비밀번호 > 추가 > 새 암호 입력 > 마침
   암호는 안전한 곳에 적어 두세요. 잠금 뒤에 관리자로 돌아오는 유일한 길입니다 (로그인할 때 Shift 를 누르고
   관리자 계정 선택). 암호가 없으면 잠금 스크립트는 아무것도 바꾸지 않고 멈춥니다.

준비
   - POSEKIOSK 이 설치되어 있어야 합니다 (INSTALL.cmd, 자가 진단 PASS).
   - 최종 카메라와 디스플레이를 연결하고, 'POSEKIOSK 키오스크 (창 모드)' 로 관리자 PIN, 화면 확인, 카메라 보정,
     체험 구역을 먼저 맞춥니다 (빠른 안내서).
   - 스마트 앱 컨트롤: Windows 보안 > 앱 및 브라우저 컨트롤 > 스마트 앱 컨트롤 설정 > 끄기 (이미 껐다면 그대로).

실행
   1. POSEKIOSK_Kiosk_Lockdown.cmd 를 더블클릭 > Windows 확인 창에서 "예".
      (설치된 PC 에서는 C:\POSEKIOSK\scripts\POSEKIOSK_Kiosk_Lockdown.cmd)
   2. 계획(Plan)을 보여 줍니다. 아무것도 바꾸지 않습니다.
   3. "지금 적용할까요? (Y/N)" 에 Y > 화면의 확인 문장(APPLY POSEKIOSK KIOSK ON <컴퓨터 이름>)을 그대로 입력 >
      새 kiosk 암호를 두 번 (12자 이상, 관리자 암호와 다르게).
   4. 화면의 다음 단계를 따릅니다:
      - 로그아웃 > kiosk 로 한 번 로그인 > 로그아웃 > 관리자로 로그인 > POSEKIOSK_Kiosk_Lockdown.cmd 다시 실행
      - 자동 로그인(Autologon, Microsoft Sysinternals): 다른 PC 에서 내려받아 USB 로 가져옵니다
      - 재시작: PC 가 kiosk 로 자동 로그인하고 키오스크가 뜨는지, Shift 로 관리자에 들어갈 수 있는지 확인
      - 네트워크를 모두 뽑고 다시 시작해도 키오스크가 뜨는지 확인

되돌리기 (관리자 PowerShell)
   powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_undo.ps1 -Apply
자세한 설명: C:\POSEKIOSK\docs\HANDOVER.ko.md 5장 (Tier 3 은 복구 연습 뒤에만, 5.6).


[English]

!! FIRST: give the Windows administrator account a password !!
   Start > Settings > Accounts > Sign-in options > Password > Add > new password > Finish
   Write it down somewhere safe. After the lock-down it is the only way back to the administrator (hold Shift while
   Windows signs in and pick the administrator). Without a password the lock-down script changes nothing and stops.

Before
   - POSEKIOSK must be installed (INSTALL.cmd, self-check PASS).
   - Connect the final camera and display and use 'POSEKIOSK 키오스크 (창 모드)' to set the admin PIN, the screen check,
     the camera calibration and the play zone first (quick guide).
   - Smart App Control: Windows Security > App & browser control > Smart App Control settings > Off (leave it if it
     is off already).

Run
   1. Double-click POSEKIOSK_Kiosk_Lockdown.cmd > answer "Yes" in the Windows prompt.
      (on an installed PC: C:\POSEKIOSK\scripts\POSEKIOSK_Kiosk_Lockdown.cmd)
   2. It shows the plan. Nothing is changed.
   3. "Apply now? (Y/N)": Y > type the confirmation sentence exactly as shown (APPLY POSEKIOSK KIOSK ON <computer name>) >
      the new kiosk password twice (12+ characters, not the administrator's).
   4. Follow the next step it prints:
      - sign out > sign in once as kiosk > sign out > sign in as the administrator > run POSEKIOSK_Kiosk_Lockdown.cmd again
      - automatic sign-in (Autologon, Microsoft Sysinternals): download it on another PC, bring it on a USB stick
      - restart: the PC must sign in as kiosk and start the kiosk by itself; check that Shift still reaches the
        administrator
      - unplug every network and restart: the kiosk must still start

Undo (elevated PowerShell)
   powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_undo.ps1 -Apply
Details: C:\POSEKIOSK\docs\HANDOVER.md section 5 (Tier 3 only after rehearsing the recovery, 5.6).
