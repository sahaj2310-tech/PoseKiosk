POSEKIOSK 자세 키오스크 - 오프라인 설치 안내 (한국어)
AI 인체 골격 추정 인터랙티브 교육 디바이스
====================================================================================================

버전 정보
  패키지      : @@ZIPNAME@@ (빌드 @@BUILD_DATE@@)
  git 커밋    : @@COMMIT@@ (@@COMMIT_DATE@@)
@@OVERLAY@@
  Python      : CPython @@PYTHON@@ 64비트 (python.org 공식 설치 파일, 함께 들어 있음)
  OpenVINO    : @@OPENVINO@@     PySide6 (Qt): @@PYSIDE6@@     NumPy: @@NUMPY@@
  자세한 내용 : VERSION.txt, 파일 무결성: MANIFEST.sha256

이 패키지는 인터넷 없이 같은 구성의 키오스크 PC 에 POSEKIOSK 프로그램과 실행 환경을 설치합니다.
(영문 안내: README_INSTALL.en.txt)


1. 필요 조건
----------------------------------------------------------------------------------------------------
  - 같은 구성의 PC: GMKtec K17 (Intel Core Ultra 5 226V, Arc 130V GPU, Intel AI Boost NPU, 16 GB),
    Windows 11 Pro 24H2 이상 (빌드 26100+), 64비트.
  - 관리자 계정 (설치 중 Windows 확인 창에 "예" 한 번).
  - C: 드라이브 여유 공간 5 GB 이상 (권장 10 GB).
  - 인터넷은 필요 없습니다. Python, 프로그램 패키지(wheel), AI 모델이 모두 들어 있습니다.
  - 그래픽/NPU 드라이버는 원래 PC 와 같은 상태가 좋습니다 (Windows 업데이트로 설치된 Intel 드라이버).
  - 카메라와 79인치 세로형 디스플레이는 설치에 필요하지 않습니다 (설치 후 설정).


2. 설치 순서
----------------------------------------------------------------------------------------------------
  1) zip 파일을 USB 메모리 등으로 키오스크 PC 에 복사합니다.
     웹 브라우저나 메일로 받은 경우: zip 파일 오른쪽 클릭 > 속성 > "차단 해제" 체크 > 확인.
  2) zip 을 로컬 폴더에 "모두 압축 풀기" 합니다 (예: C:\Temp\@@ZIPBASE@@).
     zip 안에서 바로 실행하지 마세요. 네트워크 드라이브도 피하세요.
  3) 압축을 푼 폴더의 INSTALL.cmd 를 두 번 클릭하고, Windows 확인 창에서 "예" 를 누릅니다.
  4) 설치가 진행됩니다 (보통 5-10분). 마지막에 "자가 진단" 결과와 다음 단계가 표시됩니다.
     창은 아무 키나 누르면 닫힙니다.
  5) 다시 설치(업그레이드)할 때도 새 패키지의 INSTALL.cmd 를 실행하면 됩니다.
     키오스크 데이터(C:\ProgramData\POSEKIOSK)는 그대로 유지됩니다.

  설치 기록: C:\ProgramData\POSEKIOSK-Install\logs\install_<시각>.log 와 selfcheck_<시각>.json


3. 설치 프로그램이 하는 일
----------------------------------------------------------------------------------------------------
  1) 사전 점검: 관리자 권한, 64비트 Windows, 여유 공간, 패키지 전체의 SHA-256 검사(MANIFEST.sha256),
     패키지 파일의 "인터넷에서 받은 파일" 표시(Mark-of-the-Web) 제거, 실행 중인 POSEKIOSK 이 없는지 확인.
  2) Python: 모든 사용자용 python.org Python 3.13 (Python Software Foundation 서명)이 이미 있으면 그것을
     사용합니다. 없으면 함께 들어 있는 python-@@PYTHON@@-amd64.exe 의 서명을 확인한 뒤 조용히 설치합니다
     (C:\Program Files\Python313, 모든 사용자, PATH 변경 없음, 파일 연결 없음, py 런처 없음).
  3) 업그레이드: 이전 버전의 프로그램 폴더를 옆으로 옮겨 두었다가 설치가 끝나면 지웁니다.
  4) scripts\deploy_env.ps1 을 오프라인으로 실행: C:\POSEKIOSK\.venv 새로 만들기, 고정된 패키지 6개
     (numpy, openvino, PySide6-Essentials, PySide6-Addons, shiboken6, comtypes) 설치, GPL 전용/미사용 Qt
     부분 삭제(목록 기록), OpenVINO 원격 측정 끔, 프로그램 복사(posekiosk, config, library, models\ov,
     scripts, docs), 라이선스 문서와 THIRD_PARTY_NOTICES.txt, 서명 보고서(C:\POSEKIOSK\deploy\).
     이전 .venv 는 .venv.old-<시각> 으로 이름이 바뀌며, 가장 최근 것 하나만 남깁니다(되돌리기용).
  5) C:\POSEKIOSK 에 VERSION.txt, 이 안내문, installer\ (selfcheck.py, uninstall.ps1, UNINSTALL.cmd) 복사.
  6) 바로 가기 (설치한 관리자의 바탕 화면 + 시작 메뉴 "POSEKIOSK" 폴더):
       - POSEKIOSK 실행 (Run POSEKIOSK)     : 프로그램 실행. 실제 키오스크와 같은 전체 화면. 관리자 PIN 으로 종료. (POSEKIOSK 아이콘)
       - POSEKIOSK 키오스크 (창 모드)   : 창으로 실행 (카메라 사용, 데이터 C:\ProgramData\POSEKIOSK). 설정/보정용.
       - POSEKIOSK 시뮬레이터           : 카메라 없이 화면 흐름 확인 (데이터는 사용자별 %LOCALAPPDATA%\POSEKIOSK\simulator).
       - (시작 메뉴만) POSEKIOSK 자가 진단 (self-check)
  7) 자가 진단 (카메라 불필요): Python 과 패키지 불러오기, 모델 SHA-256, OpenVINO 장치 목록(CPU/GPU/NPU),
     엔진 시작 자가 시험(NPU 와 GPU 에서 모델 컴파일 및 자체 검사, 합성 영상으로 추론), 설정 파일 검사,
     감독 프로그램 계획, 시뮬레이터로 앱 화면 한 장 그리기. 결과: PASS / WARN / FAIL.


4. 설치 프로그램이 하지 않는 일
----------------------------------------------------------------------------------------------------
  - 키오스크 잠금(kiosk 계정, 자동 로그인, 셸 교체, 정책)은 적용하지 않습니다. 인수인계 때 사람이 직접
    합니다 (아래 5장, docs\HANDOVER.ko.md 5장).
  - 보호 보관소(C:\POSEKIOSK-Vault)와 그 예약 작업을 만들지 않습니다.
  - 스마트 앱 컨트롤, Defender, BitLocker, Windows 설정을 바꾸지 않습니다.
  - 인터넷에 연결하거나 무엇을 올리지(업로드) 않습니다.
  - 카메라 보정, 체험 구역, 관리자 PIN 은 설정하지 않습니다 (첫 실행 때 관리자 화면에서).
  - C:\ProgramData\POSEKIOSK (설정, 보정, 운동, 기록, 로그)은 지우거나 바꾸지 않습니다.


5. 설치 다음 단계 (docs\HANDOVER.ko.md)
----------------------------------------------------------------------------------------------------
  1) 관리자 계정에 암호를 설정합니다: 설정 > 계정 > 로그인 옵션 > 암호.
     (잠금 후 Shift 를 누른 채 로그인하는 비상 출구입니다. 암호가 없으면 Tier 2 가 거부됩니다.)
  2) 상태 확인 (관리자 PowerShell):
       powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_status.ps1
  3) 카메라와 디스플레이를 연결하고 "POSEKIOSK 키오스크 (창 모드)" 로 카메라, 보정, 체험 구역을 맞춥니다
     (안내서 3장).
  4) 키오스크 잠금. 가장 쉬운 방법: C:\POSEKIOSK\scripts\POSEKIOSK_Kiosk_Lockdown.cmd 를 더블클릭 > "예"
     (먼저 옆의 POSEKIOSK_Kiosk_Lockdown_README.txt 를 읽고 1) 의 관리자 암호를 만드세요. 계획을 보여 주고 묻고 적용합니다).
     직접 하려면 (안내서 5.3절 순서 그대로, 관리자 PowerShell. 스크립트는 항상
     "powershell -NoProfile -ExecutionPolicy Bypass -File" 로 시작합니다. .ps1 경로만 입력하면 Windows 가 거부합니다):
       powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_apply.ps1 -Tier 2
            (미리 보기, 아무것도 바꾸지 않음)
       powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_apply.ps1 -Tier 2 -Apply
            (확인 문장 입력, kiosk 암호 12자 이상)
     kiosk 로 한 번 로그인 후 로그아웃 -> 같은 명령 다시 -> Autologon(수동) -> 스마트 앱 컨트롤 끄기(아래 6장)
     -> 재시작 -> Shift 비상 출구 확인 -> 오프라인 시작 시험(5.5절). Tier 3 은 복구 연습 후에만.
  5) 보호 보관소가 필요하면 (안내서 5.7절):
       powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\vault_setup.ps1
  되돌리기 (먼저 미리 보기, 그다음 -Apply 를 붙여서):
       powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_undo.ps1


6. 스마트 앱 컨트롤 (Smart App Control)
----------------------------------------------------------------------------------------------------
  - 소유자 결정(2026-11-14): 코드 서명을 하지 않고, 인수인계 때 스마트 앱 컨트롤을 끕니다.
    사람이 Windows 보안 앱에서 직접 끕니다 (스크립트는 읽기만 함, 안내서 5.4절):
      시작 > "Windows 보안" > 앱 및 브라우저 컨트롤 > 스마트 앱 컨트롤 설정 > 끄기.
    다시 켜는 것은 보장되지 않으므로 영구적인 결정으로 생각하세요.
  - 설치 자체는 스마트 앱 컨트롤이 켜져 있어도 됩니다: Python, OpenVINO, Qt 는 서명되어 있습니다.
    서명되지 않은 NumPy 파일 약 20개는 인터넷 평판 확인으로 허용되므로, 스마트 앱 컨트롤이 켜진
    PC 에서는 설치와 자가 진단을 인터넷에 연결된 상태에서 하는 것이 안전합니다.
    인터넷 없이 켜진 상태로 차단되면 자가 진단의 imports 가 FAIL (WinError 4551) 이 됩니다.
  - 서명 보고서: C:\POSEKIOSK\deploy\unsigned_binaries.txt


7. 문제 해결
----------------------------------------------------------------------------------------------------
  - "관리자 권한" 창이 안 뜸 / 아무 일도 없음: INSTALL.cmd 오른쪽 클릭 > 관리자 권한으로 실행.
  - "Missing installer\install.ps1": zip 안에서 실행한 경우입니다. 전체를 로컬 폴더에 푼 뒤 실행하세요.
  - "패키지가 손상되었습니다": 복사 중 손상. zip 을 다시 복사하고 다시 풉니다.
  - "POSEKIOSK 이 실행 중입니다": 관리자 PIN 으로 키오스크를 끝내거나 kiosk 사용자를 로그아웃한 뒤 다시 실행.
  - "Python 이 모든 사용자용으로 설치되지 않았습니다": 같은 버전 Python 이 이 사용자 전용으로 이미 설치되어
    있는 경우입니다. 설정 > 앱 > 설치된 앱 에서 "Python 3.13.x (64-bit)" 를 제거하고 다시 실행하세요.
  - deploy_env.ps1 실패: 로그의 "FAILED:" 줄을 확인합니다. 이전 파일은 C:\POSEKIOSK\.old-app-<시각> 과
    C:\POSEKIOSK\.venv.old-<시각> 에 남아 있습니다. 원인을 고친 뒤 INSTALL.cmd 를 다시 실행합니다.
  - 자가 진단 openvino_devices 가 WARN (NPU 또는 GPU 없음): 장치 관리자에서 Intel Arc 그래픽과
    "Intel(R) AI Boost" (신경망 처리 장치) 드라이버를 확인합니다. 엔진은 GPU/CPU 로 계속 동작합니다.
  - 자가 진단 engine_selftest 가 WARN: NPU 자체 검사 실패로 GPU 에서 동작합니다. 드라이버 버전을 원래 PC 와
    맞추세요. FAIL 이면 selfcheck_<시각>.json 의 traceback 을 개발자에게 전달합니다.
  - 자가 진단 app_smoke 가 FAIL: 그래픽 드라이버 문제일 수 있습니다. 시작 메뉴 "POSEKIOSK 자가 진단" 으로
    다시 확인하세요.
  - 자가 진단만 다시: 시작 메뉴 > POSEKIOSK > POSEKIOSK 자가 진단 (self-check).
  - 키오스크 운영 중 문제: docs\HANDOVER.ko.md 7장 (문제 해결), 로그 C:\ProgramData\POSEKIOSK\log\.
  - OpenVINO GPU 모델 캐시는 절대 켜지 마세요 (이 드라이버에서 모델을 조용히 손상시킵니다).
    프로그램은 NPU/CPU 캐시만 사용하며 C:\ProgramData\POSEKIOSK 아래에 만듭니다.


8. 제거
----------------------------------------------------------------------------------------------------
  UNINSTALL.cmd (이 패키지 또는 C:\POSEKIOSK\installer\) 를 두 번 클릭 -> "예".
  C:\POSEKIOSK 과 바로 가기를 지웁니다. 키오스크 데이터 C:\ProgramData\POSEKIOSK 은 D 를 고를 때만 지웁니다
  (확인 문장 입력). 키오스크 잠금이 적용되어 있으면 먼저 kiosk_undo.ps1 -Apply 로 되돌려야 합니다.
  Python 3.13 은 남겨 둡니다 (설정 > 앱 에서 제거 가능).


9. 패키지 구성
----------------------------------------------------------------------------------------------------
  INSTALL.cmd / UNINSTALL.cmd     설치 / 제거 (관리자 확인 한 번)
  README_INSTALL.ko.txt / .en.txt 이 안내문
  VERSION.txt / MANIFEST.sha256   버전, 커밋 / 모든 파일의 SHA-256
  installer\                      install.ps1, uninstall.ps1, selfcheck.py
  app\                            프로그램 (git 커밋 @@COMMIT_SHORT@@ 의 내용) + models\ov (AI 모델, MODEL_MANIFEST.json)
  python\                         python.org Python @@PYTHON@@ 설치 파일 (PSF 서명)
  wheelhouse\                     고정 버전 패키지 6개 (cp313, win_amd64)
  licence_texts\                  LGPL-3.0, GPL-3.0, LGPL-2.1 원문 (gnu.org)
