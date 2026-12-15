# POSEKIOSK 키오스크 운영 스크립트 / POSEKIOSK kiosk operator scripts

한국어가 먼저, English follows below.

근거 자료: `research/notes/R6_windows_kiosk.md` (특히 12절), `docs/ARCHITECTURE.md` 13.3·13.5절, `config/kiosk_provisioning.json`.

---

## 한국어

### 1. 원칙

- Windows 수준의 키오스크 잠금(자동 로그인, 셸 교체, 정책)은 **인수인계 때에만** 적용합니다. 개발 PC에서는 앱 수준 기능(전체 화면, 우선순위, 절전 방지, 자동 재시작)만 사용합니다.
- 모든 변경 스크립트는 **기본이 모의 실행(dry run)** 입니다. `-Apply` 와 운영자가 직접 입력하는 확인 문장(`APPLY POSEKIOSK KIOSK ON <컴퓨터 이름>`)이 둘 다 있어야만 바뀝니다.
- 바꾸기 **직전에** 이전 값을 저널(`C:\ProgramData\POSEKIOSK-Provisioning\journal.json`)에 기록하므로 `kiosk_undo.ps1` 이 "원래 없던 값"까지 정확히 되돌립니다. 두 번 실행해도 안전합니다.
- **스마트 앱 컨트롤(Smart App Control), Defender 실시간 보호, BitLocker 는 절대 건드리지 않습니다.** 설정 파일이 그런 대상을 가리키면 스크립트가 거부합니다.
- 실행 방법(관리자 PowerShell): `powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\<스크립트>.ps1 ...`
  스크립트는 브라우저 다운로드나 메일 첨부가 아니라 git 이나 이 PC에서 포맷한 USB로 옮기세요 (Mark-of-the-Web, R6 3.4).

### 2. 파일

| 파일 | 하는 일 |
|---|---|
| `kiosk_apply.ps1` | 단계(Tier)별 키오스크 설정. 기본은 Tier 1 모의 실행 |
| `kiosk_undo.ps1` | 저널을 거꾸로 되돌림. 기본은 모의 실행 |
| `kiosk_status.ps1` | 읽기 전용 상태 보고(표 + JSON): 각 설정 상태, 스마트 앱 컨트롤, 차단 이벤트 3077/3033, 비정상 종료, 카메라, 디스플레이, 재부팅 대기 |
| `kiosk_common.psm1` | 위 스크립트들의 공용 엔진 (읽기·적용·되돌리기) |
| `run_kiosk.ps1` | 키오스크 실행: 서명된 인터프리터 확인 후 `python -m posekiosk.supervisor` 실행·재시작 |
| `run_dev.ps1` | 개발 실행: 미리보기 창, `var\` 데이터 폴더 |
| `deploy_env.ps1` | 납품용 실행 환경을 `C:\POSEKIOSK` 에 구성 (허용 목록, GPL Qt 제거, 라이선스, 서명 안 된 파일 목록) |
| `build_installer.ps1` | 같은 구성 PC 용 오프라인 설치 zip 만들기 (기본 = 미리 보기, `-Apply` 로 빌드): git 커밋의 코드, `models\ov`, python.org 3.13 설치 파일, wheel, 라이선스 원문, `INSTALL.cmd` / `UNINSTALL.cmd` (`installer\` 의 원본 사용) |
| `offline_trust_test.ps1` | 첫 오프라인 행사 전에 반드시 하는 오프라인 신뢰 시험 |
| `vault_sync.ps1` | 보호 보관소 `C:\POSEKIOSK-Vault` 로 복사만 함(절대 지우지 않음): git 전체 브랜치·태그, 작업 폴더, 키오스크 DB (9절) |
| `vault_setup.ps1` | 보관소 보호(권한) + SYSTEM 예약 작업, `-Status`, `-Undo`(작업만 제거), `-Interim`(관리자 없이 임시 작업) |
| `admin_setup.ps1` | 아침 관리자 설정: 암호 확인 → `deploy_env` → `vault_setup` → Tier 1 → 상태 (바탕 화면 `POSEKIOSK_admin_setup.cmd` 가 실행) |
| `../config/kiosk_provisioning.json` | 모든 설정 항목(단계, 위험도, 한/영 설명, 적용·확인·되돌리기 방법, 검증 여부) |

### 3. 단계 (Tier)

단계는 누적됩니다 (`-Tier 2` = 1 + 2). `-Only id1,id2` / `-Skip id` 로 항목을 고를 수 있습니다. "best-effort(미검증)" 표시는 연구에서 확인하지 못한 항목이며 `kiosk_status.ps1` 이 실제 결과를 그대로 보고합니다.

- **Tier 1 (위험 낮음)**: 절전·화면 끄기·최대 절전·디스크 시간 0, 전원/절전 버튼·덮개 동작 없음, 깨울 때 암호 없음, USB 선택적 절전 끄기, Windows 업데이트 03:00 설치 + 활동 시간 06-23시 + 알림 끄기, 자동 유지 관리 04:45, Defender 검사 04:30 예약(끄지 않음), 알림·팁·위젯·Copilot·Recall 끄기, 고정 키 등 단축키 끄기, python 충돌 덤프(WER LocalDumps), 관리자 바탕 화면의 되돌리기 실행 파일.
- **Tier 2 (위험 중간)**: 표준 사용자 `kiosk` 생성, 폴더 권한, 최대 절전/빠른 시작 끄기, Sysinternals Autologon 자동 로그인(**수동 단계**: 스크립트는 받거나 실행하지 않고 절차만 안내하고 결과를 확인), 부팅 시 자동 로그인 사용자 복원 작업, 로그인 시 `run_kiosk.ps1` 로 감독자 실행 작업(1분마다 확인), 매일 04:00 재시작 작업, 스마트 앱 컨트롤 끄기(**수동 단계**, 소유자 결정: 운영자가 Windows 보안 앱에서 끄고 스크립트는 확인만 함), (선택) 한국어 음성.
- **Tier 3 (리허설 필수, `-Tier 3 -RehearsedRecovery`)**: kiosk 사용자 전용 셸을 `run_kiosk.ps1` 로 교체, Windows 키·작업 관리자·잠금 막기, 가장자리 스와이프·잠금 화면 끄기, (선택) 프로세서 조정.

### 4. 인수인계 순서

1. 관리자 계정(키오스크 계정이 아닌)에 **암호를 설정**합니다. 사전 점검이 이것 없이는 Tier 2 를 거부합니다.
2. python.org 의 CPython 3.13 (현재 3.13.17)을 **모든 사용자용**으로 설치합니다 (예: `C:\Program Files\Python313`). 사용자 프로필 안의 Python 은 kiosk 계정이 읽을 수 없습니다.
3. `deploy_env.ps1` (모의 실행) → `deploy_env.ps1 -BasePython "C:\Program Files\Python313\python.exe" -LicenceTextsDir <LGPL/GPL 원문 폴더> -Apply`.
4. `kiosk_status.ps1` 로 현재 상태 확인 → `kiosk_apply.ps1 -Tier 2` (모의 실행) 결과 검토.
5. 관리자 PowerShell 에서 `kiosk_apply.ps1 -Tier 2 -Apply` (kiosk 암호 입력, 12자 이상, 관리자 암호와 다르게).
6. kiosk 로 한 번 로그인했다가 로그아웃 → 다시 `kiosk_apply.ps1 -Tier 2 -Apply` (kiosk 사용자 설정 중 "deferred" 였던 항목 적용).
7. 안내에 따라 수동 단계(Autologon, Windows 보안 앱에서 스마트 앱 컨트롤 끄기) → `kiosk_status.ps1 -MountKioskHive` (관리자) 로 모두 applied 인지 확인.
8. 재부팅: kiosk 로 자동 로그인 → 앱 시작 확인. **Shift 를 누른 채 로그인하면 관리자 계정을 고를 수 있는지 반드시 확인**합니다.
9. `offline_trust_test.ps1` 시험 (7절).
10. Tier 3 는 복구 절차(5절)를 실제로 연습한 뒤에만: `kiosk_apply.ps1 -Tier 3 -RehearsedRecovery -Apply`.

### 5. 상태 / 되돌리기 / 복구

- 어떤 항목이 실패하면 `kiosk_apply.ps1` 은 거기서 멈춥니다(그 전 변경은 저널에 기록됨). 원인을 고치거나 `-Skip <id>` 로 다시 실행하거나 되돌립니다.
- 상태: `kiosk_status.ps1` (표), `kiosk_status.ps1 -Json`, `-OutFile <경로>`. kiosk 사용자 설정을 읽으려면 관리자 PowerShell 에서 `-MountKioskHive`.
- 되돌리기: `kiosk_undo.ps1` (모의 실행으로 무엇이 바뀔지 확인) → `kiosk_undo.ps1 -Apply` (`UNDO POSEKIOSK KIOSK ON <컴퓨터 이름>` 입력). 일부만: `-Only kiosk_custom_shell`. 관리자 바탕 화면의 `POSEKIOSK kiosk undo.cmd` 를 "관리자 권한으로 실행" 해도 됩니다. Autologon 은 마지막에 `Autologon64.exe` → Disable 로 저장된 암호를 지웁니다.
- 탈출구(항상 유지):
  1. 로그인할 때 **Shift 를 누르고 있으면** 자동 로그인을 건너뛰고 관리자로 로그인할 수 있습니다.
  2. 키오스크 화면에서 Ctrl+Alt+Del → 로그아웃(막지 않음) → Shift.
  3. 앱의 관리자 PIN 으로 종료하면(종료 코드 0) `run_kiosk.ps1` 이 로그아웃합니다.
  4. Windows 복구 환경(WinRE): 로그인 화면의 전원 버튼 → Shift 누른 채 "다시 시작" → 문제 해결 → 시작 설정 → 안전 모드, 또는 시스템 복원.
  5. 저널이 없을 때의 최소 수동 복구(관리자 PowerShell): `Unregister-ScheduledTask -TaskPath '\POSEKIOSK\' -TaskName KioskSupervisor -Confirm:$false` (NightlyRestart, AssertAutologonUser 도 같은 방법), `reg add "HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon" /v AutoAdminLogon /t REG_SZ /d 0 /f`, kiosk 사용자의 `Software\Microsoft\Windows\CurrentVersion\Policies\System\Shell` 값 삭제(`reg load` 로 kiosk 하이브를 불러온 뒤).

### 6. 검은 화면으로 부팅될 때

1. **2분 기다립니다.** 감독자가 앱을 다시 시작하거나 점검 화면을 띄웁니다. 카메라·디스플레이 케이블과 모니터 입력 선택을 확인합니다.
2. `Win+Ctrl+Shift+B` (그래픽 드라이버 재시작)를 눌러 봅니다.
3. `Ctrl+Alt+Del` → **로그아웃** → 로그인 화면에서 **Shift 를 누른 채** 관리자 계정으로 로그인합니다. (Tier 3 를 적용하지 않았다면 `Ctrl+Shift+Esc` → 작업 관리자 → 새 작업 실행 → `explorer.exe` 도 가능)
4. 관리자 계정에서 `kiosk_status.ps1` 실행: 스마트 앱 컨트롤 차단 이벤트(3077)가 `C:\POSEKIOSK` 파일에 대해 보이면 7절 문제입니다. 로그: `C:\ProgramData\POSEKIOSK\log\run_kiosk.log`, 감독자/앱 로그도 같은 폴더.
5. 셸 교체(Tier 3)가 원인이면: `kiosk_undo.ps1 -Only kiosk_custom_shell -Apply` 후 재부팅.
6. 화면이 전혀 반응하지 않으면 전원 버튼을 **4초 이상** 눌러 강제로 끄고(짧게 누르는 동작은 "아무 것도 안 함"으로 설정됨) 다시 켠 뒤 3번부터. 관리자도 검은 화면이면 5절의 WinRE → 안전 모드 → `kiosk_undo.ps1 -Apply`.
7. 79인치 세로 디스플레이는 해상도·회전이 다를 수 있습니다: `kiosk_status.ps1` 의 디스플레이 항목과 앱 설정 `display.rotation_deg` 를 확인합니다.

### 7. 스마트 앱 컨트롤 결정 (소유자 결정)

**소유자 결정(2026-11-14): 코드 서명은 하지 않고, 인수인계 때 스마트 앱 컨트롤을 끕니다.** 개발 중에는 켜 둡니다. 끄는 일은 Tier 2 의 수동 항목 `smart_app_control_off` 가 안내하며 운영자가 Windows 보안 앱에서 직접 합니다. 스크립트는 상태만 읽고 절대 쓰지 않습니다. 끈 뒤에는 오프라인 재부팅 시작 시험을 합니다. 다시 켜는 것은 보장되지 않습니다(R6 3.8). 아래는 이 결정의 배경입니다. 서명된 파일(CPython, OpenVINO, Qt)은 오프라인에서도 열리지만, **NumPy 의 서명 없는 파일 20개**(측정: 2026-11-14, `deploy_env.ps1 -PreviewSignatures`)는 클라우드 평판으로만 허용되고 그 판정은 약 24시간(일부 파일은 7일) 뒤 만료됩니다(R6 3.5, 추정). 오프라인 키오스크가 그 뒤 재부팅하면 `WinError 4551` 로 막힐 수 있습니다.

먼저 `offline_trust_test.ps1` 로 시험합니다: 온라인에서 `-Phase Record` → 모든 네트워크 끊기 → 표시된 시각까지 대기(최소 25시간, 이 PC에서는 OpenBLAS DLL 때문에 7일) → 재부팅 → 키오스크 사용 → `-Phase Check -RecordFile <기록>`. FAIL 이면 아래 셋 중 하나를 소유자가 고릅니다.

1. **POSEKIOSK 서명** (권장, 스마트 앱 컨트롤 유지): Microsoft Artifact Signing(한국 법인 가능)으로 서명 없는 NumPy 파일을 카탈로그 또는 개별 서명. 출시마다 다시 서명. 서명 후 시험 반복.
2. **매일 인터넷 연결 보장**: 키오스크가 하루 한 번 이상 인터넷(Microsoft 평판 조회)에 연결되도록 운영.
3. **스마트 앱 컨트롤 끄기**: 소유자가 Windows 보안 앱에서 직접 결정·수행 (26H2 에서는 다시 켤 수 있다고 문서화되어 있으나 확실하지 않음, R6 3.8). Defender, 표준 사용자 계정, 네트워크 없음이 남은 보호입니다. 스크립트는 이 작업을 하지 않습니다.

### 8. 개발용 실행

`run_dev.ps1` (감독자 + 미리보기 창), `run_dev.ps1 -Mode direct` (엔진 콘솔 + 앱), `run_dev.ps1 -Mode app -Sim duel` (카메라·엔진 없이 시뮬레이터). 모두 `-DryRun` 으로 명령만 볼 수 있습니다. venv 활성화가 필요 없습니다.

### 9. 보호 보관소와 아침 관리자 설정 (소유자 결정 2026-11-15)

**보호 보관소 `C:\POSEKIOSK-Vault`**: 프로젝트를 지우거나 덮어써도 복사본이 남도록, 복사만 하고 절대 지우지 않는 보관소입니다. 바탕 화면의 작업 폴더는 그대로 편집 가능합니다(거기에 삭제 금지 권한을 걸면 git·테스트·스튜디오 저장이 멈춤).

| 위치 | 내용 |
|---|---|
| `git\posekiosk.git` | bare 저장소. 프로젝트의 **모든 브랜치와 태그**를 강제 갱신으로 가져오고 **절대 정리(prune)하지 않음**. 프로젝트에서 지운 브랜치도 남고, reflog 는 영원히 보관(`core.logAllRefUpdates=always`, `gc.reflogExpire`/`gc.reflogExpireUnreachable`/`gc.pruneExpire = never`, gc 안 함). 분리된 워크트리 HEAD 와 stash 는 `refs/posekiosk-vault/*` |
| `git\snapshot.git` | 프로젝트 `.git` 의 원본 복사(refs, reflog, objects). 설정 파일은 스크립트가 직접 씀 → SYSTEM 이 프로젝트의 `.git\config`·hook 에 적힌 것을 절대 실행하지 않음. 실행 중인 git 과 잠금 충돌 없음 |
| `files\working-tree` | 작업 폴더 전체(커밋 안 된 작업, models, _reference, 연구 데이터). 제외: `.git`, `.venv`, `__pycache__`, `.claude\worktrees`, `research\tmp`, `var\sim`, 캐시(`var\ov_cache`, `var\cache`), 도구 캐시. `/PURGE`·`/MIR` 없음 |
| `files\superseded\<날짜>\<시각>\<working-tree 또는 data-root>` | 덮어쓰기 직전의 이전 보관본(비우거나 되돌린 파일이 유일한 좋은 복사본을 대신하지 못하게). 복사한 곳의 이름(`working-tree`, `data-root`) 아래 원래 상대 경로로. **영구 보관**. 내용이 같은 파일, 로그(`*.log`), `var\shots`(테스트 스크린숏)·데이터 폴더의 `log` 는 최신본만 둠 |
| `files\data-root\data-root` | 키오스크 데이터 폴더 `C:\ProgramData\POSEKIOSK` (있을 때; 캐시 `ov_cache`·`cache` 제외, `log` 는 최신본만). 정션/심볼릭 링크이면 복사하지 않음. `-DataRoot` 로 데이터 폴더를 더 주면 두 번째부터 `files\data-root\data-root-2`, `data-root-3` … |
| `quarantine` | 보호 전에 만들어진 `bin` 폴더(누구나 쓸 수 있던 때) - 실행하지 않음 |
| `db\<날짜>\<시각>\<project 또는 data-root>` | SQLite DB(작업 폴더의 `var\posekiosk.sqlite` → `project\var\posekiosk.sqlite`, 데이터 폴더의 `posekiosk.sqlite` → `data-root\posekiosk.sqlite`): python.org 서명 인터프리터의 백업 API(일관된 한 파일 + `quick_check`), 없으면 DB+`-wal`+`-shm` 을 함께 복사. 바뀐 DB 만 |
| `logs` | `vault_sync_<월>.log`(크기·시간·결과), `changed_<날짜>.log`(복사된 파일 목록), `last_run.json`, `admin_setup_*.log` |

- 보관 기간: `db\` 의 날짜 폴더(DB 스냅숏)만 30일 뒤 지움(최신 7개는 항상 유지). `files\superseded\` 는 영구 보관(`-SupersededKeepDays N` 을 주면 같은 규칙으로 정리). 그 밖에는 아무것도 지우지 않습니다.
- 디스크 여유가 20 GB 미만이면 먼저 위의 보관 기간 정리를 하고, 그래도 부족하면 그 회차는 아무것도 복사하지 않습니다(종료 코드 32). 예상 증가량: 개발 중 하루 수십~수백 MB(대부분 코드·문서·연구 결과의 이전 판), 인수인계 후에는 키오스크 DB 스냅숏(30일분)과 데이터 폴더 변경분 정도.
- 프로젝트 폴더가 없어지거나 정션이면 프로젝트는 복사하지 않고(보관소의 기존 복사본은 그대로) 데이터 폴더만 계속 복사합니다(종료 코드 32). `.git` 만 없어진 경우 파일 복사는 계속(git 비트 1).
- 잠금 파일로 두 실행이 겹치지 않습니다. 종료 코드(비트): 0 정상, 1 git, 2 파일, 4 DB, 8 검증/보관/로그(심어진 git 파일을 치운 경우 포함), 16 다른 실행 중, 32 시작 불가·프로젝트 없음·디스크 부족.
- SYSTEM 안전: 보관소 git 저장소의 설정은 매번 고정 템플릿으로 다시 씀(심어진 `include.path` 등 무시), `commondir`·`alternates`·`grafts`·`shallow` 파일은 `.untrusted-<시각>` 으로 이름을 바꿔 무시, hook 은 실행 중 잠금 파일 아래(존재할 수 없는 경로)에서만 찾음, file 전송만 허용. 복사 원본이 정션이면 거부(누구나 `C:\ProgramData\POSEKIOSK` 을 다른 폴더로 향하는 정션으로 만들 수 있음).
- `vault_setup.ps1 -Apply`(관리자): 임시 사용자 작업 제거 → 권한(상속 끔, SYSTEM·Administrators 모든 권한, 인증된 사용자 읽기·실행, 소유자 Administrators) → **보호한 뒤에** `bin` 을 채움(`vault_sync.ps1`, Program Files 에 Git·Python 3.13 이 없으면 서명 확인 후 그 런타임도 - SYSTEM 작업은 일반 사용자가 바꿀 수 있는 파일을 실행하지 않음; 보호 전에 있던 `bin` 은 `quarantine\` 으로 옮기고 실행하지 않음) → SYSTEM 예약 작업 `\POSEKIOSK\POSEKIOSK Vault Sync`(부팅 5분 뒤 + 매시간) → 첫 실행 결과 확인. 이전 상태는 `C:\POSEKIOSK-Vault\setup\journal.json` 에 기록.
- 상태: `vault_setup.ps1 -Status`. 되돌리기: `vault_setup.ps1 -Undo -Apply` = 예약 작업만 제거, **데이터와 보호 권한은 그대로**.
- **보관소 삭제는 일부러 하는 관리자 작업입니다**(스크립트 없음): 관리자 PowerShell 에서 `vault_setup.ps1 -Undo -Apply` 후 `Remove-Item -LiteralPath C:\POSEKIOSK-Vault -Recurse -Force`.
- 복구: 브랜치 `git clone C:\POSEKIOSK-Vault\git\posekiosk.git <폴더>` 또는 프로젝트에서 `git fetch C:\POSEKIOSK-Vault\git\posekiosk.git "refs/heads/*:refs/remotes/vault/*"`, 이전 커밋은 `git --git-dir=C:\POSEKIOSK-Vault\git\posekiosk.git reflog show refs/heads/<브랜치>`. 파일은 `files\working-tree`(키오스크 데이터는 `files\data-root\data-root`) 또는 `files\superseded\<날짜>\<시각>\working-tree`(`...\data-root`) 에서 복사. DB 는 앱을 멈춘 뒤 `db\<날짜>\<시각>\project\var\posekiosk.sqlite`(키오스크: `db\<날짜>\<시각>\data-root\posekiosk.sqlite`) 를 제자리에 복사(`-wal`/`-shm` 은 지움).

**아침 관리자 설정**: 바탕 화면의 `POSEKIOSK_admin_setup.cmd` 더블클릭 → Windows 확인 창 한 번 → `admin_setup.ps1 -Apply` 가 a) 관리자 암호 확인(없거나 확인할 수 없고 Windows 에 암호 설정 기록도 없으면 설정 방법을 안내하고 아무것도 하지 않고 멈춤), b) `deploy_env.ps1 -Apply`(C:\POSEKIOSK, 서명된 python.org 3.13, 고정된 패키지를 PyPI 에서 - deploy_env 의 설계; `-WheelHouse` 면 오프라인), c) `vault_setup.ps1 -Apply`, d) `kiosk_apply.ps1 -Tier 1 -Apply -Skip windows_update_schedule`(03:00 업데이트 재시작이 밤샘 개발 작업을 끊지 않도록; 인수인계 때 Tier 2 와 함께 적용; b 가 이번에 성공했을 때만 C:\POSEKIOSK\scripts 에서, 아니면 프로젝트의 scripts 에서; 키오스크 기록 폴더 `C:\ProgramData\POSEKIOSK-Provisioning` 이 이미 있고 관리자 전용이 아니면 적용하지 않음), e) `kiosk_status.ps1` 을 차례로 실행하고 요약 후 Enter 를 기다립니다. b~e 는 서로 독립이라 한 단계가 실패해도 다음 단계는 실행되고, 요약에 FAILED 와 종료 코드 1 이 남습니다. 기록은 `C:\POSEKIOSK-Vault\logs\admin_setup_*.log`.

- 참고: 이 PC의 관리자 계정은 암호 없이 만들어져 Windows 에 "암호 필요 없음" 표시가 남아 있을 수 있습니다. 암호를 설정한 뒤에도 `kiosk_status.ps1` 의 `admin_with_password` 가 FAIL 이면, Tier 2 전에 관리자 PowerShell 에서 `net user <관리자 이름> /passwordreq:yes` 로 지웁니다.

---

## English

### 1. Principles

- Windows-level lock-down (auto-logon, shell replacement, policies) is applied **only at handover**. On the development PC only app-level takeover is active.
- Every changing script is a **dry run by default**. Nothing changes without `-Apply` **and** the confirmation phrase typed by the operator (`APPLY POSEKIOSK KIOSK ON <COMPUTERNAME>`; non-interactive runs can pass it with `-ConfirmationText`).
- The previous value of everything is journaled **before** each change, written through to disk (`C:\ProgramData\POSEKIOSK-Provisioning\journal.json`; the folder is created writable for administrators and SYSTEM only, readable by users; a journal damaged by a power cut falls back to `journal.json.bak`), so `kiosk_undo.ps1` restores exactly, including "the value / key / task / account did not exist". Apply and undo are idempotent. Apply and undo runs also leave a transcript in `...\POSEKIOSK-Provisioning\logs\`.
- **Smart App Control, Defender real-time protection and BitLocker are never touched.** A configuration that targets them is rejected by `kiosk_common.psm1`.
- Run from an elevated PowerShell: `powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\<script>.ps1 ...`. Move the scripts with git or a USB stick formatted on this PC, not through a browser or e-mail (Mark-of-the-Web, R6 3.4).

### 2. Files

| File | Purpose |
|---|---|
| `kiosk_apply.ps1` | Tiered, data-driven provisioning. Default = dry run of Tier 1. Pre-flight refuses `-Apply` when the escape hatch is not intact |
| `kiosk_undo.ps1` | Replays the journal backwards. Default = dry run |
| `kiosk_status.ps1` | Read-only report as table and JSON: every action (applied / not applied / differs / deferred / unknown / manual step pending), pre-flight, Smart App Control state, Code Integrity 3077/3033 of the last 7 days, unexpected shutdowns, cameras, display modes, pending reboot |
| `kiosk_common.psm1` | Shared engine: how to read / apply / undo each action kind |
| `run_kiosk.ps1` | Kiosk launcher: verifies the PSF-signed interpreter, sets `POSEKIOSK_DATA_DIR` (default `C:\ProgramData\POSEKIOSK`), runs and restarts `python -m posekiosk.supervisor`; exit 0 of the supervisor = admin stop -> sign out (`-OnStop SignOut`) |
| `run_dev.ps1` | Developer launcher: preview window, `var\` data folder, supervisor / direct engine+app / simulator modes |
| `deploy_env.ps1` | Builds the delivered environment under `C:\POSEKIOSK` from the allow-list; removes GPL-only Qt parts with a manifest; licences + `THIRD_PARTY_NOTICES.txt`; report of every unsigned binary left |
| `build_installer.ps1` | Builds the offline installer zip for identical PCs (dry run by default, `-Apply` builds): code of the git commit, `models\ov`, the python.org 3.13 installer, the pinned wheels, licence texts, `INSTALL.cmd` / `UNINSTALL.cmd` (templates in `installer\`: `install.ps1` runs `deploy_env.ps1` offline, then shortcuts and `selfcheck.py`) |
| `offline_trust_test.ps1` | The offline Smart App Control test to pass before the first offline event |
| `vault_sync.ps1` | Additive copy into the protected vault `C:\POSEKIOSK-Vault` (never deletes project data): every git branch and tag, the working tree, the kiosk databases (section 10) |
| `vault_setup.ps1` | Vault protection (ACL) + the SYSTEM task; `-Status`; `-Undo` (removes the task only); `-Interim` (per-user task without elevation) |
| `admin_setup.ps1` | Morning administrator setup: password check -> `deploy_env` -> `vault_setup` -> Tier 1 -> status (started by `POSEKIOSK_admin_setup.cmd` on the desktop) |
| `../config/kiosk_provisioning.json` | Every action: id, tier, risk, Korean + English description, apply / read / undo, evidence tags, verified flag |
| `../requirements-runtime.txt` | Pinned runtime allow-list: numpy, openvino, PySide6-Essentials, PySide6-Addons (stripped), shiboken6, comtypes |

### 3. Tiers

Cumulative (`-Tier 2` = Tiers 1 and 2). Select with `-Only id1,id2` and `-Skip id`. Optional actions (`korean_speech`, `processor_tuning`) need `-IncludeOptional` or `-Only`. Actions marked *best-effort (unverified)* carry R6's [I]/[U] tags; `kiosk_status.ps1` reports what is actually in effect.

- **Tier 1 (low risk)**: power (display/sleep/hibernate/disk timeouts 0; power/sleep button and lid = do nothing; no password on wake; USB selective suspend and USB3 link power management off), Windows Update installs daily 03:00 with active hours 06-23 and notifications off, Automatic Maintenance at 04:45, Defender scan scheduling (daily quick scan 04:30, throttled; not disabled), notification/tip/widgets/Copilot/Recall/Game Bar suppression (machine + kiosk user), Sticky/Toggle/Filter key hotkeys off for the kiosk user, WER LocalDumps for python.exe/pythonw.exe, the undo launcher on the administrator desktop.
- **Tier 2 (medium)**: standard local user `kiosk`, folder permissions (install root read-only for users, data root modifiable by kiosk), hibernation/Fast Startup off, auto-logon with Sysinternals Autologon (**manual step** - the script never downloads or runs it; it journals the Winlogon values, prints the exact steps and verifies afterwards), a boot task re-asserting the auto-logon user, the at-logon + every-minute task starting `run_kiosk.ps1`, the nightly 04:00 restart, Smart App Control off (**manual step**, owner decision: the operator switches it off in Windows Security; the script only verifies), optional Korean speech.
- **Tier 3 (rehearse first; needs `-Tier 3 -RehearsedRecovery`)**: per-user custom shell (`run_kiosk.ps1` instead of Explorer, kiosk user only), kiosk restrictions (Windows keys, Task Manager, Lock, Change password; Sign out stays), machine-wide edge swipes and lock screen off, optional processor tuning.

### 4. Handover sequence

1. Give the administrator account (not the kiosk) a **password** - pre-flight refuses Tier 2 otherwise.
2. Install python.org CPython 3.13 (3.13.17) **for all users** (e.g. `C:\Program Files\Python313`); an interpreter inside a user profile is unreadable for the kiosk account.
3. `deploy_env.ps1` (dry run), then `deploy_env.ps1 -BasePython "C:\Program Files\Python313\python.exe" -LicenceTextsDir <folder with LGPL-3.0/GPL-3.0/LGPL-2.1 texts> -Apply`.
4. `kiosk_status.ps1`, then `kiosk_apply.ps1 -Tier 2` (dry run) and review.
5. Elevated: `kiosk_apply.ps1 -Tier 2 -Apply` (type the kiosk password: 12+ characters, not the administrator's).
6. Sign in once as `kiosk`, sign out, run `kiosk_apply.ps1 -Tier 2 -Apply` again (completes the *deferred* kiosk-hive actions).
7. Do the printed manual steps (Autologon; Smart App Control off in Windows Security), then `kiosk_status.ps1 -MountKioskHive` (elevated): everything should read *applied*.
8. Reboot: the PC must sign in as kiosk and start the app; **check that holding Shift at sign-in still offers the administrator.**
9. Run the offline trust test (section 7).
10. Tier 3 only after rehearsing the recovery (section 5): `kiosk_apply.ps1 -Tier 3 -RehearsedRecovery -Apply`.

### 5. Status, undo, recover

- If an action fails, `kiosk_apply.ps1` stops there (everything before it is journaled): fix the cause, or re-run with `-Skip <id>`, or undo.
- Status: `kiosk_status.ps1`, `-Json`, `-OutFile <path>`; add `-MountKioskHive` (elevated, kiosk signed out) to read the kiosk user's settings.
- Undo: `kiosk_undo.ps1` (dry run), then `kiosk_undo.ps1 -Apply` and type `UNDO POSEKIOSK KIOSK ON <COMPUTERNAME>`. Single actions: `-Only kiosk_custom_shell`. Or run `POSEKIOSK kiosk undo.cmd` on the administrator desktop as administrator. Finally run `Autologon64.exe` -> Disable to delete the stored kiosk password.
- Escape hatches (all kept working): (1) hold **Shift** while Windows signs in to skip auto-logon; (2) Ctrl+Alt+Del -> Sign out (never disabled) -> Shift; (3) admin PIN in the app -> exit code 0 -> `run_kiosk.ps1` signs out; (4) WinRE: on the sign-in screen hold Shift and click Restart -> Troubleshoot -> Startup Settings -> Safe Mode, or System Restore; (5) `kiosk_undo.ps1` from the administrator account.
- Minimal manual recovery without a journal (elevated): `Unregister-ScheduledTask -TaskPath '\POSEKIOSK\' -TaskName KioskSupervisor -Confirm:$false` (same for NightlyRestart, AssertAutologonUser); `reg add "HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon" /v AutoAdminLogon /t REG_SZ /d 0 /f`; delete the kiosk hive's `Software\Microsoft\Windows\CurrentVersion\Policies\System\Shell` value after `reg load HKU\POSEKIOSK_KIOSK C:\Users\kiosk\NTUSER.DAT` (then `reg unload HKU\POSEKIOSK_KIOSK`).

### 6. The kiosk boots to a black screen

1. **Wait 2 minutes**: the supervisor restarts the app or shows its maintenance notice. Check the display cable, the monitor input and the camera cable.
2. Press `Win+Ctrl+Shift+B` (graphics driver restart).
3. `Ctrl+Alt+Del` -> **Sign out** -> hold **Shift** on the sign-in screen and sign in as the administrator. (Without Tier 3 also `Ctrl+Shift+Esc` -> Task Manager -> Run new task -> `explorer.exe`.)
4. As administrator run `kiosk_status.ps1`: Code Integrity 3077 blocks of files under `C:\POSEKIOSK` mean Smart App Control refused a binary (section 7). Logs: `C:\ProgramData\POSEKIOSK\log\run_kiosk.log` and the supervisor / app logs next to it.
5. If the Tier 3 shell is the cause: `kiosk_undo.ps1 -Only kiosk_custom_shell -Apply`, reboot.
6. If nothing responds: hold the power button **4+ seconds** (a short press is set to "do nothing"), power on, continue at step 3. If the administrator gets a black screen too: WinRE -> Safe Mode -> `kiosk_undo.ps1 -Apply`.
7. The 79-inch portrait panel may report another resolution or orientation: compare the display section of `kiosk_status.ps1` with the app setting `display.rotation_deg`.

### 7. The Smart App Control decision (owner)

**Owner decision (2026-11-14): no code signing; Smart App Control is switched off at handover** and stays on during development. The Tier 2 manual action `smart_app_control_off` prints the steps; the operator switches it off in Windows Security, the script only reads `VerifiedAndReputablePolicyState` (it never writes it), then a reboot and an offline start test follow. Switching it back on is not guaranteed (R6 3.8). The background of that decision: Signed binaries (CPython, OpenVINO, Qt) load offline by signature. After `deploy_env.ps1` removes the unused Qt parts, the runtime set contains **20 unsigned NumPy binaries** (19 `.pyd` + the OpenBLAS DLL; measured 2026-11-14 with `deploy_env.ps1 -PreviewSignatures`). They load only on a cloud-reputation verdict whose cached deadline lies about 24 h after first use (7 days for the OpenBLAS DLL on this PC) - R6 3.5, an inference. An offline kiosk that restarts after the deadline may fail with `WinError 4551`.

Test first with `offline_trust_test.ps1`: `-Phase Record` online after using every mode -> disconnect all networks -> wait until the printed time (at least 25 h; on this PC the OpenBLAS deadline makes it 7 days) -> reboot -> use the kiosk -> `-Phase Check -RecordFile <record>`. If it fails, the owner chooses one of:

1. **Sign with an POSEKIOSK identity** (recommended, keeps Smart App Control): Microsoft Artifact Signing (available to Korean organizations) for a signed catalog or embedded signatures of the unsigned NumPy files; re-sign every release; repeat the test.
2. **Guarantee daily internet** so the reputation verdicts are refreshed (hash look-ups to Microsoft only).
3. **Switch Smart App Control off** - done by the owner in the Windows Security app, never by these scripts. Documented as reversible on 26H2 but not certain (R6 3.8); Defender, the standard kiosk account and no network remain.

### 8. Development

`run_dev.ps1` (supervisor + preview window), `run_dev.ps1 -Mode direct` (engine in its own console + app), `run_dev.ps1 -Mode app -Sim duel` (simulator, no camera, no engine). `-DryRun` prints the commands. No venv activation needed; data goes to `var\`.

### 9. What was and was not verified on this PC (2026-11-14)

- Verified here without changing the system: script parsing, dry runs of every script, `kiosk_status.ps1`, the journal apply/undo round trip on the throw-away key `HKCU\Software\POSEKIOSK-Test` (deleted again) and on temporary files, the refusal paths (no confirmation, Tier 3 without rehearsal, protected targets), the deploy plan and the unsigned-binary preview, the trust-test record step.
- **Not executed here** (owner rule: lock-down only at handover): every HKLM/kiosk-hive write, powercfg changes, Defender preferences, scheduled tasks, the kiosk account, folder ACLs, hibernation, the Windows capability, `deploy_env.ps1 -Apply`, the offline check. These are the manual acceptance steps of the handover checklist (section 4) and must be watched once on the kiosk PC, ideally with a point-in-time restore or system image available.

### 10. Protected vault and the morning administrator setup (owner decisions 2026-11-15)

**The protected vault `C:\POSEKIOSK-Vault`** keeps a copy of everything that matters even if the project folder is deleted, emptied or rewritten. It only ever adds. The working folder on the desktop stays fully editable (a deny-delete ACL there would break git, the tests and Studio saves); the protection is on the copy.

| Path | Content |
|---|---|
| `git\posekiosk.git` | Bare repository. Fetches **every branch and tag** with forced updates (`+refs/heads/*:refs/heads/*`, `+refs/tags/*:refs/tags/*`) and **never prunes**: a branch deleted in the project stays, a rewritten one keeps its old commits in the reflog, kept forever (`core.logAllRefUpdates=always`, `gc.reflogExpire` / `gc.reflogExpireUnreachable` / `gc.pruneExpire = never`, `gc.auto=0`). Detached worktree HEADs and the stash are kept as `refs/posekiosk-vault/*`. `receive.denyDeletes` / `denyNonFastForwards` are on. A full `git fsck` runs once a day |
| `git\snapshot.git` | Raw copy of the project's `.git` (refs first, then reflogs and objects; never purged). Its `config` is written by `vault_sync.ps1` (format version and `[extensions]` only), so the SYSTEM task never runs anything the project's `.git\config` or hooks could name, and no git process ever touches the live repository (no lock conflicts with running agents) |
| `files\working-tree` | robocopy `/E /XJ /XX` of the project - uncommitted and untracked work, `models\`, `_reference\` client files, research data - without `/PURGE` or `/MIR`. Excluded: `.git`, `.venv`, `__pycache__`, `.claude\worktrees`, `research\tmp`, `var\sim`, the caches `var\ov_cache` / `var\cache`, `.pytest_cache` / `.ruff_cache` / `.mypy_cache`, live SQLite files (saved by the database step) |
| `files\superseded\<date>\<time>\<working-tree or data-root>` | The previous vault copy of every file robocopy is about to overwrite, so an emptied or reverted file never replaces the only good copy, under the name of the copy it came from (`working-tree`, `data-root`) and its relative path there (`logs\changed_<date>.log` lists every copied and superseded file). **Kept forever** by default. No previous copy is kept when the content is unchanged, for log files (`*.log`, `*.log.N`), for `var\shots` (test screenshots) or for the data root's `log` folder: those keep their newest version only |
| `files\data-root\data-root` | The kiosk data root `C:\ProgramData\POSEKIOSK`, when it exists and is a plain folder (a junction or symbolic link is refused); its caches `ov_cache` / `cache` are not copied, `log` keeps its newest version only. `files\data-root` is the parent of every data root copied: with more data roots given to `-DataRoot`, the second and later ones go to `files\data-root\data-root-2`, `data-root-3`, ... |
| `quarantine` | A `bin` folder that existed before the vault was protected (when anyone could write it): moved here by `vault_setup.ps1`, never run |
| `db\<date>\<time>\<project or data-root>` | Every `*.sqlite` / `*.sqlite3` / `*.db` of the working tree (so `var\posekiosk.sqlite` -> `project\var\posekiosk.sqlite`, not `var\sim`) and of the data root (`posekiosk.sqlite` -> `data-root\posekiosk.sqlite`), only when changed: SQLite's online backup API through the PSF-signed python.org interpreter (one consistent file, then `PRAGMA quick_check`), or the database copied together with its `-wal` / `-shm` until a re-read shows no change |
| `logs` | `vault_sync_<yyyy-MM>.log` (sizes, durations, results), `changed_<date>.log`, `last_run.json`, `last_fsck.json`, `admin_setup_*.log`, `kiosk_status_*.json` |

- Retention: only the dated database snapshot folders under `db\` older than 30 days are removed (`-KeepDays`), and the 7 newest always stay. `files\superseded\` is kept forever unless `-SupersededKeepDays N` is given (same rule). Nothing else is ever deleted.
- Disk: below `-MinFreeGB` (20) a run first applies the retention above and, if that is not enough, copies nothing that hour (exit 32) instead of filling the system drive. Expected growth: during development tens to a few hundred MB a day (mostly previous versions of code, documents and research output; identical rewrites, logs and screenshots add nothing); after handover the kiosk database snapshots (30 days) and the changes in the data root.
- Missing or damaged project: if the project folder is gone or is a junction, the project is not copied (its copies in the vault stay untouched) and the data roots are still copied (exit 32). If only `.git` is gone, the file copy continues (git bit 1); a folder without `.git` is accepted only if it is the project the vault copied last time, so a wrong `-SourceRoot` can never pull a whole drive in.
- A lock file prevents overlapping runs. Exit codes (bit mask, shown as the task's "Last Run Result"): 0 OK, 1 git, 2 files, 4 databases, 8 verification / retention / log (including planted git files that were moved aside), 16 another run active, 32 cannot start (unwritable / unsafe as SYSTEM / arguments), project missing, or disk almost full.
- SYSTEM safety of the git step (the vault was writable by every user until `vault_setup.ps1` protected it): the vault repository's `config` is rewritten from a fixed template whenever it differs (a planted `include.path` or `core.alternateRefsCommand` does not survive); `commondir`, `alternates`, `info\grafts`, `shallow` and similar files are renamed `.untrusted-<run>` and ignored; hooks are looked up below the lock file the run holds open (a path that cannot exist), so no planted hook can run; only the `file` transport is allowed and lazy fetches are off; the snapshot keeps only the `objectFormat` / `refStorage` extensions of the project's config. Copy roots (project, `.git` and its `refs` / `logs` / `objects`, data roots) that are junctions or symbolic links are refused: any user may create `C:\ProgramData\POSEKIOSK` as a junction to a protected folder. Database files that are links are skipped; an idle database (no `-wal` / `-journal`) is read as immutable, so no SYSTEM-owned `-shm` / `-wal` is left in the kiosk's folder.
- `vault_sync.ps1` alone is a dry run; `-Apply` copies; `-Steps git,files,db`, `-Fsck`, `-DataRoot`, `-KeepDays`, `-SupersededKeepDays`, `-MinFreeGB` are optional.
- `vault_setup.ps1 -Apply` (elevated), in this order: removes the interim per-user task and waits for a running sync; sets the ACL (inheritance off; SYSTEM and Administrators full control; Authenticated Users read & execute; owner Administrators, on everything inside); **only then** fills `C:\POSEKIOSK-Vault\bin` with `vault_sync.ps1` and, when Program Files has no Git / python.org 3.13, the signed Git for Windows and python.org runtimes (signatures checked), because **a SYSTEM task must never run code from a folder a normal user can change** - a `bin` that existed before the protection is moved to `quarantine\` and never run, and `vault_sync.ps1` itself refuses to run as SYSTEM from such a folder or with such a `git.exe` / `python.exe`; registers `\POSEKIOSK\POSEKIOSK Vault Sync` as SYSTEM (5 min after start-up and hourly, one instance, below-normal priority); starts it once and reports the result. Previous ACL and task XML are journaled in `C:\POSEKIOSK-Vault\setup\journal.json` (separate from the kiosk journal, so `kiosk_undo.ps1` can never weaken the vault). The runtimes are copied from their user-profile installs at that moment, so they are only as trustworthy as those folders then (like the project scripts the setup itself runs from).
- Status: `vault_setup.ps1 -Status`. Undo: `vault_setup.ps1 -Undo -Apply` removes the task(s) only - **the data and the protection stay**.
- **Deleting the vault is a deliberate administrator act** and has no script: elevated PowerShell, `vault_setup.ps1 -Undo -Apply`, then `Remove-Item -LiteralPath C:\POSEKIOSK-Vault -Recurse -Force`.
- Restore: a branch - `git clone C:\POSEKIOSK-Vault\git\posekiosk.git <folder>`, or in the project `git fetch C:\POSEKIOSK-Vault\git\posekiosk.git "refs/heads/*:refs/remotes/vault/*"`; an older state of a branch - `git --git-dir=C:\POSEKIOSK-Vault\git\posekiosk.git reflog show refs/heads/<branch>`; a file - copy it from `files\working-tree` (kiosk data: `files\data-root\data-root`) or from `files\superseded\<date>\<time>\working-tree` (`...\data-root`); the database - stop the app, copy `db\<date>\<time>\project\var\posekiosk.sqlite` (the kiosk's: `db\<date>\<time>\data-root\posekiosk.sqlite`) into place and delete the old `-wal` / `-shm`.
- Without elevation, `vault_setup.ps1 -Interim -Apply` registers a per-user hourly task "POSEKIOSK Vault Sync (interim)" (S4U: no window) until the elevated setup replaces it.

**The morning administrator setup.** Double-click `POSEKIOSK_admin_setup.cmd` on the desktop and answer the Windows prompt once. It starts `admin_setup.ps1 -Apply` elevated, which runs, logging everything to `C:\POSEKIOSK-Vault\logs\admin_setup_<time>.log`:

1. a password check of the administrator running it (one sign-in attempt with an empty password): without a password - or when the attempt cannot decide and Windows has no "password last set" date - it stops, changes nothing and explains *Settings > Accounts > Sign-in options > Password* and why (the escape hatch of the lock-down);
2. `deploy_env.ps1 -Apply` into `C:\POSEKIOSK` with the PSF-signed python.org 3.13 (`-AllowUserProfilePython` while only the per-user install exists - the handover needs the all-users install; an existing `.venv` is renamed, never deleted); pip installs the pinned allow-list from PyPI, which is `deploy_env.ps1`'s design (`-WheelHouse` for offline);
3. `vault_setup.ps1 -Apply`;
4. `kiosk_apply.ps1 -Tier 1 -Apply -Skip windows_update_schedule` with the confirmation phrase supplied (double-click + Windows prompt + Enter are the operator's consent). The Windows Update 03:00 schedule waits for the handover (Tier 2) so that an update restart cannot cut overnight development jobs. Tier 1 runs from `C:\POSEKIOSK\scripts` only if step 2 succeeded in this run; otherwise from the project's scripts, and the desktop undo launcher points there (the kiosk journal is `C:\ProgramData\POSEKIOSK-Provisioning\journal.json` either way). It is **not applied** if that journal folder already exists and is not administrator-only (a junction, a user owner or user write rights): `kiosk_common.psm1` protects the folder only when it creates it, any user may create folders in `C:\ProgramData`, and an elevated undo replays whatever that journal says;
5. `kiosk_status.ps1` (JSON copy in the log folder); then a summary table and a pause.

Steps 2-5 do not depend on each other, so a failed step does not stop the later ones (each script is journaled and safe to re-run); the summary shows FAILED and the launcher exits 1. Only the password check (1) stops everything.

Undo: "POSEKIOSK kiosk undo.cmd" on the desktop (run as administrator) or `kiosk_undo.ps1 -Apply`; `vault_setup.ps1 -Undo -Apply`.

Note: the administrator account of this PC was created without a password, so Windows may keep its "password not required" flag after a password is added; `kiosk_status.ps1` then still reports `admin_with_password` FAIL. Before Tier 2, clear it in an elevated PowerShell: `net user <administrator> /passwordreq:yes`.

Verified on 2026-11-15 (not elevated): dry runs and refusals of the three scripts (`tests/scripts/test_vault_scripts.py`); `vault_sync.ps1 -Apply` into scratch vaults (a live WAL database written during the backup: `quick_check` ok; superseded copies; retention; deleted branch, hard reset, emptied and deleted files kept) and the first real run into `C:\POSEKIOSK-Vault` (10 of 10 branches identical, `git fsck --full --strict` clean, working tree complete, 31 s; an incremental run takes about 6 s); the minimal python.org runtime copy (37 MB) running the backup; the icacls sequence on a scratch folder (which showed that `icacls /C` can exit 0 while items failed - `vault_setup.ps1` judges by the failure count). **Not executed** (needs elevation, done by the morning launcher): `vault_setup.ps1 -Apply` (ACL, SYSTEM task, runtime copies), `admin_setup.ps1 -Apply`, the SYSTEM-context run; and `vault_setup.ps1 -Interim -Apply` (registering the per-user task was not permitted in that night's session, so the vault held the overnight copy until the morning setup).

Security review the same night (reproduced first, then fixed; `tests/scripts/test_vault_scripts.py` has a regression test for each): a hook planted in the still-open vault (`bin\no-hooks\reference-transaction`) **ran** during the git fetch and a planted `include.path` in the vault repository's config was honoured - with the SYSTEM task that would have been a privilege escalation; after `git pack-refs` in the project a stale loose ref in the snapshot kept the vault on the old commit with exit 0 and the new commit never reached the vault; `vault_setup.ps1` copied programs into `bin` before protecting it; any user could point the SYSTEM copy at any folder by creating `C:\ProgramData\POSEKIOSK` as a junction; whenever a run had a problem, `last_run.json` was not written (a script-level `$p` overwrote `$script:P`, names ignore case) and an empty folder made `Get-TreeStats` fail; the database backup left SYSTEM-owned `-shm` / `-wal` files next to an idle database; a missing project stopped the data-root copy too; a full disk could never recover because retention ran only after the guard. Measured on this PC: a normal user cannot hard-link a file it cannot write, and Developer Mode is off (no unprivileged symbolic links), so junctions were the remaining link vector.
