@echo off
rem POSEKIOSK uninstaller - double-click and answer "Yes" in the Windows prompt.
rem Removes C:\POSEKIOSK and the POSEKIOSK shortcuts. The kiosk data C:\ProgramData\POSEKIOSK is KEPT unless you choose D below.
rem Refused while the kiosk lock-down is applied: undo it first (C:\POSEKIOSK\scripts\kiosk_undo.ps1 -Apply).
rem Python 3.13, the install logs and the vault are left alone.
setlocal
set "POSEKIOSK_PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
set "POSEKIOSK_SELF=%~f0"
set "POSEKIOSK_UN=%~dp0installer\uninstall.ps1"
if not exist "%POSEKIOSK_UN%" set "POSEKIOSK_UN=%~dp0uninstall.ps1"
"%SystemRoot%\System32\fltmc.exe" >nul 2>&1
if not errorlevel 1 goto elevated
if /i "%~1"=="elevated" goto stillnot
echo Asking Windows for administrator rights - please answer "Yes".
"%POSEKIOSK_PS%" -NoProfile -ExecutionPolicy Bypass -Command "try { Start-Process -FilePath $env:POSEKIOSK_SELF -ArgumentList 'elevated' -Verb RunAs -ErrorAction Stop } catch { Write-Host ('Not started: ' + $_.Exception.Message); exit 1 }"
if errorlevel 1 pause
exit /b

:stillnot
echo This window is still not running as administrator.
echo Right-click UNINSTALL.cmd and choose "Run as administrator".
pause
exit /b 4

:elevated
if exist "%POSEKIOSK_UN%" goto ask
echo Missing uninstall.ps1 next to UNINSTALL.cmd.
pause
exit /b 2

:ask
echo Remove POSEKIOSK from C:\POSEKIOSK (program files and shortcuts)?
choice /c YN /n /m "Press Y to remove, N to cancel: "
if errorlevel 2 exit /b 0
set "POSEKIOSK_DATA_ARG="
echo.
echo Kiosk data in C:\ProgramData\POSEKIOSK (settings, calibration, exercises, records):
choice /c KD /n /m "Press K to KEEP it (recommended) or D to DELETE it too: "
if errorlevel 2 set "POSEKIOSK_DATA_ARG=-RemoveData"
rem run a copy from TEMP: this file and uninstall.ps1 may live inside C:\POSEKIOSK, which is about to be deleted
set "POSEKIOSK_TMP=%TEMP%\posekiosk_uninstall_%RANDOM%.ps1"
copy /y "%POSEKIOSK_UN%" "%POSEKIOSK_TMP%" >nul
cd /d "%TEMP%"
rem one line: cmd.exe has read it completely before the folder this file is in disappears
"%POSEKIOSK_PS%" -NoProfile -ExecutionPolicy Bypass -File "%POSEKIOSK_TMP%" %POSEKIOSK_DATA_ARG% & pause & del "%POSEKIOSK_TMP%" >nul 2>&1 & exit /b
