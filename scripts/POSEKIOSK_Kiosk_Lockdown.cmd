@echo off
rem POSEKIOSK kiosk lock-down (Tier 2), guided. READ POSEKIOSK_Kiosk_Lockdown_README.txt FIRST:
rem the Windows administrator account needs a PASSWORD before this can run.
rem Double-click this file and answer "Yes" in the Windows prompt. It shows the plan, asks before changing anything,
rem then runs C:\POSEKIOSK\scripts\kiosk_apply.ps1 -Tier 2 -Apply and prints the next manual step. Safe to run again.
setlocal
set "POSEKIOSK_PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
set "POSEKIOSK_SELF=%~f0"
set "POSEKIOSK_LOCK=%~dp0kiosk_lockdown.ps1"
if not exist "%POSEKIOSK_LOCK%" set "POSEKIOSK_LOCK=C:\POSEKIOSK\scripts\kiosk_lockdown.ps1"
"%SystemRoot%\System32\fltmc.exe" >nul 2>&1
if not errorlevel 1 goto elevated
if /i "%~1"=="elevated" goto stillnot
echo Asking Windows for administrator rights - please answer "Yes".
"%POSEKIOSK_PS%" -NoProfile -ExecutionPolicy Bypass -Command "try { Start-Process -FilePath $env:POSEKIOSK_SELF -ArgumentList 'elevated' -Verb RunAs -ErrorAction Stop } catch { Write-Host ('Not started: ' + $_.Exception.Message); exit 1 }"
if errorlevel 1 pause
exit /b

:stillnot
echo This window is still not running as administrator.
echo Right-click POSEKIOSK_Kiosk_Lockdown.cmd and choose "Run as administrator".
pause
exit /b 4

:elevated
if exist "%POSEKIOSK_LOCK%" goto run
echo Missing %POSEKIOSK_LOCK% - install POSEKIOSK with INSTALL.cmd first.
pause
exit /b 2

:run
"%POSEKIOSK_PS%" -NoProfile -ExecutionPolicy Bypass -File "%POSEKIOSK_LOCK%"
exit /b %errorlevel%
