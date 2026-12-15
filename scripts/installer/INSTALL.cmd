@echo off
rem POSEKIOSK offline installer - double-click this file and answer "Yes" in the Windows prompt (once).
rem It installs python.org Python 3.13 for all users if missing, builds C:\POSEKIOSK offline from this package
rem (scripts\deploy_env.ps1 with the bundled wheels), creates shortcuts and runs a self-check (no camera needed).
rem It does NOT apply the kiosk lock-down tiers or the vault: see README_INSTALL.ko.txt / README_INSTALL.en.txt.
rem Re-running it upgrades in place; C:\ProgramData\POSEKIOSK (kiosk data) is kept.
rem Log: C:\ProgramData\POSEKIOSK-Install\logs\install_<time>.log
setlocal
set "POSEKIOSK_PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
rem this file's own path and the script path, handed over through the environment (no quoting problems)
set "POSEKIOSK_SELF=%~f0"
set "POSEKIOSK_INSTALL=%~dp0installer\install.ps1"
"%SystemRoot%\System32\fltmc.exe" >nul 2>&1
if not errorlevel 1 goto elevated
if /i "%~1"=="elevated" goto stillnot
echo Asking Windows for administrator rights - please answer "Yes".
"%POSEKIOSK_PS%" -NoProfile -ExecutionPolicy Bypass -Command "try { Start-Process -FilePath $env:POSEKIOSK_SELF -ArgumentList 'elevated' -Verb RunAs -ErrorAction Stop } catch { Write-Host ('Not started: ' + $_.Exception.Message); exit 1 }"
if errorlevel 1 pause
exit /b

:stillnot
echo This window is still not running as administrator.
echo Right-click INSTALL.cmd and choose "Run as administrator".
pause
exit /b 4

:elevated
if exist "%POSEKIOSK_INSTALL%" goto run
echo Missing installer\install.ps1 next to INSTALL.cmd.
echo Extract the WHOLE zip to a local folder first (do not run INSTALL.cmd from inside the zip).
pause
exit /b 2

:run
"%POSEKIOSK_PS%" -NoProfile -ExecutionPolicy Bypass -File "%POSEKIOSK_INSTALL%"
set "POSEKIOSK_RC=%errorlevel%"
echo.
echo INSTALL finished with exit code %POSEKIOSK_RC%  (0 OK, 2 installed but self-check failed, 1 failed, 3 refused)
echo Log folder: C:\ProgramData\POSEKIOSK-Install\logs
pause
exit /b %POSEKIOSK_RC%
