@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
echo Starting LazyRig Server...
if not exist ".venv\Scripts\python.exe" (
  powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-windows.ps1"
  if errorlevel 1 goto setup_failed
)
if exist ".runtime\paired\pending.json" (
  ".venv\Scripts\python.exe" -m lazyrig.runtime_update --recover
  if errorlevel 1 goto recovery_failed
)
".venv\Scripts\python.exe" -m lazyrig.mcp_runtime
if errorlevel 1 echo Continuing with limited dashboard features.
.venv\Scripts\python.exe -u -m lazyrig --mode openvino --open-browser %*
set "LAZYRIG_SERVER_EXIT=%ERRORLEVEL%"
pause
exit /b %LAZYRIG_SERVER_EXIT%
:recovery_failed
echo Recovery is pending. Keep the retained wheels and see logs\runtime-update.log.
pause
exit /b 1
:setup_failed
echo.
echo Setup did not complete. See the setup log in the logs folder.
pause
exit /b 1
