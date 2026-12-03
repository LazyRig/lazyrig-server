@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
echo Starting LazyRig Server...
if not exist ".venv\Scripts\python.exe" (
  powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-windows.ps1"
  if errorlevel 1 goto setup_failed
)
".venv\Scripts\python.exe" -m lazyrig.mcp_runtime
if errorlevel 1 echo Continuing with limited dashboard features.
.venv\Scripts\python.exe -u -m lazyrig --mode openvino --open-browser %*
set "LAZYRIG_SERVER_EXIT=%ERRORLEVEL%"
pause
exit /b %LAZYRIG_SERVER_EXIT%
:setup_failed
echo.
echo Setup did not complete. See the setup log in the logs folder.
pause
exit /b 1
