@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
echo LazyRig - OpenVINO runtime updater (use --nightly to check Intel nightly builds)
echo Use --revert for the previous stock runtime or --restore-verified for the last verified runtime for experimental K/V offload.
echo.
if not exist ".venv\Scripts\python.exe" (
  echo Run start-server.bat first to install LazyRig.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m lazyrig.runtime_update %*
set "LAZYRIG_UPDATE_EXIT=%ERRORLEVEL%"
echo.
pause
exit /b %LAZYRIG_UPDATE_EXIT%
