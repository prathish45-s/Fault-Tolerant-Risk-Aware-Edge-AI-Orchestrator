@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "EDGE_PERFORMANCE=1"
"%PY%" -u scripts\windows_launcher.py
set "RESULT=%ERRORLEVEL%"
popd
pause
exit /b %RESULT%
