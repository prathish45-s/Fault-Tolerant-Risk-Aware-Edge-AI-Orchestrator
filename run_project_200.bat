@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -u scripts\windows_launcher.py --samples
set "RESULT=%ERRORLEVEL%"
popd
pause
exit /b %RESULT%
