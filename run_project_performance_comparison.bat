@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "PYTHONDONTWRITEBYTECODE=1"
set "MPLCONFIGDIR=%CD%\local_runs\matplotlib-cache"
echo PreGAN+ vs Proposed - hypothetical baseline comparison.
"%PY%" -u scripts\performance_comparison\run_full_performance_comparison.py %*
set "RESULT=%ERRORLEVEL%"
popd
pause
exit /b %RESULT%
