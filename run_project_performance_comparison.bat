@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "PYTHONDONTWRITEBYTECODE=1"
set "MPLCONFIGDIR=%CD%\local_runs\matplotlib-cache"
echo Validation collection and training, then 200 measured runs - Risk-aware vs Double DQN.
set "EDGE_PERFORMANCE=1"
"%PY%" -u scripts\ddqn_benchmark.py %*
set "RESULT=%ERRORLEVEL%"
popd
pause
exit /b %RESULT%
