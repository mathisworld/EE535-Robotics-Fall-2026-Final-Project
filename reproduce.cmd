@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>nul || (echo Install uv 0.11.17 first. See README.md. & pause & exit /b 1)
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
set MPLBACKEND=Agg
set CUBLAS_WORKSPACE_CONFIG=:4096:8
uv run --no-project --python 3.10.20 python -u tools/launch.py %*
set result=%ERRORLEVEL%
if not "%result%"=="0" echo Reproduction failed with exit code %result%.
if "%~1"=="" if not defined EE535_NONINTERACTIVE pause
exit /b %result%
