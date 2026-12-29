@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0" || exit /b 1
set "TASK=hour"
if /i "%~1"=="all" set "TASK=all"
set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto dependencies

rem Prefer the active Conda environment and skip the Microsoft Store alias.
set "BASE_PY="
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "BASE_PY=%CONDA_PREFIX%\python.exe"
for /f "delims=" %%P in ('where conda 2^>nul') do (
    if not defined BASE_PY if exist "%%~dpP..\python.exe" set "BASE_PY=%%~dpP..\python.exe"
)
for /f "delims=" %%P in ('where python.exe 2^>nul ^| findstr /i /v WindowsApps') do (
    if not defined BASE_PY set "BASE_PY=%%P"
)
if defined BASE_PY (
    "%BASE_PY%" -m venv .venv
) else (
    py -3 -m venv .venv
)
if errorlevel 1 goto failure

:dependencies
"%VENV_PY%" -c "import torch, numpy, lunar_python, pytest; from importlib.metadata import version; assert version('lunar-python') == '1.5.1'" >nul 2>&1
if not errorlevel 1 goto train
echo Installing CPU dependencies in .venv. The first download can take several minutes.
"%VENV_PY%" -m pip install "torch>=2.2,<3" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failure
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failure

:train
"%VENV_PY%" -m src.train --task %TASK%
if errorlevel 1 goto failure
start "" "%CD%\runs"
pause
exit /b 0

:failure
echo Demo failed. Check the first error above and follow the Python setup in README.md.
pause
exit /b 1
