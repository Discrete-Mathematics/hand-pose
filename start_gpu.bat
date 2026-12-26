@echo off
setlocal
cd /d "%~dp0"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PY="

REM 1. 显式环境变量 HAND_POSE_GPU_PYTHON
if defined HAND_POSE_GPU_PYTHON if exist "%HAND_POSE_GPU_PYTHON%" (
    call :check_py "%HAND_POSE_GPU_PYTHON%" && set "PY=%HAND_POSE_GPU_PYTHON%"
)

REM 2. 项目内独立 GPU 虚拟环境 .venv-gpu
if not defined PY if exist ".venv-gpu\Scripts\python.exe" (
    call :check_py ".venv-gpu\Scripts\python.exe" && set "PY=.venv-gpu\Scripts\python.exe"
)

REM 3. 当前 PATH 中的 python
if not defined PY (
    where python >nul 2>nul && (
        call :check_py "python" && set "PY=python"
    )
)

REM 4. 当前激活的 Conda 环境
if not defined PY if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" (
    call :check_py "%CONDA_PREFIX%\python.exe" && set "PY=%CONDA_PREFIX%\python.exe"
)

REM 5. 自动探测常见 Conda / Python 安装路径（通过 conda info --base 与默认目录）
if not defined PY (
    for /f "delims=" %%i in ('conda info --base 2^>nul') do (
        if not defined PY if exist "%%i\python.exe" (
            call :check_py "%%i\python.exe" && set "PY=%%i\python.exe"
        )
    )
)
if not defined PY (
    for %%d in ("%USERPROFILE%\miniconda3\python.exe" "%USERPROFILE%\anaconda3\python.exe" "D:\anaconda\python.exe") do (
        if not defined PY if exist "%%~d" (
            call :check_py "%%~d" && set "PY=%%~d"
        )
    )
)

if not defined PY (
    echo [Error] No CUDA-enabled Python with torch, timm, and smplx was found.
    echo Set HAND_POSE_GPU_PYTHON to your GPU Python path, or install requirements-gpu.txt.
    pause
    exit /b 1
)

echo Using Python: %PY%
"%PY%" gpu_camera.py %*
if errorlevel 1 pause
exit /b %errorlevel%

:check_py
"%~1" -c "import torch, timm, smplx; assert torch.cuda.is_available()" >nul 2>nul
exit /b %errorlevel%
