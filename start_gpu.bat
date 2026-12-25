@echo off
cd /d "%~dp0"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PY=python"
python -c "import torch,timm,smplx; assert torch.cuda.is_available()" >nul 2>nul
if errorlevel 1 if exist "D:\anaconda\python.exe" set "PY=D:\anaconda\python.exe"
echo Using Python: %PY%
"%PY%" gpu_camera.py %*
if errorlevel 1 pause
