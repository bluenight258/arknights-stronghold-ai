@echo off
cd /d "%~dp0\.."
chcp 65001 >nul
echo [StrongholdMAA] 正在安装 MaaFramework Python Agent 依赖（无需安装 PyTorch）...
python -m pip install -r requirements.txt
echo.
echo [自检] 运行离线自检...
python -X utf8 agent\main.py --self-test
pause
