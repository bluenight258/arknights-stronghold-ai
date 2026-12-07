@echo off
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
if exist "D:\com\.venv\Scripts\python.exe" (
    set PY=D:\com\.venv\Scripts\python.exe
) else if exist "venv\Scripts\python.exe" (
    set PY=venv\Scripts\python.exe
) else (
    set PY=C:\Users\Administrator\AppData\Local\Programs\Python\Python311\python.exe
)
echo [Stronghold RL AI V3 联机终极模拟] 使用 Python: %PY%
"%PY%" -X utf8 train.py --out-dir runs/v3_abyss_overnight --bc-episodes 1000 --bc-epochs 12 --bc-workers 4 --ppo-updates 2000 --num-envs 32 --steps-per-env 256 --eval-interval 50 --eval-episodes 100
pause
