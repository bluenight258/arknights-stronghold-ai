@echo off
cd /d D:\stronghold_rl_ai
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PY=D:\com\.venv\Scripts\python.exe

mkdir runs\v4_true_covenant_abyss\logs 2>nul

"%PY%" -X utf8 train.py --out-dir runs/v4_true_covenant_abyss --bc-episodes 1000 --bc-epochs 12 --bc-workers 4 --ppo-updates 2000 --num-envs 32 --steps-per-env 256 --eval-interval 50 --eval-episodes 100 > runs\v4_true_covenant_abyss\logs\console.log 2>&1

if %ERRORLEVEL% EQU 0 (
    "%PY%" -X utf8 replay_match.py --checkpoint runs/v4_true_covenant_abyss/checkpoints/best.pt --episodes 100 --out runs/v4_true_covenant_abyss/replay_report.txt >> runs\v4_true_covenant_abyss\logs\console.log 2>&1
)
