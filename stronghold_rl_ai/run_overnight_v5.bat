@echo off
cd /d D:\stronghold_rl_ai
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PY=D:\com\.venv\Scripts\python.exe

mkdir runs\v5_strategy_attention\logs 2>nul

"%PY%" -X utf8 train.py --out-dir runs/v5_strategy_attention --bc-episodes 1000 --bc-epochs 12 --bc-workers 4 --ppo-updates 1200 --num-envs 64 --env-workers 8 --steps-per-env 256 --minibatch-size 1024 --eval-interval 40 --eval-episodes 100 > runs\v5_strategy_attention\logs\console.log 2>&1

if %ERRORLEVEL% EQU 0 (
    "%PY%" -X utf8 replay_match.py --checkpoint runs/v5_strategy_attention/checkpoints/best.pt --episodes 100 --out runs/v5_strategy_attention/replay_report.txt >> runs\v5_strategy_attention\logs\console.log 2>&1
)
