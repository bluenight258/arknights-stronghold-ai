@echo off
cd /d D:\stronghold_rl_ai
set PYTHONUTF8=1
D:\com\.venv\Scripts\python.exe -X utf8 train.py --out-dir runs/v5_1_real_economy --init-from runs/v5_strategy_attention/checkpoints/best.pt --ppo-updates 800 --lr 1.6e-4 --num-envs 64 --env-workers 8 --steps-per-env 256 --minibatch-size 1024 --eval-interval 40 --eval-episodes 100
if %ERRORLEVEL% EQU 0 (
    D:\com\.venv\Scripts\python.exe -X utf8 replay_match.py --checkpoint runs/v5_1_real_economy/checkpoints/best.pt --episodes 100 --out runs/v5_1_real_economy/replay_report.txt
)
