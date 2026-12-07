@echo off
cd /d D:\stronghold_rl_ai
set PYTHONUTF8=1
D:\com\.venv\Scripts\python.exe -X utf8 train.py --out-dir runs/v5_2_true_economy --bc-episodes 400 --bc-epochs 10 --bc-workers 4 --ppo-updates 1000 --lr 2.2e-4 --num-envs 64 --env-workers 8 --steps-per-env 256 --minibatch-size 1024 --eval-interval 40 --eval-episodes 100
if %ERRORLEVEL% EQU 0 (
    D:\com\.venv\Scripts\python.exe -X utf8 replay_match.py --checkpoint runs/v5_2_true_economy/checkpoints/best.pt --episodes 100 --out runs/v5_2_true_economy/replay_report.txt
)
