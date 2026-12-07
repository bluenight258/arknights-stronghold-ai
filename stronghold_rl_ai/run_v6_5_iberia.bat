@echo off
chcp 65001 >nul
cd /d D:\stronghold_rl_ai
set PYTHONUTF8=1
D:\com\.venv\Scripts\python.exe -X utf8 train.py --out-dir runs/v6_5_iberia --init-from runs/v6_4_stable_ppo/checkpoints/best.pt --focus-faction iberia --allowed-strategies band_pith,band_bonus,band_weakness,band_amedic,band_amiya,band_ioleta,band_cannot --ppo-updates 1200 --lr 1.4e-4 --num-envs 64 --env-workers 8 --steps-per-env 256 --minibatch-size 1024 --eval-interval 40 --eval-episodes 100
if %ERRORLEVEL% EQU 0 (
    D:\com\.venv\Scripts\python.exe -X utf8 replay_match.py --checkpoint runs/v6_5_iberia/checkpoints/best.pt --episodes 100 --out runs/v6_5_iberia/replay_report.txt
)
