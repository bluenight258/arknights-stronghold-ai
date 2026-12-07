@echo off
chcp 65001 >nul
cd /d D:\stronghold_rl_ai
set PYTHONUTF8=1
D:\com\.venv\Scripts\python.exe -X utf8 train.py --out-dir runs/v6_5_big_ursus_v2 --init-from runs/v6_4_stable_ppo/checkpoints/best.pt --focus-faction ursus --stage2-focus-weight 2.5 --dream-bc-episodes 250 --dream-bc-epochs 3 --dream-bc-lr 1.0e-4 --allowed-strategies band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot --ppo-updates 450 --lr 1.2e-4 --num-envs 64 --env-workers 8 --steps-per-env 256 --minibatch-size 1024 --eval-interval 40 --eval-episodes 100
if %ERRORLEVEL% EQU 0 (
    D:\com\.venv\Scripts\python.exe -X utf8 replay_match.py --checkpoint runs/v6_5_big_ursus_v2/checkpoints/best.pt --episodes 100 --out runs/v6_5_big_ursus_v2/replay_report.txt
)
