@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d D:\stronghold_rl_ai
set PYTHONUTF8=1
if not exist runs\v6_5_big_ursus_overnight_v2 mkdir runs\v6_5_big_ursus_overnight_v2

echo [%DATE% %TIME%] === Running pre-flight 5090 unit tests === >> runs\v6_5_big_ursus_overnight_v2\console.log
D:\com\.venv\Scripts\python.exe -X utf8 test_env_and_model.py >> runs\v6_5_big_ursus_overnight_v2\console.log 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [%DATE% %TIME%] Pre-flight tests FAILED, aborting! >> runs\v6_5_big_ursus_overnight_v2\console.log
    exit /b 1
)

set RETRY=0
:TRAIN_LOOP
if exist runs\v6_5_big_ursus_overnight_v2\checkpoints\latest.pt goto DO_RESUME
echo [%DATE% %TIME%] === Starting overnight big ursus v2 [2000 PPO updates, gentle 1-ep Dream-BC + full official mechanics] === >> runs\v6_5_big_ursus_overnight_v2\console.log
D:\com\.venv\Scripts\python.exe -X utf8 train.py --out-dir runs/v6_5_big_ursus_overnight_v2 --init-from runs/v6_4_stable_ppo/checkpoints/best.pt --focus-faction ursus --stage2-focus-weight 2.5 --dream-bc-episodes 220 --dream-bc-epochs 1 --dream-bc-lr 5.0e-5 --allowed-strategies band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot --ppo-updates 2000 --lr 1.2e-4 --num-envs 64 --env-workers 8 --steps-per-env 256 --minibatch-size 1024 --eval-interval 80 --eval-episodes 100 >> runs\v6_5_big_ursus_overnight_v2\console.log 2>&1
goto AFTER_TRAIN

:DO_RESUME
echo [%DATE% %TIME%] === Resuming overnight big ursus v2 [retry !RETRY!] === >> runs\v6_5_big_ursus_overnight_v2\console.log
D:\com\.venv\Scripts\python.exe -X utf8 train.py --out-dir runs/v6_5_big_ursus_overnight_v2 --resume runs/v6_5_big_ursus_overnight_v2/checkpoints/latest.pt --focus-faction ursus --stage2-focus-weight 2.5 --allowed-strategies band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot --ppo-updates 2000 --lr 1.2e-4 --num-envs 64 --env-workers 8 --steps-per-env 256 --minibatch-size 1024 --eval-interval 80 --eval-episodes 100 >> runs\v6_5_big_ursus_overnight_v2\console.log 2>&1

:AFTER_TRAIN
if %ERRORLEVEL% EQU 0 (
    echo [%DATE% %TIME%] === Training finished cleanly, running 100-ep replay report === >> runs\v6_5_big_ursus_overnight_v2\console.log
    D:\com\.venv\Scripts\python.exe -X utf8 replay_match.py --checkpoint runs/v6_5_big_ursus_overnight_v2/checkpoints/best.pt --episodes 100 --out runs/v6_5_big_ursus_overnight_v2/replay_report.txt >> runs\v6_5_big_ursus_overnight_v2\console.log 2>&1
    exit /b 0
)

set /a RETRY+=1
if !RETRY! LEQ 3 (
    echo [%DATE% %TIME%] Training exited with error %ERRORLEVEL%, auto-retrying [!RETRY!/3] after 10s... >> runs\v6_5_big_ursus_overnight_v2\console.log
    ping -n 11 127.0.0.1 >nul
    goto TRAIN_LOOP
)
echo [%DATE% %TIME%] Exceeded max auto-retries, exiting with code %ERRORLEVEL%. >> runs\v6_5_big_ursus_overnight_v2\console.log
exit /b %ERRORLEVEL%
