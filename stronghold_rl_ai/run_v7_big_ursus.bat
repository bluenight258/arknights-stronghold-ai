@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d D:\stronghold_rl_ai
set PYTHONUTF8=1
if not exist runs\v7_big_ursus_grid mkdir runs\v7_big_ursus_grid

echo [%DATE% %TIME%] === Running pre-flight 5090 V7 unit tests === >> runs\v7_big_ursus_grid\console.log
D:\com\.venv\Scripts\python.exe -X utf8 test_env_and_model.py >> runs\v7_big_ursus_grid\console.log 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [%DATE% %TIME%] Pre-flight V7 tests FAILED, aborting! >> runs\v7_big_ursus_grid\console.log
    exit /b 1
)

set RETRY=0
:TRAIN_LOOP
if exist runs\v7_big_ursus_grid\checkpoints\latest.pt goto DO_RESUME
echo [%DATE% %TIME%] === Starting V7 Big Ursus Grid Placement [2000 PPO updates, V6.5 transfer + 2-ep blue_turtle Dream-BC + 2-equip/8-cap] === >> runs\v7_big_ursus_grid\console.log
D:\com\.venv\Scripts\python.exe -X utf8 train.py --out-dir runs/v7_big_ursus_grid --enable-tile-placement --init-from runs/v6_5_big_ursus_overnight_v2/checkpoints/best.pt --focus-faction ursus --stage2-focus-weight 2.5 --dream-bc-episodes 260 --dream-bc-epochs 2 --dream-bc-lr 8.0e-5 --allowed-strategies band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot --ppo-updates 2000 --lr 1.2e-4 --num-envs 64 --env-workers 8 --steps-per-env 256 --minibatch-size 1024 --eval-interval 80 --eval-episodes 100 >> runs\v7_big_ursus_grid\console.log 2>&1
goto AFTER_TRAIN

:DO_RESUME
echo [%DATE% %TIME%] === Resuming V7 Big Ursus Grid Placement [retry !RETRY!] === >> runs\v7_big_ursus_grid\console.log
D:\com\.venv\Scripts\python.exe -X utf8 train.py --out-dir runs/v7_big_ursus_grid --enable-tile-placement --resume runs/v7_big_ursus_grid/checkpoints/latest.pt --focus-faction ursus --stage2-focus-weight 2.5 --allowed-strategies band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot --ppo-updates 2000 --lr 1.2e-4 --num-envs 64 --env-workers 8 --steps-per-env 256 --minibatch-size 1024 --eval-interval 80 --eval-episodes 100 >> runs\v7_big_ursus_grid\console.log 2>&1

:AFTER_TRAIN
if %ERRORLEVEL% EQU 0 (
    echo [%DATE% %TIME%] === V7 Training finished cleanly, running 100-ep replay report === >> runs\v7_big_ursus_grid\console.log
    D:\com\.venv\Scripts\python.exe -X utf8 replay_match.py --checkpoint runs/v7_big_ursus_grid/checkpoints/best.pt --episodes 100 --out runs/v7_big_ursus_grid/replay_report.txt >> runs\v7_big_ursus_grid\console.log 2>&1
    exit /b 0
)

set /a RETRY+=1
if !RETRY! LEQ 3 (
    echo [%DATE% %TIME%] V7 Training exited with error %ERRORLEVEL%, auto-retrying [!RETRY!/3] after 10s... >> runs\v7_big_ursus_grid\console.log
    ping -n 11 127.0.0.1 >nul
    goto TRAIN_LOOP
)
echo [%DATE% %TIME%] Exceeded max auto-retries, exiting with code %ERRORLEVEL%. >> runs\v7_big_ursus_grid\console.log
exit /b %ERRORLEVEL%
