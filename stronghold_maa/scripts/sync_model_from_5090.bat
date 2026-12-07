@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0\.."
chcp 65001 >nul
if not exist "models" mkdir "models" 2>nul

echo ============================================================================
echo [StrongholdMAA] 正在从 5090 同步 V7 (1227/56 · 2.8.01 优先) ONNX 模型...
echo ============================================================================

set /a OK_CNT=0
set /a FAIL_CNT=0

call :sync_one "乌萨斯(V7无废金)" "D:/stronghold_rl_ai/runs/v7_big_ursus_nowaste/checkpoints/best.onnx" "" "ursus_v7_grid.onnx"
call :sync_one "萨尔贡(V7无废金)" "D:/stronghold_rl_ai/runs/v7_big_sargon_nowaste/checkpoints/best.onnx" "" "sargon_v7_grid.onnx"
call :sync_one "卡西米尔(2.8.01)" "D:/stronghold_rl_ai/runs/v7_2801_kazimierz/checkpoints/best.onnx" "D:/stronghold_rl_ai/runs/v7_big_kazimierz_nowaste/checkpoints/best.onnx" "kazimierz_v7_grid.onnx"
call :sync_one "谢拉格(2.8.01)" "D:/stronghold_rl_ai/runs/v7_2801_kjerag/checkpoints/best.onnx" "D:/stronghold_rl_ai/runs/v7_big_kjerag_nowaste/checkpoints/best.onnx" "kjerag_v7_grid.onnx"
call :sync_one "莱塔尼亚(V7无废金)" "D:/stronghold_rl_ai/runs/v7_big_leithanien_nowaste/checkpoints/best.onnx" "" "leithanien_v7_grid.onnx"
call :sync_one "炎(2.8.01)" "D:/stronghold_rl_ai/runs/v7_2801_yan/checkpoints/best.onnx" "D:/stronghold_rl_ai/runs/v7_big_yan_grid/checkpoints/best.onnx" "yan_v7_grid.onnx"
call :sync_one "伊比利亚(2.8.01)" "D:/stronghold_rl_ai/runs/v7_2801_iberia/checkpoints/best.onnx" "D:/stronghold_rl_ai/runs/v7_big_iberia_grid/checkpoints/best.onnx" "iberia_v7_grid.onnx"
call :sync_one "阿戈尔(2.8.01)" "D:/stronghold_rl_ai/runs/v7_2801_aegir/checkpoints/best.onnx" "D:/stronghold_rl_ai/runs/v7_big_aegir_grid/checkpoints/best.onnx" "aegir_v7_grid.onnx"
call :sync_one "维多利亚(V7)" "D:/stronghold_rl_ai/runs/v7_big_victoria_grid/checkpoints/best.onnx" "" "victoria_v7_grid.onnx"
call :sync_one "叙拉古(V7)" "D:/stronghold_rl_ai/runs/v7_big_siracusa_grid/checkpoints/best.onnx" "" "siracusa_v7_grid.onnx"
call :sync_one "全阵营通用兜底" "D:/stronghold_rl_ai/runs/v7_freeplay_zero_10fac/checkpoints/best.onnx" "D:/stronghold_rl_ai/runs/v6_4_stable_ppo/checkpoints/best.onnx" "best.onnx"
call :sync_one "全阵营自主择阵(2.8.01)" "D:/stronghold_rl_ai/runs/v7_2801_generalist/checkpoints/best.onnx" "" "generalist_v7_2801.onnx"

echo ============================================================================
echo [完成] 成功同步 !OK_CNT! 个模型，未命中/失败 !FAIL_CNT! 个。
echo ============================================================================
pause
exit /b 0

:sync_one
set "LABEL=%~1"
set "PRI_REMOTE=%~2"
set "FB_REMOTE=%~3"
set "LOCAL_NAME=%~4"
set "TMP_FILE=%cd%\models\.tmp_%LOCAL_NAME%"
set "DST_FILE=%cd%\models\%LOCAL_NAME%"

echo [同步] !LABEL! -^> models\!LOCAL_NAME!
scp -o ConnectTimeout=8 -o BatchMode=yes "5090:!PRI_REMOTE!" "!TMP_FILE!" >nul 2>&1
if errorlevel 1 (
    if not "!FB_REMOTE!"=="" (
        echo   [回退] 首选路径未就绪，尝试拉取基线模型...
        scp -o ConnectTimeout=8 -o BatchMode=yes "5090:!FB_REMOTE!" "!TMP_FILE!" >nul 2>&1
    )
)
if not errorlevel 1 (
    if exist "!TMP_FILE!" (
        move /y "!TMP_FILE!" "!DST_FILE!" >nul
        set /a OK_CNT+=1
        echo   [成功] 已更新 models\!LOCAL_NAME!
        exit /b 0
    )
)
if exist "!TMP_FILE!" del /f /q "!TMP_FILE!" >nul 2>&1
set /a FAIL_CNT+=1
echo   [跳过] 5090 上暂无可用模型或网络不可达，保留本地现有文件。
exit /b 0
