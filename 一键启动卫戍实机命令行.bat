@echo off
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title StrongholdMAA CLI Launcher
set "PY_EXE=%~dp0stronghold_maa\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=%LOCALAPPDATA%\Python\bin\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"
echo [StrongholdMAA] Using Python: %PY_EXE%
"%PY_EXE%" -X utf8 stronghold_maa\run_live.py %*
