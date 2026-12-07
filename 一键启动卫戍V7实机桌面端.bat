@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "PYW_EXE=%~dp0stronghold_maa\.venv\Scripts\pythonw.exe"
if not exist "%PYW_EXE%" set "PYW_EXE=%LOCALAPPDATA%\Python\pythoncore-3.14-64\pythonw.exe"
if not exist "%PYW_EXE%" set "PYW_EXE=%LOCALAPPDATA%\Python\bin\pythonw.exe"
if not exist "%PYW_EXE%" set "PYW_EXE=pythonw"
start "" "%PYW_EXE%" -X utf8 stronghold_maa\desktop_app.py %*
