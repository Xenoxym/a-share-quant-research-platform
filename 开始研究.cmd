@echo off
chcp 65001 >nul
cd /d "%~dp0lhb_backtest"
set "RESEARCH_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%RESEARCH_PY%" (
  echo 未找到项目 Python 环境，请先阅读根目录 README.md。
  pause
  exit /b 1
)
"%RESEARCH_PY%" -X utf8 -B tools\start.py %*
if errorlevel 1 pause
