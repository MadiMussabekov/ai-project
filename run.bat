@echo off
REM Adaptive Retrieval Routing for RAG - Windows launcher.
REM   run.bat setup          create venv and install
REM   run.bat test           unit tests
REM   run.bat demo           Streamlit demo
REM   run.bat <any arr args> e.g.  run.bat run -d fiqa -r linucb --lam 0.1 --alpha 1.0
setlocal
cd /d %~dp0
if "%1"=="setup" (
  py -3 -m venv venv
  venv\Scripts\python.exe -m pip install -e ".[dev]"
  goto :eof
)
if "%1"=="test" (
  venv\Scripts\python.exe -m pytest -q
  goto :eof
)
venv\Scripts\python.exe -m arr %*
