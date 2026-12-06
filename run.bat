@echo off
rem ==================================================
rem  Transformer Internals Observatory - launcher
rem    run.bat             real model (default gpt2)
rem    run.bat mock        zero-dependency fake data
rem    run.bat mock 8500   custom port
rem ==================================================
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set ARGS=
if /I "%~1"=="mock" set ARGS=--mock
if not "%~2"=="" set ARGS=%ARGS% --port %~2

echo [run] python server\app.py %ARGS%
python server\app.py %ARGS%
