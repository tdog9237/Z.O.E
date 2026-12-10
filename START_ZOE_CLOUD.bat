@echo off
cd /d "%~dp0"
if "%1"=="" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0runpod_zoe.ps1" start
) else (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0runpod_zoe.ps1" %1
)
pause
